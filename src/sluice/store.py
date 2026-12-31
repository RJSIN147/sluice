"""Keeps jobs, quota use and turns in Postgres.

There is one rule for concurrency: whatever changes a model's jobs, charges or turns first locks
that model's row in `sluice_models`. So all servers together decide on one job at a time, each
sees what the one before it decided, and there is no lock order to get wrong. A provider that
allows a few thousand requests a minute doesn't need more than that.

Times are seconds since 1970, by the database's clock. The servers' own clocks may differ.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Json
from psycopg_pool import AsyncConnectionPool

from .config import Config, ModelConfig
from .policy import LANES, Admit, Charge, Cost, Head, Lane, Turns, Wait, choose, turn_length

SCHEMA = """
create table if not exists sluice_models (
    model text primary key,
    held_until double precision not null default 0,
    refusals int not null default 0
);
create table if not exists sluice_clocks (
    model text not null,
    lane text not null,
    clock double precision not null,
    primary key (model, lane)
);
create table if not exists sluice_turns (
    model text not null,
    lane text not null,
    tenant text not null,
    finish double precision not null,
    primary key (model, lane, tenant)
);
create table if not exists sluice_jobs (
    id uuid primary key,
    seq bigint generated always as identity,
    tenant text not null,
    lane text not null,
    model text not null,
    body json not null,
    input_tokens int not null,
    max_output int not null,
    idempotency_key text,
    state text not null default 'queued',
    attempt int not null default 0,
    failures int not null default 0,
    queued_at double precision not null,
    deadline double precision not null,
    not_before double precision not null default 0,
    worker text,
    lease_until double precision,
    started_at double precision,
    finished_at double precision,
    status int,
    response json,
    unique (tenant, idempotency_key)
);
create index if not exists sluice_jobs_queued
    on sluice_jobs (model, lane, tenant, deadline, seq) where state = 'queued';
create index if not exists sluice_jobs_running
    on sluice_jobs (model, lease_until) where state = 'running';
create table if not exists sluice_charges (
    id bigint generated always as identity primary key,
    model text not null,
    lane text,
    tenant text,
    job uuid,
    attempt int,
    state text not null,
    at double precision not null,
    requests int not null,
    tokens int not null,
    output_tokens int
);
create index if not exists sluice_charges_recent on sluice_charges (model, at);
create index if not exists sluice_charges_held on sluice_charges (model) where state = 'held';
create index if not exists sluice_charges_outputs
    on sluice_charges (model, lane, tenant, id) where output_tokens is not null;
"""

# The first job in line for every tenant and lane, and how long that tenant's answers were lately.
HEADS = """
select j.*, o.count as outputs, o.usual as usual_output
from unnest(%(tenants)s::text[]) as t(tenant)
cross join unnest(%(lanes)s::text[]) as l(lane)
cross join lateral (
    select id, tenant, lane, input_tokens, max_output, queued_at
    from sluice_jobs
    where model = %(model)s and lane = l.lane and tenant = t.tenant and state = 'queued'
      and not_before <= %(now)s and deadline > %(now)s
    order by deadline, seq
    limit 1
) as j
cross join lateral (
    select count(*), percentile_disc(0.9) within group (order by output_tokens) as usual
    from (
        select output_tokens from sluice_charges
        where model = %(model)s and lane = l.lane and tenant = t.tenant
          and output_tokens is not null
        order by id desc
        limit 50
    ) as recent
) as o
"""

ENOUGH_OUTPUTS = 10
# Few, because one lock decides anyway, and Postgres allows 100 in all unless told otherwise.
CONNECTIONS = 4
MINUTE = 60.0


@dataclass(frozen=True)
class Job:
    """A job that this server may run now. `attempt` tells it apart from earlier tries."""

    id: str
    attempt: int
    tenant: str
    lane: Lane
    model: str
    body: dict[str, Any]
    charge: int
    reserved: Cost


@dataclass(frozen=True)
class Done:
    response: dict[str, Any]
    input_tokens: int
    output_tokens: int
    # What the provider says is left, by the names of the limits: (limit, "requests", 37).
    remaining: Sequence[tuple[str, str, int]] = ()


@dataclass(frozen=True)
class Refused:
    """The provider said that its limit is reached (429)."""

    retry_after: float | None = None


@dataclass(frozen=True)
class Broke:
    """Nobody knows whether the provider did the work: a timeout, a lost connection or a 5xx."""

    problem: str


@dataclass(frozen=True)
class Rejected:
    """The request itself is wrong, so another try would end the same way."""

    status: int
    response: dict[str, Any]


Outcome = Done | Refused | Broke | Rejected


class Store:
    def __init__(
        self,
        pool: AsyncConnectionPool[AsyncConnection[DictRow]],
        config: Config,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._pool = pool
        self._config = config
        self._models = {model.name: model for model in config.models}
        self._tenants = [tenant.name for tenant in config.tenants]
        self._clock = clock

    @classmethod
    @asynccontextmanager
    async def open(
        cls, url: str, config: Config, *, clock: Callable[[], float] | None = None
    ) -> AsyncIterator[Store]:
        pool: AsyncConnectionPool[AsyncConnection[DictRow]] = AsyncConnectionPool(
            url, open=False, min_size=1, max_size=CONNECTIONS, kwargs={"row_factory": dict_row}
        )
        async with pool:
            store = cls(pool, config, clock=clock)
            await store._set_up()
            yield store

    async def _set_up(self) -> None:
        async with self._pool.connection() as db:
            # Two servers that start together would otherwise both try to create the tables.
            await db.execute("select pg_advisory_xact_lock(731_905_442)")
            await db.execute(SCHEMA)
            for name in self._models:
                await db.execute(
                    "insert into sluice_models (model) values (%s) on conflict do nothing", [name]
                )

    @asynccontextmanager
    async def _locked(self, model: str) -> AsyncIterator[tuple[AsyncConnection[DictRow], float]]:
        """A transaction that no other server can come between, and the time once it has begun."""
        async with self._pool.connection() as db:
            await db.execute("select 1 from sluice_models where model = %s for update", [model])
            yield db, await self._now(db)

    async def _now(self, db: AsyncConnection[DictRow]) -> float:
        if self._clock:
            return self._clock()
        # Not now(), which is when the transaction began. It may have waited for the lock.
        row = await _one(db, "select extract(epoch from clock_timestamp())::float8 as now")
        return float(row["now"])

    # Jobs come in

    async def submit(
        self,
        *,
        tenant: str,
        lane: Lane,
        model: str,
        body: dict[str, Any],
        input_tokens: int,
        max_output: int,
        deadline_seconds: float,
        idempotency_key: str | None = None,
    ) -> str:
        """Queue a job. The same idempotency key gives back the job that has it already."""
        job = str(uuid.uuid4())
        async with self._pool.connection() as db:
            now = await self._now(db)
            row = await _maybe(
                db,
                """
                insert into sluice_jobs (id, tenant, lane, model, body, input_tokens, max_output,
                    idempotency_key, queued_at, deadline)
                values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                on conflict (tenant, idempotency_key) do nothing
                returning id
                """,
                [job, tenant, lane, model, Json(body), input_tokens, max_output,
                 idempotency_key, now, now + deadline_seconds],
            )  # fmt: skip
            if row is None:
                row = await _one(
                    db,
                    "select id from sluice_jobs where tenant = %s and idempotency_key = %s",
                    [tenant, idempotency_key],
                )
            else:
                await _notify(db, "sluice_work", model)
            return str(row["id"])

    async def get(self, job: str, tenant: str) -> dict[str, Any] | None:
        async with self._pool.connection() as db:
            return await _maybe(
                db, "select * from sluice_jobs where id = %s and tenant = %s", [job, tenant]
            )

    async def cancel(self, job: str, model: str) -> bool:
        """Take a job out of the queue. One that is running has already been paid for."""
        async with self._locked(model) as (db, now):
            result = await db.execute(
                "update sluice_jobs set state = 'cancelled', status = 499, finished_at = %s"
                " where id = %s and state = 'queued'",
                [now, job],
            )
            return result.rowcount == 1

    # Jobs go out

    async def admit(self, model_name: str, worker: str) -> Job | float:
        """Start the next job if there is quota for it, and set that quota aside.

        If nothing can start, this returns how many seconds it takes until something may.
        """
        model = self._models[model_name]
        rules = self._config.rules(model)
        async with self._locked(model_name) as (db, now):
            held = await _one(
                db, "select held_until from sluice_models where model = %s", [model_name]
            )
            if held["held_until"] > now:
                return float(held["held_until"]) - now
            rows = await _all(
                db,
                HEADS,
                {"tenants": self._tenants, "lanes": list(LANES), "model": model_name, "now": now},
            )
            if not rows:
                return math.inf
            heads = [
                Head(
                    str(row["id"]),
                    row["lane"],
                    row["tenant"],
                    Cost(1, row["input_tokens"] + _expected_output(row, model)),
                    row["queued_at"],
                )
                for row in rows
            ]
            charges = await self._charges(db, model, now)
            result = choose(heads, charges, await _turns(db, model_name), rules, now)
            if isinstance(result, Wait):
                return math.inf if result.until is None else result.until - now
            await _save_turn(db, model_name, result)
            return await self._start(db, model_name, result.head, worker, now)

    async def _charges(
        self, db: AsyncConnection[DictRow], model: ModelConfig, now: float
    ) -> list[Charge]:
        longest = max(limit.seconds for limit in model.limits)
        rows = await _all(
            db,
            "select at, state, lane, requests, tokens from sluice_charges"
            " where model = %s and (at > %s or state = 'held')",
            [model.name, now - longest],
        )
        # A job that is still running counts as just started, however long ago that was. The
        # provider counts its answer when it is written, and that is yet to come.
        return [
            Charge(now if r["state"] == "held" else r["at"], r["lane"], r["requests"], r["tokens"])
            for r in rows
        ]

    async def _start(
        self, db: AsyncConnection[DictRow], model: str, head: Head, worker: str, now: float
    ) -> Job:
        row = await _one(
            db,
            """
            update sluice_jobs
            set state = 'running', attempt = attempt + 1, worker = %s, lease_until = %s,
                started_at = %s
            where id = %s
            returning attempt, body
            """,
            [worker, now + self._config.lease_seconds, now, head.job],
        )
        charge = await _one(
            db,
            "insert into sluice_charges (model, lane, tenant, job, attempt, state, at, requests,"
            " tokens) values (%s, %s, %s, %s, %s, 'held', %s, %s, %s) returning id",
            [model, head.lane, head.tenant, head.job, row["attempt"], now, head.cost.requests,
             head.cost.tokens],
        )  # fmt: skip
        return Job(
            head.job, row["attempt"], head.tenant, head.lane, model, row["body"], charge["id"],
            head.cost,
        )  # fmt: skip

    # Jobs end

    async def finish(self, job: Job, outcome: Outcome) -> bool:
        """Save how a try ended, and replace the quota set aside by what it really used.

        False means that this server was taken for dead and the job was given to another try.
        What it used still counts, but its answer doesn't.
        """
        async with self._locked(job.model) as (db, now):
            await self._settle(db, job, outcome, now)
            match outcome:
                case Done():
                    ours = await self._end(db, job, now, "done", 200, outcome.response)
                    await db.execute(
                        "update sluice_models set refusals = 0 where model = %s", [job.model]
                    )
                    await self._count_outside_use(db, job.model, outcome.remaining, now)
                case Rejected():
                    ours = await self._end(db, job, now, "failed", outcome.status, outcome.response)
                case Refused():
                    ours = await self._requeue(db, job, now)
                    await self._hold(db, job.model, outcome.retry_after, now)
                case Broke():
                    ours = await self._fail(db, job.id, job.attempt, outcome.problem, now)
            await _notify(db, "sluice_work", job.model)
            return ours

    async def _settle(
        self, db: AsyncConnection[DictRow], job: Job, outcome: Outcome, now: float
    ) -> None:
        output = None
        match outcome:
            case Done():
                state, tokens = "used", outcome.input_tokens + outcome.output_tokens
                output = outcome.output_tokens
            case Broke():
                # It may have been used, so it counts.
                state, tokens = "lost", job.reserved.tokens
            case Refused() | Rejected():
                state, tokens = "refused", 0
        await db.execute(
            "update sluice_charges set state = %s, at = %s, tokens = %s, output_tokens = %s"
            " where id = %s",
            [state, now, tokens, output, job.charge],
        )
        # The turn was paid for with a guess. Now the price is known.
        rules = self._config.rules(self._models[job.model])
        difference = turn_length(Cost(1, tokens), job.tenant, rules) - turn_length(
            job.reserved, job.tenant, rules
        )
        await db.execute(
            "update sluice_turns set finish = finish + %s"
            " where model = %s and lane = %s and tenant = %s",
            [difference, job.model, job.lane, job.tenant],
        )

    async def _end(
        self,
        db: AsyncConnection[DictRow],
        job: Job,
        now: float,
        state: str,
        status: int,
        response: dict[str, Any],
    ) -> bool:
        # A lapsed job that is back in the queue has had no other try yet, so this answer will do.
        result = await db.execute(
            "update sluice_jobs set state = %s, status = %s, response = %s, finished_at = %s"
            " where id = %s and attempt = %s and state in ('running', 'queued')",
            [state, status, Json(response), now, job.id, job.attempt],
        )
        await _notify(db, "sluice_done", job.id)
        return result.rowcount == 1

    async def _requeue(self, db: AsyncConnection[DictRow], job: Job, now: float) -> bool:
        result = await db.execute(
            "update sluice_jobs set state = 'queued', worker = null, lease_until = null"
            " where id = %s and attempt = %s and state = 'running'",
            [job.id, job.attempt],
        )
        return result.rowcount == 1

    async def _fail(
        self, db: AsyncConnection[DictRow], job: str, attempt: int, problem: str, now: float
    ) -> bool:
        """Try again a little later, unless it has failed too often."""
        row = await _maybe(
            db,
            """
            update sluice_jobs
            set failures = failures + 1, worker = null, lease_until = null,
                not_before = %(now)s + power(2, failures),
                state = case when failures + 1 < %(most)s then 'queued' else 'failed' end,
                status = case when failures + 1 < %(most)s then null else 502 end,
                finished_at = case when failures + 1 < %(most)s then null else %(now)s end,
                response = case when failures + 1 < %(most)s then null else %(response)s end
            where id = %(job)s and attempt = %(attempt)s and state = 'running'
            returning state
            """,
            {
                "now": now,
                "most": self._config.max_failures,
                "response": Json(error_body(problem, "provider_error")),
                "job": job,
                "attempt": attempt,
            },
        )
        if row and row["state"] == "failed":
            await _notify(db, "sluice_done", job)
        return row is not None

    async def _hold(
        self, db: AsyncConnection[DictRow], model: str, retry_after: float | None, now: float
    ) -> None:
        """Stop every server, not only the one that was refused."""
        await db.execute(
            """
            update sluice_models
            set refusals = refusals + 1,
                held_until = greatest(held_until, %s + coalesce(%s, least(power(2, refusals), 60)))
            where model = %s
            """,
            [now, retry_after, model],
        )

    async def _count_outside_use(
        self,
        db: AsyncConnection[DictRow],
        model_name: str,
        remaining: Iterable[tuple[str, str, int]],
        now: float,
    ) -> None:
        """If the provider says that less is left than we think, someone else used the rest."""
        limits = {limit.name: limit for limit in self._models[model_name].limits}
        missing = {"requests": 0, "tokens": 0}
        for name, unit, left in remaining:
            limit = limits[name]
            allowed = limit.requests if unit == "requests" else limit.tokens
            if allowed is None:
                continue
            row = await _one(
                db,
                "select coalesce(sum(requests), 0) as requests, coalesce(sum(tokens), 0) as tokens"
                " from sluice_charges where model = %s and (at > %s or state = 'held')",
                [model_name, now - limit.seconds],
            )
            missing[unit] = max(missing[unit], allowed - left - int(row[unit]))
        if any(missing.values()):
            await db.execute(
                "insert into sluice_charges (model, state, at, requests, tokens)"
                " values (%s, 'outside', %s, %s, %s)",
                [model_name, now, missing["requests"], missing["tokens"]],
            )

    # Looking after them

    async def renew(self, model: str, worker: str, jobs: Iterable[str]) -> None:
        """Tell the others that this server still works on these jobs."""
        async with self._locked(model) as (db, now):
            await db.execute(
                "update sluice_jobs set lease_until = %s"
                " where id = any(%s::uuid[]) and worker = %s and state = 'running'",
                [now + self._config.lease_seconds, list(jobs), worker],
            )

    async def sweep(self, model: str) -> None:
        """Give jobs of dead servers another try, and end those that waited too long."""
        async with self._locked(model) as (db, now):
            lapsed = await _all(
                db,
                "select id, attempt from sluice_jobs"
                " where model = %s and state = 'running' and lease_until < %s",
                [model, now],
            )
            for row in lapsed:
                # The dead server may have made its call, so what was set aside counts as used.
                await db.execute(
                    "update sluice_charges set state = 'lost', at = %s"
                    " where job = %s and attempt = %s and state = 'held'",
                    [now, row["id"], row["attempt"]],
                )
                await self._fail(
                    db, str(row["id"]), row["attempt"], "the server running this job died", now
                )
            late = await _all(
                db,
                "update sluice_jobs set state = 'expired', status = 504, finished_at = %s,"
                " response = %s where model = %s and state = 'queued' and deadline <= %s"
                " returning id",
                [now, Json(error_body("no quota before the deadline", "deadline")), model, now],
            )
            for row in late:
                await _notify(db, "sluice_done", str(row["id"]))
            if lapsed:
                await _notify(db, "sluice_work", model)

    async def forget_old(self) -> None:
        async with self._pool.connection() as db:
            old = await self._now(db) - self._config.keep_hours * 60 * MINUTE
            await db.execute("delete from sluice_jobs where finished_at < %s", [old])
            await db.execute("delete from sluice_charges where at < %s and state <> 'held'", [old])

    async def usage(self, model_name: str, tenant: str) -> dict[str, Any]:
        """How full each limit is, and what is waiting."""
        model = self._models[model_name]
        async with self._pool.connection() as db:
            now = await self._now(db)
            charges = await self._charges(db, model, now)
            waiting = await _all(
                db,
                "select lane, count(*) as jobs, count(*) filter (where tenant = %s) as yours"
                " from sluice_jobs where model = %s and state = 'queued' group by lane",
                [tenant, model_name],
            )
        return {
            "limits": [
                {
                    "name": limit.name,
                    "requests": {"used": sum(c.requests for c in recent), "of": limit.requests},
                    "tokens": {"used": sum(c.tokens for c in recent), "of": limit.tokens},
                }
                for limit in model.limits
                for recent in [[c for c in charges if c.at > now - limit.seconds]]
            ],
            "waiting": {r["lane"]: {"jobs": r["jobs"], "yours": r["yours"]} for r in waiting},
        }


def _expected_output(row: DictRow, model: ModelConfig) -> int:
    longest: int = row["max_output"]
    if model.reserve == "max_tokens" or row["outputs"] < ENOUGH_OUTPUTS:
        return longest
    return min(longest, row["usual_output"])


async def _turns(db: AsyncConnection[DictRow], model: str) -> Turns:
    clocks = await _all(db, "select lane, clock from sluice_clocks where model = %s", [model])
    turns = await _all(
        db, "select lane, tenant, finish from sluice_turns where model = %s", [model]
    )
    return Turns(
        {row["lane"]: row["clock"] for row in clocks},
        {(row["lane"], row["tenant"]): row["finish"] for row in turns},
    )


async def _save_turn(db: AsyncConnection[DictRow], model: str, admit: Admit) -> None:
    await db.execute(
        "insert into sluice_clocks (model, lane, clock) values (%s, %s, %s)"
        " on conflict (model, lane) do update set clock = excluded.clock",
        [model, admit.head.lane, admit.clock],
    )
    await db.execute(
        "insert into sluice_turns (model, lane, tenant, finish) values (%s, %s, %s, %s)"
        " on conflict (model, lane, tenant) do update set finish = excluded.finish",
        [model, admit.head.lane, admit.head.tenant, admit.finish],
    )


def error_body(message: str, kind: str) -> dict[str, Any]:
    """An error as OpenAI's API writes it, so that its clients can read it."""
    return {"error": {"message": message, "type": kind, "code": kind, "param": None}}


async def _notify(db: AsyncConnection[DictRow], channel: str, payload: str) -> None:
    await db.execute("select pg_notify(%s, %s)", [channel, payload])


async def _all(db: AsyncConnection[DictRow], query: str, args: Any = None) -> list[DictRow]:
    return await (await db.execute(query, args)).fetchall()


async def _maybe(db: AsyncConnection[DictRow], query: str, args: Any = None) -> DictRow | None:
    return await (await db.execute(query, args)).fetchone()


async def _one(db: AsyncConnection[DictRow], query: str, args: Any = None) -> DictRow:
    row = await _maybe(db, query, args)
    if row is None:
        raise LookupError("a row that has to exist is missing")
    return row
