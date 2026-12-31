"""Replays a workload against pretend limits, with a pretend clock. An hour takes a second or two.

Sluice's side uses the real `choose`. Only the bookkeeping around it, which is Postgres in the
server, is done in memory. `tests/test_simulate.py` checks that the two admit the same jobs.
"""

from __future__ import annotations

import heapq
import random
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import count
from typing import Literal

from sluice.fake import Counts, FakeLimits, answer_seconds
from sluice.policy import Charge, Cost, Head, Lane, Limit, Rules, Turns, Wait, choose, turn_length
from sluice.store import ENOUGH_OUTPUTS


@dataclass(frozen=True)
class SimJob:
    id: int
    at: float
    tenant: str
    lane: Lane
    tokens_in: int
    tokens_out: int
    max_output: int
    wait_at_most: float


@dataclass
class Result:
    started: dict[int, float] = field(default_factory=dict)
    ended: dict[int, float] = field(default_factory=dict)
    refused: int = 0
    order: list[int] = field(default_factory=list)


class Events:
    def __init__(self) -> None:
        self._heap: list[tuple[float, int, Callable[[float], None]]] = []
        self._numbers = count()

    def add(self, at: float, action: Callable[[float], None]) -> None:
        heapq.heappush(self._heap, (at, next(self._numbers), action))

    def run(self, until: float) -> None:
        while self._heap and self._heap[0][0] <= until:
            at, _, action = heapq.heappop(self._heap)
            action(at)


@dataclass
class _Held:
    job: SimJob
    cost: Cost


class Sluice:
    """The server, with lists where it has tables."""

    def __init__(
        self,
        rules: Rules,
        provider: FakeLimits,
        events: Events,
        result: Result,
        *,
        reserve: Literal["learned", "max_tokens"] = "learned",
        max_running: int = 64,
        first_come: bool = False,
    ) -> None:
        self._rules = rules
        self._provider = provider
        self._events = events
        self._result = result
        self._reserve = reserve
        self._max_running = max_running
        self._first_come = first_come
        self._queues: defaultdict[tuple[Lane, str], list[tuple[float, int, SimJob]]] = defaultdict(
            list
        )
        self._charges: deque[Charge] = deque()
        self._held: dict[int, _Held] = {}
        self._turns = Turns({}, {})
        self._outputs: defaultdict[tuple[Lane, str], deque[int]] = defaultdict(
            lambda: deque(maxlen=50)
        )
        self._stopped_until = 0.0
        self._wake = float("inf")

    def submit(self, job: SimJob, now: float) -> None:
        self._queue(job)
        self._admit(now)

    def _queue(self, job: SimJob) -> None:
        place = job.at if self._first_come else job.at + job.wait_at_most
        heapq.heappush(self._queues[job.lane, job.tenant], (place, job.id, job))

    def _expected_output(self, job: SimJob) -> int:
        seen = sorted(self._outputs[job.lane, job.tenant])
        if self._reserve == "max_tokens" or len(seen) < ENOUGH_OUTPUTS:
            return job.max_output
        return min(job.max_output, seen[-(-9 * len(seen) // 10) - 1])

    def _heads(self, now: float) -> list[Head]:
        heads = []
        for (lane, tenant), queue in self._queues.items():
            while queue and queue[0][2].at + queue[0][2].wait_at_most <= now:
                heapq.heappop(queue)
            if queue:
                job = queue[0][2]
                cost = Cost(1, job.tokens_in + self._expected_output(job))
                heads.append(Head(str(job.id), lane, tenant, cost, job.at))
        return heads

    def _admit(self, now: float) -> None:
        longest = max(limit.seconds for limit in self._rules.limits)
        while self._charges and self._charges[0].at <= now - longest:
            self._charges.popleft()
        while len(self._held) < self._max_running:
            if self._stopped_until > now:
                return self._wake_at(self._stopped_until)
            held = [Charge(now, h.job.lane, 1, h.cost.tokens) for h in self._held.values()]
            choice = choose(
                self._heads(now), [*self._charges, *held], self._turns, self._rules, now
            )
            if isinstance(choice, Wait):
                if choice.until is not None:
                    self._wake_at(choice.until)
                return
            head = choice.head
            self._turns = Turns(
                {**self._turns.clock, head.lane: choice.clock},
                {**self._turns.finish, (head.lane, head.tenant): choice.finish},
            )
            self._start(heapq.heappop(self._queues[head.lane, head.tenant])[2], head.cost, now)

    def _wake_at(self, at: float) -> None:
        def wake(now: float) -> None:
            if now >= self._wake:
                self._wake = float("inf")
            self._admit(now)

        if at < self._wake:
            self._wake = at
            self._events.add(at, wake)

    def _start(self, job: SimJob, cost: Cost, now: float) -> None:
        wait = self._provider.arrive(now, job.tokens_in, job.max_output)
        if wait is not None:
            self._stopped_until = now + wait
            self._settle(job, cost, 0, now)
            self._queue(job)
            return
        self._held[job.id] = _Held(job, cost)
        self._result.started[job.id] = now
        self._result.order.append(job.id)
        self._events.add(now + answer_seconds(job.tokens_out), lambda at: self._end(job, at))

    def _end(self, job: SimJob, now: float) -> None:
        self._provider.answer(now, job.tokens_out)
        self._result.ended[job.id] = now
        self._outputs[job.lane, job.tenant].append(job.tokens_out)
        cost = self._held.pop(job.id).cost
        self._settle(job, cost, job.tokens_in + job.tokens_out, now)
        self._admit(now)

    def _settle(self, job: SimJob, reserved: Cost, tokens: int, now: float) -> None:
        self._charges.append(Charge(now, job.lane, 1, tokens))
        key = (job.lane, job.tenant)
        difference = turn_length(Cost(1, tokens), job.tenant, self._rules) - turn_length(
            reserved, job.tenant, self._rules
        )
        finish = {**self._turns.finish, key: self._turns.finish[key] + difference}
        self._turns = Turns(self._turns.clock, finish)


def simulate_sluice(
    jobs: Iterable[SimJob],
    rules: Rules,
    *,
    counts: Counts = "output",
    reserve: Literal["learned", "max_tokens"] = "learned",
    until: float = float("inf"),
    first_come: bool = False,
) -> Result:
    events, result = Events(), Result()
    provider = FakeLimits(rules.limits, counts)
    sluice = Sluice(rules, provider, events, result, reserve=reserve, first_come=first_come)
    for job in jobs:
        events.add(job.at, lambda now, job=job: sluice.submit(job, now))  # type: ignore[misc]
    events.run(until)
    result.refused = provider.refused
    return result


def simulate_fifo(jobs: Iterable[SimJob], limits: Sequence[Limit], until: float) -> Result:
    """One line for everybody, with the same care for the limits."""
    one_line = [replace(job, tenant="all", lane="urgent") for job in jobs]
    return simulate_sluice(one_line, Rules(limits), until=until, first_come=True)


def simulate_split(
    jobs: Sequence[SimJob], limits: Sequence[Limit], urgent_share: float, until: float
) -> Result:
    """Two separate quotas, as with a key or a project for each kind of work."""
    whole = Result()
    for lane, share in (("urgent", urgent_share), ("batch", 1 - urgent_share)):
        part = [
            Limit(
                x.name,
                x.seconds,
                int(x.requests * share) if x.requests else None,
                int(x.tokens * share) if x.tokens else None,
            )
            for x in limits
        ]
        result = simulate_fifo([job for job in jobs if job.lane == lane], part, until)
        whole.started |= result.started
        whole.ended |= result.ended
        whole.refused += result.refused
    return whole


def simulate_retries(
    jobs: Iterable[SimJob], limits: Sequence[Limit], until: float, seed: int = 0
) -> Result:
    """No queue at all: every client calls the provider, and tries again when it is refused.

    They wait as long as the provider says, plus a random time that doubles with every refusal.
    """
    events, result, provider = Events(), Result(), FakeLimits(limits)
    rng = random.Random(seed)

    def attempt(job: SimJob, tries: int, now: float) -> None:
        if now > job.at + job.wait_at_most:
            return
        wait = provider.arrive(now, job.tokens_in, job.max_output)
        if wait is not None:
            wait += rng.uniform(0, min(60, 0.5 * 2**tries))
            events.add(now + wait, lambda at: attempt(job, tries + 1, at))
            return
        result.started[job.id] = now

        def end(at: float) -> None:
            provider.answer(at, job.tokens_out)
            result.ended[job.id] = at

        events.add(now + answer_seconds(job.tokens_out), end)

    for job in jobs:
        events.add(job.at, lambda now, job=job: attempt(job, 0, now))  # type: ignore[misc]
    events.run(until)
    result.refused = provider.refused
    return result
