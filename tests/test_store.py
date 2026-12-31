import asyncio
import math
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from sluice.config import Config
from sluice.store import Broke, Done, Job, Refused, Rejected, Store


class Clock:
    now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


Test = Callable[[Store, Clock], Awaitable[None]]


def config(**model: Any) -> Config:
    settings: dict[str, Any] = {
        "name": "m",
        "base_url": "http://provider",
        "limits": [{"name": "minute", "seconds": 60, "requests": 10, "tokens": 10_000}],
        "guaranteed": {"urgent": 0, "batch": 0},
        "headers": {"requests": "minute", "tokens": "minute"},
        **model,
    }
    tenants = [{"name": name, "key_env": name} for name in ("a", "b")]
    return Config.model_validate({"tenants": tenants, "models": [settings]})


def run(url: str, test: Test, **model: Any) -> None:
    async def go() -> None:
        clock = Clock()
        async with Store.open(url, config(**model), clock=clock) as store:
            await test(store, clock)

    asyncio.run(go())


async def submit(store: Store, tenant: str = "a", **changes: Any) -> str:
    job: dict[str, Any] = {
        "tenant": tenant, "lane": "urgent", "model": "m", "body": {"messages": []},
        "input_tokens": 100, "max_output": 900, "deadline_seconds": 1_000, **changes,
    }  # fmt: skip
    return await store.submit(**job)


async def admit(store: Store, worker: str = "w1") -> Job:
    job = await store.admit("m", worker)
    assert isinstance(job, Job), f"nothing was admitted, but {job}"
    return job


async def state(store: Store, job: str, tenant: str = "a") -> dict[str, Any]:
    row = await store.get(job, tenant)
    assert row is not None
    return row


async def used(store: Store) -> tuple[int, int]:
    limit = (await store.usage("m", "a"))["limits"][0]
    return limit["requests"]["used"], limit["tokens"]["used"]


def test_a_job_from_start_to_end(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        assert await store.admit("m", "w1") == math.inf
        job_id = await submit(store)
        job = await admit(store)
        assert (job.id, job.attempt, job.reserved.tokens) == (job_id, 1, 1_000)
        assert await used(store) == (1, 1_000)
        assert await store.finish(job, Done({"ok": True}, 120, 30))
        assert await used(store) == (1, 150)
        row = await state(store, job_id)
        assert (row["state"], row["response"]) == ("done", {"ok": True})
        assert await store.get(job_id, "b") is None

    run(url, test)


def test_servers_that_ask_at_once_never_go_over_the_limit(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        for _ in range(30):
            await submit(store)
        results = await asyncio.gather(*(store.admit("m", f"w{i}") for i in range(30)))
        jobs = [result for result in results if isinstance(result, Job)]
        assert len(jobs) == 10
        assert len({job.id for job in jobs}) == 10

    run(url, test)


def test_a_running_job_counts_however_long_it_takes(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        await submit(store, max_output=9_000)
        await submit(store, max_output=9_000)
        await admit(store)
        clock.now += 300
        assert await store.admit("m", "w1") == 60

    run(url, test)


def test_a_dead_server_loses_its_job_and_its_late_answer(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store)
        first = await admit(store, "dead")
        clock.now += 16
        await store.sweep("m")
        assert (await state(store, job_id))["state"] == "queued"
        assert await used(store) == (1, 1_000)  # The provider may have done the work.
        clock.now += 2
        second = await admit(store, "alive")
        assert (second.id, second.attempt) == (job_id, 2)

        assert not await store.finish(first, Done({"from": "dead"}, 100, 50))
        assert (await state(store, job_id))["state"] == "running"
        assert await used(store) == (2, 1_150)  # Now it's known what the first try used.
        assert await store.finish(second, Done({"from": "alive"}, 100, 50))
        assert (await state(store, job_id))["response"] == {"from": "alive"}

    run(url, test)


def test_a_server_that_renews_keeps_its_job(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store)
        await admit(store)
        for _ in range(10):
            clock.now += 10
            await store.renew("m", "w1", [job_id])
            await store.sweep("m")
        assert (await state(store, job_id))["state"] == "running"

    run(url, test)


def test_a_late_answer_is_used_if_nobody_else_has_started(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store)
        slow = await admit(store)
        clock.now += 16
        await store.sweep("m")
        assert await store.finish(slow, Done({"late": True}, 100, 50))
        assert (await state(store, job_id))["response"] == {"late": True}
        clock.now += 60
        assert await store.admit("m", "w2") == math.inf

    run(url, test)


def test_a_server_only_keeps_the_jobs_it_still_works_on(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store)
        await admit(store, "w1")
        clock.now += 16
        await store.renew("m", "w1", [])
        await store.renew("m", "w2", [job_id])
        await store.sweep("m")
        assert (await state(store, job_id))["state"] == "queued"

    run(url, test)


def test_any_text_can_be_stored(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store, body={"messages": ["\x00 \U0001f600"]})
        job = await admit(store)
        assert await store.finish(job, Done(job.body, 1, 1))
        assert (await state(store, job_id))["response"] == {"messages": ["\x00 \U0001f600"]}

    run(url, test)


def test_a_job_that_kills_every_server_is_given_up(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store)
        for _ in range(3):
            clock.now += 100
            await admit(store)
            clock.now += 16
            await store.sweep("m")
        row = await state(store, job_id)
        assert (row["state"], row["status"], row["attempt"]) == ("failed", 502, 3)

    run(url, test)


def test_a_refusal_stops_every_server_and_is_not_a_failure(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store)
        assert await store.finish(await admit(store, "w1"), Refused(7))
        assert await store.admit("m", "w2") == 7
        row = await state(store, job_id)
        assert (row["state"], row["failures"]) == ("queued", 0)
        assert await used(store) == (1, 0)
        clock.now += 7
        assert (await admit(store, "w2")).attempt == 2

    run(url, test)


def test_refusals_without_a_time_wait_longer_and_longer(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        await submit(store)
        waits = []
        for _ in range(4):
            await store.finish(await admit(store), Refused())
            wait = await store.admit("m", "w1")
            assert isinstance(wait, float)
            waits.append(wait)
            clock.now += wait
        assert waits == [1, 2, 4, 8]

    run(url, test)


def test_a_broken_call_is_tried_again_and_then_given_up(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store)
        for _ in range(3):
            await store.finish(await admit(store), Broke("timeout"))
            assert await store.admit("m", "w1") == math.inf
            clock.now += 30
        assert (await state(store, job_id))["status"] == 502

    run(url, test)


def test_a_wrong_request_is_not_tried_again(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store)
        await store.finish(await admit(store), Rejected(400, {"error": "bad"}))
        row = await state(store, job_id)
        assert (row["state"], row["status"], row["response"]) == ("failed", 400, {"error": "bad"})

    run(url, test)


def test_a_job_ends_when_its_deadline_passes_in_the_queue(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        job_id = await submit(store, deadline_seconds=5)
        clock.now += 5
        assert await store.admit("m", "w1") == math.inf
        await store.sweep("m")
        assert (await state(store, job_id))["status"] == 504

    run(url, test)


def test_the_earliest_deadline_of_a_tenant_goes_first(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        await submit(store, deadline_seconds=100)
        sooner = await submit(store, deadline_seconds=50)
        assert (await admit(store)).id == sooner

    run(url, test)


def test_the_same_idempotency_key_is_the_same_job(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        first = await submit(store, idempotency_key="k")
        assert await submit(store, idempotency_key="k") == first
        assert await submit(store, "b", idempotency_key="k") != first

    run(url, test)


def test_only_a_waiting_job_can_be_cancelled(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        running, waiting = await submit(store), await submit(store)
        await admit(store)
        assert not await store.cancel(running, "m")
        assert await store.cancel(waiting, "m")
        assert await store.admit("m", "w1") == math.inf

    run(url, test)


def test_use_of_the_key_by_others_is_noticed_once(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        for requests_left, tokens_left, expected in (
            (5, 4_000, (5, 6_000)),
            (4, 3_900, (6, 6_100)),
        ):
            await submit(store)
            left = [("minute", "requests", requests_left), ("minute", "tokens", tokens_left)]
            await store.finish(await admit(store), Done({}, 50, 50, left))
            assert await used(store) == expected

    run(url, test)


def test_learns_how_long_answers_usually_are(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        for length in range(10, 110, 10):
            await submit(store)
            job = await admit(store)
            assert job.reserved.tokens == 1_000
            await store.finish(job, Done({}, 100, length))
        clock.now += 60
        await submit(store)
        assert (await admit(store)).reserved.tokens == 100 + 90

    run(url, test)


def test_turns_are_paid_with_the_real_price(url: str) -> None:
    async def test(store: Store, clock: Clock) -> None:
        """Both set aside the same, but a's answers turn out long and b's short."""
        order = []
        for tenant in "ab" * 20:
            await submit(store, tenant, deadline_seconds=10_000)
        for _ in range(20):
            job = await admit(store)
            order.append(job.tenant)
            await store.finish(job, Done({}, 100, 900 if job.tenant == "a" else 0))
            clock.now += 60
        assert order.count("b") > 5 * order.count("a")

    only_tokens = [{"name": "minute", "seconds": 60, "tokens": 10_000}]
    run(url, test, reserve="max_tokens", limits=only_tokens, headers={})


@pytest.mark.parametrize("bad", [{"limits": [{"name": "minute", "seconds": 60, "requests": 1}],
                                  "guaranteed": {"urgent": 0.2}},
                                 {"guaranteed": {"urgent": 0.6, "batch": 0.4}},
                                 {"headers": {"tokens": "hour"}}])  # fmt: skip
def test_impossible_settings_are_refused(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        config(**bad)
