import asyncio
import random

from bench.simulate import SimJob, simulate_fifo, simulate_retries, simulate_sluice
from sluice.config import Config
from sluice.fake import answer_seconds
from sluice.policy import Limit
from sluice.store import Done, Job, Store

LIMITS = [Limit("minute", 60, 10, 8_000)]


def workload(seed: int, jobs: int = 80) -> list[SimJob]:
    rng = random.Random(seed)
    return [
        SimJob(
            id=number,
            at=rng.uniform(0, 300),
            tenant=rng.choice("abb"),
            lane=rng.choice(["urgent", "batch"]),
            tokens_in=rng.randint(50, 1_500),
            tokens_out=rng.randint(10, 900),
            max_output=1_000,
            wait_at_most=100_000,
        )
        for number in range(jobs)
    ]


def test_the_simulator_admits_the_same_jobs_as_the_real_store(url: str) -> None:
    config = Config.model_validate(
        {
            "tenants": [{"name": "a", "key_env": "a", "weight": 2}, {"name": "b", "key_env": "b"}],
            "models": [
                {
                    "name": "m",
                    "base_url": "x",
                    "limits": [{"name": "minute", "seconds": 60, "requests": 10, "tokens": 8_000}],
                }
            ],
            "lease_seconds": 100_000,
        }
    )
    jobs = {job.id: job for job in workload(1)}
    expected = simulate_sluice(jobs.values(), config.rules(config.models[0]))
    assert len(expected.order) == len(jobs)
    now = 0.0

    async def replay() -> list[int]:
        """Go through the same moments, but let Postgres do the work."""
        nonlocal now
        order: list[int] = []
        running: dict[int, tuple[float, Job]] = {}
        arrivals = sorted(jobs.values(), key=lambda job: job.at)
        wake = float("inf")
        async with Store.open(url, config, clock=lambda: now) as store:
            while arrivals or running or wake < float("inf"):
                next_end = min((at for at, _ in running.values()), default=float("inf"))
                next_arrival = arrivals[0].at if arrivals else float("inf")
                now = min(next_arrival, next_end, wake)
                if now == next_arrival:
                    job = arrivals.pop(0)
                    await store.submit(
                        tenant=job.tenant, lane=job.lane, model="m", body={"number": job.id},
                        input_tokens=job.tokens_in, max_output=job.max_output,
                        deadline_seconds=job.wait_at_most,
                    )  # fmt: skip
                elif now == next_end:
                    number = min(running, key=lambda n: running[n][0])
                    _, started = running.pop(number)
                    done = Done({}, jobs[number].tokens_in, jobs[number].tokens_out)
                    assert await store.finish(started, done)
                while isinstance(result := await store.admit("m", "w"), Job):
                    number = result.body["number"]
                    order.append(number)
                    running[number] = (now + answer_seconds(jobs[number].tokens_out), result)
                wake = now + result
        return order

    assert asyncio.run(replay()) == expected.order


def test_never_refused_when_every_guess_is_high_enough() -> None:
    for seed in range(5):
        jobs = workload(seed)
        rules = Config.model_validate(
            {
                "tenants": [{"name": "a", "key_env": "a"}],
                "models": [
                    {"name": "m", "base_url": "x", "limits": [
                        {"name": "minute", "seconds": 60, "requests": 10, "tokens": 8_000}]}
                ],
            }
        )  # fmt: skip
        result = simulate_sluice(jobs, rules.rules(rules.models[0]), reserve="max_tokens")
        assert result.refused == 0
        assert len(result.ended) == len(jobs)


def test_the_others_finish_everything_too() -> None:
    jobs = workload(3)
    assert len(simulate_fifo(jobs, LIMITS, until=1e9).ended) == len(jobs)
    retries = simulate_retries(jobs, LIMITS, until=1e9)
    assert len(retries.ended) == len(jobs) and retries.refused > 0
