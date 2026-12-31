"""Kills servers while they work, and accounts for every job.

uv run python -m bench.crash postgresql://sluice:sluice@127.0.0.1:54329/sluice
"""

from __future__ import annotations

import random
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import httpx
import psycopg

from .servers import headers, request, running

TRIALS, AT_ONCE, JOBS = 20, 5, 100
LIMITS = [{"name": "window", "seconds": 3, "requests": 40, "tokens": 40_000}]


def trial(task: tuple[int, str]) -> Counter[str]:
    """Two servers work, and one of them is killed and started again, three times."""
    seed, database = task
    rng = random.Random(seed)
    schema = f"crash_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(database, autocommit=True) as db:
        db.execute(f"create schema {schema}")
        try:
            url = f"{database}?options=-csearch_path%3D{schema}"
            with running(url, LIMITS, ["a"], lease_seconds=1.5, max_failures=10) as servers:
                with httpx.Client(headers=headers("a")) as client:
                    for number in range(JOBS):
                        body = request(rng.randint(50, 300), rng.randint(20, 300), str(number))
                        client.post(servers.urls[2] + "/v1/jobs", json=body).raise_for_status()
                victims = [1, 2]
                for _ in range(3):
                    time.sleep(rng.uniform(0.3, 1.2))
                    victim = victims.pop(0)
                    servers.kill(victim)
                    victims.append(servers.start())
                end = time.monotonic() + 40
                while (
                    time.monotonic() < end
                    and db.execute(
                        f"select 1 from {schema}.sluice_jobs where finished_at is null limit 1"
                    ).fetchone()
                ):
                    time.sleep(0.2)
                calls = servers.calls()
            rows = db.execute(f"select state, attempt from {schema}.sluice_jobs").fetchall()
        finally:
            db.execute(f"drop schema {schema} cascade")
    let_in = Counter(call["ref"] for call in calls if not call["refused"])
    return Counter(
        {
            "jobs": len(rows),
            "answered once": sum(state == "done" for state, _ in rows),
            "not answered": sum(state != "done" for state, _ in rows),
            "interrupted by a kill": sum(attempt > 1 for _, attempt in rows),
            "paid for more than once": sum(number > 1 for number in let_in.values()),
            "refused by the provider": len(calls) - sum(let_in.values()),
        }
    )


def main() -> None:
    total: Counter[str] = Counter()
    with ThreadPoolExecutor(AT_ONCE) as pool:
        for counted in pool.map(trial, [(seed, sys.argv[1]) for seed in range(TRIALS)]):
            total.update(counted)
    print(f"{TRIALS} trials, {3 * TRIALS} servers killed")
    for name, number in total.items():
        print(f"  {name}: {number:,}")


if __name__ == "__main__":
    main()
