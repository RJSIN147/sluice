"""How many jobs a second Postgres can admit, and what a long ledger does to that.

uv run python -m bench.speed postgresql://sluice:sluice@127.0.0.1:54329/sluice
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import time
import uuid

import psycopg

from sluice.config import Config
from sluice.store import Done, Job, Store

CONFIG = Config.model_validate(
    {
        "tenants": [{"name": f"t{i}", "key_env": "x"} for i in range(10)],
        "models": [
            {
                "name": "m",
                "base_url": "x",
                "limits": [
                    {"name": "minute", "seconds": 60, "requests": 10**9, "tokens": 10**9},
                    {"name": "day", "seconds": 86_400, "requests": 10**9, "tokens": 10**9},
                ],
            }
        ],
    }
)


async def measure(url: str, queued: int, charges: int, servers: int) -> None:
    schema = f"speed_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(url, autocommit=True) as db:
        db.execute(f"create schema {schema}")
        try:
            async with Store.open(f"{url}?options=-csearch_path%3D{schema}", CONFIG) as store:
                db.execute(f"set search_path = {schema}")
                db.execute(
                    "insert into sluice_jobs (id, tenant, lane, model, body, input_tokens,"
                    " max_output, queued_at, deadline) select gen_random_uuid(), 't' || i %% 10,"
                    " 'batch', 'm', '{}', 100, 1000, 0, 1e12 from generate_series(1, %s) i",
                    [queued],
                )
                db.execute(
                    "insert into sluice_charges (model, lane, tenant, state, at, requests, tokens,"
                    " output_tokens) select 'm', 'batch', 't' || i %% 10, 'used',"
                    " extract(epoch from now()) - random() * 80000, 1, 500, 200"
                    " from generate_series(1, %s) i",
                    [charges],
                )
                db.execute("analyze")
                times: list[float] = []

                async def work(name: str, end: float) -> None:
                    while time.perf_counter() < end:
                        began = time.perf_counter()
                        job = await store.admit("m", name)
                        times.append(time.perf_counter() - began)
                        assert isinstance(job, Job)
                        await store.finish(job, Done({}, 100, 200))

                began = time.perf_counter()
                await asyncio.gather(*(work(f"w{i}", began + 5) for i in range(servers)))
                rate = len(times) / (time.perf_counter() - began)
                median = 1_000 * statistics.median(times)
                print(
                    f"| {queued:,} | {charges:,} | {servers} | {rate:,.0f} | {median:.1f} ms |",
                    flush=True,
                )
        finally:
            db.execute(f"drop schema {schema} cascade")


async def main() -> None:
    print("| Queued | Charges in the last day | Servers | Jobs a second | Median admission |")
    print("|---|---|---|---|---|")
    for queued, charges, servers in (
        (10_000, 100, 1), (10_000, 100, 4), (100_000, 100, 1), (100_000, 5_000, 1),
        (100_000, 50_000, 1),
    ):  # fmt: skip
        await measure(sys.argv[1], queued, charges, servers)


if __name__ == "__main__":
    asyncio.run(main())
