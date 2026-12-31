"""Real servers, real HTTP, real time: an urgent tenant next to one that submits 400 batch jobs.

docker run -d --rm --name sluice-bench-redis -p 127.0.0.1:56379:6379 redis:7-alpine
uv run --group bench python -m bench.live DATABASE_URL redis://127.0.0.1:56379

The provider allows 40 requests in any 20 seconds. An urgent request comes every 2 seconds on
average and has to be answered within 10. The batch jobs come after 10 seconds, and 50 of them are
sent at a time. Whoever is refused tries again, after the time that the provider or the gateway
gives plus a random one.

LiteLLM runs in one process, with priorities (0 for urgent, 100 for batch), once with its scheduler
and once with its newer `dynamic_queue`. Sluice runs as two servers.
"""

from __future__ import annotations

import asyncio
import random
import statistics
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import httpx
import psycopg

from .servers import MODEL, Servers, headers, request, running

WINDOW = {"name": "window", "seconds": 20, "requests": 40, "tokens": 40_000}
SECONDS = 60.0
ON_TIME = 10.0
BATCH_AT, BATCH_JOBS, AT_ONCE = 10.0, 400, 50
WAYS = ["retries", "litellm scheduler", "litellm dynamic_queue", "sluice", "sluice, no shares"]

# Sends one request and says whether it was answered, or how long to wait before the next try.
Send = Callable[[dict[str, Any], bool, float], Awaitable[float | None]]


async def workload(send: Send, seed: int) -> tuple[list[float], int]:
    """How long every urgent answer took, and how many batch jobs were done."""
    rng = random.Random(seed)
    began = time.monotonic()
    waits: list[float] = []
    done = 0

    async def until_answered(body: dict[str, Any], urgent: bool, end: float) -> bool:
        tries = 0
        while (left := end - time.monotonic()) > 0:
            try:
                again = await asyncio.wait_for(send(body, urgent, left), left)
            except TimeoutError:
                return False
            if again is None:
                return True
            await asyncio.sleep(again + rng.uniform(0, min(10, 0.5 * 2**tries)))
            tries += 1
        return False

    async def urgent(at: float, body: dict[str, Any]) -> None:
        await asyncio.sleep(began + at - time.monotonic())
        start = time.monotonic()
        answered = await until_answered(body, True, start + ON_TIME)
        waits.append(time.monotonic() - start if answered else float("inf"))

    slots = asyncio.Semaphore(AT_ONCE)

    async def batch(body: dict[str, Any]) -> None:
        nonlocal done
        await asyncio.sleep(began + BATCH_AT - time.monotonic())
        async with slots:
            answered = await until_answered(body, False, began + SECONDS)
        done += answered

    def body() -> dict[str, Any]:
        return request(rng.randint(100, 600), rng.randint(50, 300))

    arrivals, at = [], rng.expovariate(0.5)
    while at < SECONDS - ON_TIME:
        arrivals.append(at)
        at += rng.expovariate(0.5)
    async with asyncio.TaskGroup() as group:
        for at in arrivals:
            group.create_task(urgent(at, body()))
        for _ in range(BATCH_JOBS):
            group.create_task(batch(body()))
    return waits, done


def directly(client: httpx.AsyncClient, url: str) -> Send:
    async def send(body: dict[str, Any], urgent: bool, left: float) -> float | None:
        reply = await client.post(url + "/v1/chat/completions", json=body, timeout=left)
        return None if reply.status_code == 200 else float(reply.headers["retry-after"])

    return send


def with_litellm(url: str, redis: str, dynamic_queue: bool) -> Send:
    import litellm

    litellm.suppress_debug_info = True
    host, port = redis.removeprefix("redis://").split(":")
    router = litellm.Router(
        model_list=[
            {
                "model_name": MODEL,
                "litellm_params": {
                    "model": f"openai/{MODEL}",
                    "api_base": url + "/v1",
                    "api_key": "x",
                },
                "model_info": {"id": uuid.uuid4().hex},
            }
        ],
        redis_host=host,
        redis_port=int(port),
        default_priority=100,
        num_retries=2,
        dynamic_queue={"enabled": True, "max_waiting": 64, "queue_timeout": 30}
        if dynamic_queue
        else None,
    )

    async def send(body: dict[str, Any], urgent: bool, left: float) -> float | None:
        try:
            await router.acompletion(**{**body, "timeout": left}, priority=0 if urgent else 100)
        except (
            litellm.RateLimitError,
            litellm.Timeout,
            litellm.ServiceUnavailableError,
            litellm.types.router.RouterRateLimitError,
        ) as error:
            return float(getattr(error, "cooldown_time", None) or 0.5)
        except (litellm.InternalServerError, litellm.APIConnectionError) as error:
            # Not expected, but a client would try again.
            print(f"{type(error).__name__}: {str(error)[:200]}", file=sys.stderr, flush=True)
            return 0.5
        return None

    return send


def with_sluice(client: httpx.AsyncClient, servers: Servers) -> Send:
    turn = 0

    async def send(body: dict[str, Any], urgent: bool, left: float) -> float | None:
        nonlocal turn
        turn += 1
        who = headers(
            "support" if urgent else "reports",
            lane="urgent" if urgent else "batch",
            deadline=str(left),
        )
        url = servers.urls[1 + turn % 2] + "/v1/chat/completions"
        reply = await client.post(url, json=body, headers=who, timeout=left + 5)
        return None if reply.status_code == 200 else 0.5

    return send


async def drive(way: str, servers: Servers, redis: str, seed: int) -> tuple[list[float], int]:
    limits = httpx.Limits(max_connections=500)
    async with httpx.AsyncClient(limits=limits) as client:
        if way == "retries":
            send = directly(client, servers.provider)
        elif way.startswith("sluice"):
            send = with_sluice(client, servers)
        else:
            send = with_litellm(servers.provider, redis, way.endswith("queue"))
        return await workload(send, seed)


def one(task: tuple[str, int, str, str]) -> tuple[str, dict[str, float]]:
    way, seed, database, redis = task
    schema = f"live_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(database, autocommit=True) as db:
        db.execute(f"create schema {schema}")
        try:
            url = f"{database}?options=-csearch_path%3D{schema}"
            count = 2 if way.startswith("sluice") else 0
            shares = {} if way == "sluice, no shares" else {"urgent": 0.2, "batch": 0.1}
            with running(url, [WINDOW], ["support", "reports"], servers=count,
                         model={"max_running": 40, "guaranteed": shares}) as servers:  # fmt: skip
                waits, done = asyncio.run(drive(way, servers, redis, seed))
                calls = servers.calls()
        finally:
            db.execute(f"drop schema {schema} cascade")
    let_in = sum(not call["refused"] for call in calls)
    return way, {
        "on_time": sum(wait <= ON_TIME for wait in waits) / len(waits),
        "median": statistics.median(waits),
        "batch": done,
        "refused": len(calls) - let_in,
        "used": let_in / (WINDOW["requests"] * SECONDS / WINDOW["seconds"]),  # type: ignore[operator]
    }


def main() -> None:
    database, redis = sys.argv[1:3]
    tasks = [(way, seed, database, redis) for seed in range(4) for way in WAYS]
    found: defaultdict[str, list[dict[str, float]]] = defaultdict(list)
    with ProcessPoolExecutor(len(tasks)) as pool:
        for way, numbers in pool.map(one, tasks):
            found[way].append(numbers)
    print("| | Urgent on time (each run) | Typical answer after | Batch done | 429s | Quota used |")
    print("|---|---|---|---|---|---|")
    for way, rows in found.items():
        mean = {key: statistics.mean(row[key] for row in rows) for key in rows[0]}
        each = ", ".join(f"{row['on_time']:.0%}" for row in rows)
        middle = statistics.median(row["median"] for row in rows)
        print(
            f"| {way} | {mean['on_time']:.0%} ({each}) "
            f"| {f'{middle:.1f} s' if middle <= ON_TIME else 'too late'} "
            f"| {mean['batch']:.0f} | {mean['refused']:,.0f} | {mean['used']:.0%} |"
        )


if __name__ == "__main__":
    main()
