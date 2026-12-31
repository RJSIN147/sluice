"""Whole servers in processes of their own, talking to a pretend provider over HTTP."""

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx
import psycopg

from bench.servers import Servers, headers, request, running

LOOSE = [{"name": "minute", "seconds": 60, "requests": 1_000, "tokens": 1_000_000}]


def chat(url: str, tenant: str = "a", **more: Any) -> httpx.Response:
    body = more.pop("body", None) or request(50, 20)
    return httpx.post(
        url + "/v1/chat/completions", json=body, headers=headers(tenant, **more), timeout=30
    )


def finished(servers: Servers, jobs: list[str], seconds: float) -> dict[str, dict[str, Any]]:
    """Wait until every job has ended, asking the last server."""
    left, found = set(jobs), {}
    end = time.monotonic() + seconds
    while left and time.monotonic() < end:
        for job in list(left):
            row = httpx.get(f"{servers.urls[-1]}/v1/jobs/{job}", headers=headers("a")).json()
            if row["status"] is not None:
                found[job] = row
                left.remove(job)
        time.sleep(0.1)
    assert not left, f"{len(left)} jobs didn't end\n{servers.log()}"
    return found


def wait_until_calling(url: str, servers: Servers, number: int) -> None:
    """Wait until this server has just sent a job to the provider."""
    name = f"%-{servers.processes[number].pid}-%"
    with psycopg.connect(url, autocommit=True) as db:
        for _ in range(1_000):
            if db.execute(
                "select 1 from sluice_jobs where state = 'running' and worker like %s"
                " and started_at > extract(epoch from clock_timestamp()) - 0.3",
                [name],
            ).fetchone():
                return
            time.sleep(0.01)
    raise AssertionError("this server never ran a job")


def test_answers_like_the_provider(url: str) -> None:
    with running(url, LOOSE, ["a", "b"]) as servers:
        reply = chat(servers.urls[1])
        assert reply.status_code == 200, reply.text
        assert reply.json()["choices"][0]["message"]["content"]
        assert float(reply.headers["x-sluice-waited"]) < 0.5

        assert chat(servers.urls[1], "stranger").status_code == 401
        assert chat(servers.urls[1], lane="fast").status_code == 400
        assert chat(servers.urls[1], deadline="soon").status_code == 400
        assert chat(servers.urls[1], body={**request(1, 1), "stream": True}).status_code == 400
        assert chat(servers.urls[1], body={**request(1, 1), "model": "x"}).status_code == 404
        assert chat(servers.urls[1], body=request(990_000, 1)).status_code == 413

        job = httpx.post(
            servers.urls[1] + "/v1/jobs", json=request(50, 20), headers=headers("a")
        ).json()["id"]
        assert finished(servers, [job], 5)[job]["state"] == "done"
        other = httpx.get(f"{servers.urls[1]}/v1/jobs/{job}", headers=headers("b"))
        assert other.status_code == 404
        usage = httpx.get(servers.urls[1] + "/v1/usage", headers=headers("a")).json()
        assert usage["fake-model"]["limits"][0]["requests"] == {"used": 2, "of": 1_000}


def test_a_request_without_quota_ends_at_its_deadline(url: str) -> None:
    limits = [{"name": "minute", "seconds": 60, "requests": 1}]
    with running(url, limits, ["a"], servers=1, model={"guaranteed": {}}) as servers:
        assert chat(servers.urls[1]).status_code == 200
        reply = chat(servers.urls[1], deadline="1")
        assert reply.status_code == 504
        assert reply.headers["x-should-retry"] == "false"
        assert reply.json()["error"]["code"] == "deadline"


def test_two_servers_share_one_quota_and_urgent_work_goes_first(url: str) -> None:
    limits = [{"name": "window", "seconds": 4, "requests": 10}]
    with running(url, limits, ["a", "b"]) as servers, ThreadPoolExecutor(40) as pool:
        batch = [
            httpx.post(
                servers.urls[1 + i % 2] + "/v1/jobs", json=request(50, 20), headers=headers("a")
            ).json()["id"]
            for i in range(24)
        ]
        urgent = list(pool.map(lambda i: chat(servers.urls[1 + i % 2], "b"), range(2)))
        assert all(reply.status_code == 200 for reply in urgent)
        assert all(float(reply.headers["x-sluice-waited"]) < 1 for reply in urgent)
        finished(servers, batch, 30)
        assert not any(call["refused"] for call in servers.calls())


def test_no_job_is_lost_when_a_server_is_killed(url: str) -> None:
    limits = [{"name": "window", "seconds": 2, "requests": 20}]
    # Long answers, so that some are always being written.
    with running(url, limits, ["a"], lease_seconds=3) as servers:
        jobs = [
            httpx.post(
                servers.urls[2] + "/v1/jobs",
                json=request(50, 250, ref=str(number)),
                headers=headers("a"),
            ).json()["id"]
            for number in range(60)
        ]
        wait_until_calling(url, servers, 1)
        servers.kill(1)
        rows = finished(servers, jobs, 40)
        assert {row["state"] for row in rows.values()} == {"done"}
        calls = Counter(call["ref"] for call in servers.calls() if not call["refused"])
        tries = [row["attempts"] for row in rows.values()]
        assert len(calls) == 60
        assert max(tries) > 1
        assert sum(calls.values()) <= sum(tries)
