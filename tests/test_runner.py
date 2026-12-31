import asyncio
from typing import Any

import httpx
import pytest

from sluice import runner as runner_module
from sluice.config import Config, ModelConfig
from sluice.provider import read_reply, retry_after
from sluice.runner import Runner
from sluice.store import Broke, Cost, Done, Job, Outcome, Refused, Rejected, Store

CONFIG = Config.model_validate(
    {
        "tenants": [{"name": "a", "key_env": "a"}],
        "models": [
            {
                "name": "m",
                "base_url": "http://x",
                "limits": [{"name": "day", "seconds": 86_400, "requests": 100}],
                "headers": {"requests": "day"},
            }
        ],
        "lease_seconds": 1,
    }
)
MODEL = CONFIG.models[0]
JOB = Job("1", 1, "a", "urgent", "m", {}, 1, Cost(1, 500))


def reply(status: int, body: dict[str, Any] | None = None, **headers: str) -> Outcome:
    names = {name.replace("_", "-"): value for name, value in headers.items()}
    return read_reply(status, httpx.Headers(names), body or {}, MODEL, JOB)


def test_reads_what_an_answer_cost() -> None:
    body = {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    assert reply(200, body, x_ratelimit_remaining_requests="42") == Done(
        body, 7, 3, [("day", "requests", 42)]
    )
    assert reply(200) == Done({}, 500, 0, [])


def test_knows_which_errors_are_worth_another_try() -> None:
    assert reply(429, retry_after="3") == Refused(3)
    assert isinstance(reply(503), Broke)
    assert reply(400, {"error": "x"}) == Rejected(400, {"error": "x"})
    refused_key = reply(401)
    assert isinstance(refused_key, Rejected) and refused_key.status == 502


@pytest.mark.parametrize(
    ("headers", "seconds"),
    [
        ({"retry-after": "7"}, 7),
        ({"retry-after-ms": "250", "retry-after": "1"}, 0.25),
        ({"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"}, 0),
        ({"retry-after": "soon"}, None),
        ({}, None),
    ],
)
def test_reads_every_form_of_retry_after(headers: dict[str, str], seconds: float | None) -> None:
    assert retry_after(httpx.Headers(headers)) == seconds


def test_a_job_that_this_server_trips_over_gets_another_try(
    url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    tries = 0

    async def call(client: httpx.AsyncClient, model: ModelConfig, job: Job) -> Outcome:
        nonlocal tries
        tries += 1
        if tries == 1:
            raise RuntimeError("a bug")
        return Done({"try": tries}, 1, 1)

    monkeypatch.setattr(runner_module, "call", call)

    async def test() -> None:
        async with Store.open(url, CONFIG) as store, httpx.AsyncClient() as client:
            runner = Runner(store, CONFIG, url, client)
            task = asyncio.create_task(runner.run())
            job = await store.submit(
                tenant="a", lane="urgent", model="m", body={}, input_tokens=1, max_output=1,
                deadline_seconds=60,
            )  # fmt: skip
            row = await runner.wait_for(job, "a", 10)
            runner.stop()
            await task
            assert row is not None and row["response"] == {"try": 2}

    asyncio.run(test())
