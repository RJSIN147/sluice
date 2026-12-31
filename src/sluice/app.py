"""The HTTP API. Clients of OpenAI's API can use it by changing their base URL."""

from __future__ import annotations

import asyncio
import hmac
import logging
import math
import signal
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

import httpx
import psycopg
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from .config import Config, secret
from .policy import LANES, Lane, largest_possible
from .provider import input_tokens
from .runner import Runner
from .store import Store, error_body

log = logging.getLogger("sluice")

# How often to look whether a waiting client is still there.
CHECK_SECONDS = 2.0


class Problem(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.status = status
        self.kind = kind


@dataclass(frozen=True)
class Ask:
    """A request that has been checked."""

    lane: Lane
    model: str
    body: dict[str, Any]
    input_tokens: int
    max_output: int
    deadline_seconds: float
    idempotency_key: str | None


def _tenant(request: Request) -> str:
    """Who is asking, from the key they sent."""
    given = request.headers.get("authorization", "").removeprefix("Bearer ").encode()
    for key, tenant in request.app.state.keys.items():
        if hmac.compare_digest(given, key.encode()):
            return str(tenant)
    raise Problem(401, "unknown key", "authentication_error")


Tenant = Annotated[str, Depends(_tenant)]


def create_app(config: Config) -> FastAPI:
    keys = {secret(tenant.key_env): tenant.name for tenant in config.tenants}
    if len(keys) != len(config.tenants):
        raise ValueError("two tenants have the same key")
    models = {model.name: model for model in config.models}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        url = secret(config.database_env)
        async with Store.open(url, config) as store, httpx.AsyncClient() as client:
            runner = Runner(store, config, url, client)
            app.state.store, app.state.runner = store, runner
            task = asyncio.create_task(runner.run())
            task.add_done_callback(_stop_if_broken)
            yield
            runner.stop()
            await task

    app = FastAPI(title="Sluice", lifespan=lifespan)
    app.state.keys = keys

    @app.exception_handler(psycopg.OperationalError)
    async def no_database(request: Request, error: psycopg.OperationalError) -> JSONResponse:
        log.warning("the database didn't answer: %s", error)
        return JSONResponse(error_body("the database didn't answer", "unavailable"), 503)

    @app.exception_handler(Problem)
    async def show(request: Request, problem: Problem) -> JSONResponse:
        return JSONResponse(error_body(str(problem), problem.kind), problem.status)

    async def read(request: Request, default_lane: Lane) -> Ask:
        try:
            body = await request.json()
        except ValueError:
            raise Problem(400, "the body isn't JSON") from None
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
            raise Problem(400, "the body needs `messages`")
        if body.get("stream"):
            raise Problem(400, "streaming isn't supported")
        if body.get("n", 1) != 1:
            raise Problem(400, "`n` has to be 1")
        model = models.get(body.get("model", ""))
        if model is None:
            raise Problem(404, f"unknown model; there is {', '.join(models)}")
        lane = request.headers.get("x-sluice-lane", default_lane)
        if lane not in LANES:
            raise Problem(400, f"X-Sluice-Lane has to be one of {', '.join(LANES)}")
        if "max_completion_tokens" not in body and "max_tokens" not in body:
            # Without a limit of its own, an answer could use far more than was set aside.
            body["max_completion_tokens"] = model.default_max_tokens
        longest = body.get("max_completion_tokens", body.get("max_tokens"))
        if type(longest) is not int or longest < 1:
            raise Problem(400, "the longest answer has to be a whole number of tokens")
        needed, most = input_tokens(body), largest_possible(lane, config.rules(model))
        if needed > most:
            raise Problem(
                413, f"this needs about {needed} tokens, and a job here can get {int(most)}"
            )
        return Ask(
            lane, model.name, body, needed, longest,
            _deadline(request) or config.deadline_seconds[lane],
            request.headers.get("idempotency-key"),
        )  # fmt: skip

    async def submit(ask: Ask, tenant: str) -> str:
        return await _store(app).submit(
            tenant=tenant, lane=ask.lane, model=ask.model, body=ask.body,
            input_tokens=ask.input_tokens, max_output=ask.max_output,
            deadline_seconds=ask.deadline_seconds, idempotency_key=ask.idempotency_key,
        )  # fmt: skip

    @app.post("/v1/chat/completions")
    async def chat(request: Request, tenant: Tenant) -> JSONResponse:
        """Wait for the turn and the answer, like a slow provider."""
        ask = await read(request, "urgent")
        job = await submit(ask, tenant)
        runner: Runner = app.state.runner
        while (row := await runner.wait_for(job, tenant, CHECK_SECONDS)) is None:
            # Someone who sent a key of their own may come back for the answer.
            gone = await request.is_disconnected()
            if gone and not ask.idempotency_key and await _store(app).cancel(job, ask.model):
                break
        if row is None:
            return JSONResponse(error_body("the client left", "cancelled"), 499)
        started = row["started_at"] or row["finished_at"]
        headers = {"x-sluice-job": job, "x-sluice-waited": f"{started - row['queued_at']:.3f}"}
        if row["status"] != 200:
            # The tries are over. OpenAI's clients would otherwise send it again by themselves.
            headers["x-should-retry"] = "false"
        return JSONResponse(row["response"], row["status"], headers)

    @app.post("/v1/jobs")
    async def create_job(request: Request, tenant: Tenant) -> JSONResponse:
        """Queue it and come back for the answer later."""
        job = await submit(await read(request, "batch"), tenant)
        return JSONResponse({"id": job}, 202)

    @app.get("/v1/jobs/{job}")
    async def get_job(job: uuid.UUID, tenant: Tenant) -> dict[str, Any]:
        row = await _store(app).get(str(job), tenant)
        if row is None:
            raise Problem(404, "no such job")
        return {
            "id": str(row["id"]),
            "state": row["state"],
            "lane": row["lane"],
            "attempts": row["attempt"],
            "status": row["status"],
            "response": row["response"],
        }

    @app.get("/v1/usage")
    async def usage(tenant: Tenant) -> dict[str, Any]:
        return {name: await _store(app).usage(name, tenant) for name in models}

    return app


def _stop_if_broken(runner: asyncio.Task[None]) -> None:
    """A server that takes requests but runs no jobs is worse than none. So end the process."""
    if not runner.cancelled() and runner.exception():
        log.critical("the runner stopped", exc_info=runner.exception())
        signal.raise_signal(signal.SIGTERM)


def _store(app: FastAPI) -> Store:
    store: Store = app.state.store
    return store


def _deadline(request: Request) -> float | None:
    value = request.headers.get("x-sluice-deadline")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        seconds = math.nan
    if not (math.isfinite(seconds) and seconds > 0):
        raise Problem(400, "X-Sluice-Deadline has to be a number of seconds")
    return seconds
