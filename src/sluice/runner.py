"""Runs jobs: admits them, calls the provider, and shows the other servers that it's alive."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import socket
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import psycopg

from .config import Config, ModelConfig
from .provider import call
from .store import Job, Outcome, Store

log = logging.getLogger("sluice")

# Notifications wake the loops at once. This is for those that get lost, and for retries.
POLL_SECONDS = 1.0
FORGET_SECONDS = 600.0


class Runner:
    def __init__(self, store: Store, config: Config, url: str, client: httpx.AsyncClient) -> None:
        self._store = store
        self._config = config
        self._url = url
        self._client = client
        self.name = f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self._stopping = asyncio.Event()
        self._work = {model.name: asyncio.Event() for model in config.models}
        self._done: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self._running: set[asyncio.Task[None]] = set()
        self._jobs: dict[str, set[str]] = {model.name: set() for model in config.models}

    async def run(self) -> None:
        """Work until `stop` is called, then let the running jobs finish."""
        async with asyncio.TaskGroup() as helpers:
            others = [
                helpers.create_task(self._listen()),
                helpers.create_task(self._every(FORGET_SECONDS, self._store.forget_old)),
            ]
            for model in self._config.models:
                others += [
                    helpers.create_task(self._every(POLL_SECONDS, self._sweep(model.name))),
                    helpers.create_task(
                        self._every(self._config.lease_seconds / 3, self._renew(model.name))
                    ),
                ]
            async with asyncio.TaskGroup() as admitting:
                for model in self._config.models:
                    admitting.create_task(self._admit(model))
            # The leases are still renewed while these finish.
            if self._running:
                await asyncio.wait(self._running)
            for task in others:
                task.cancel()

    def stop(self) -> None:
        self._stopping.set()
        for event in self._work.values():
            event.set()

    async def wait_for(self, job: str, tenant: str, seconds: float) -> dict[str, Any] | None:
        """The job once it has ended, or None if it takes longer than `seconds`."""
        event = self._done[job]
        try:
            row = await self._store.get(job, tenant)
            if row and row["finished_at"] is None:
                try:
                    await asyncio.wait_for(event.wait(), seconds)
                except TimeoutError:
                    return None
                row = await self._store.get(job, tenant)
            return row if row and row["finished_at"] is not None else None
        finally:
            self._done.pop(job, None)

    async def _admit(self, model: ModelConfig) -> None:
        wake = self._work[model.name]
        slots = asyncio.Semaphore(model.max_running)
        while not self._stopping.is_set():
            await slots.acquire()
            if self._stopping.is_set():
                return
            wake.clear()  # Before asking, so that news that comes meanwhile isn't missed.
            try:
                result = await self._store.admit(model.name, self.name)
            except psycopg.Error as error:
                log.warning("can't admit jobs for %s: %s", model.name, error)
                result = POLL_SECONDS
            if isinstance(result, Job):
                task = asyncio.create_task(self._run(model, result, slots))
                self._running.add(task)
                task.add_done_callback(self._running.discard)
                continue
            slots.release()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(wake.wait(), min(result, POLL_SECONDS))

    async def _run(self, model: ModelConfig, job: Job, slots: asyncio.Semaphore) -> None:
        self._jobs[model.name].add(job.id)
        try:
            outcome = await call(self._client, model, job)
            await self._save(job, outcome)
        except Exception:
            # It isn't renewed any more, so its lease lapses and the job gets another try.
            log.exception("job %s stopped", job.id)
        finally:
            self._jobs[model.name].discard(job.id)
            slots.release()
            self._work[model.name].set()

    async def _save(self, job: Job, outcome: Outcome) -> None:
        """An answer costs quota, so a short database outage shouldn't lose it."""
        for wait in (0.1, 0.5, 2, 5, None):
            try:
                if not await self._store.finish(job, outcome):
                    log.warning("job %s was given to another try meanwhile", job.id)
                return
            except psycopg.OperationalError:
                if wait is None:
                    raise
                await asyncio.sleep(wait)

    def _sweep(self, model: str) -> Callable[[], Awaitable[None]]:
        return lambda: self._store.sweep(model)

    def _renew(self, model: str) -> Callable[[], Awaitable[None]]:
        return lambda: self._store.renew(model, self.name, self._jobs[model])

    async def _every(self, seconds: float, action: Callable[[], Awaitable[None]]) -> None:
        while True:
            try:
                await action()
            except psycopg.Error as error:
                log.warning("the database didn't answer: %s", error)
            await asyncio.sleep(seconds)

    async def _listen(self) -> None:
        while True:
            try:
                async with await psycopg.AsyncConnection.connect(self._url, autocommit=True) as db:
                    await db.execute("listen sluice_work")
                    await db.execute("listen sluice_done")
                    async for notice in db.notifies():
                        if notice.channel == "sluice_work" and notice.payload in self._work:
                            self._work[notice.payload].set()
                        elif notice.payload in self._done:
                            self._done[notice.payload].set()
            except psycopg.Error as error:
                log.warning("not listening to the database: %s", error)
            await asyncio.sleep(POLL_SECONDS)
