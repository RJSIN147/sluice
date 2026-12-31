"""Starts a pretend provider and real Sluice servers, each in a process of its own."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import yaml

MODEL = "fake-model"


def free_port() -> int:
    with socket.socket() as found:
        found.bind(("127.0.0.1", 0))
        port: int = found.getsockname()[1]
        return port


class Servers:
    def __init__(self, folder: Path, env: dict[str, str], provider: str) -> None:
        self._folder = folder
        self._env = env
        self.provider = provider
        self.processes: list[subprocess.Popen[bytes]] = []
        self.urls: list[str] = []

    def start(self, command: str = "serve", port: int | None = None) -> int:
        """Start one more server and return its number."""
        port = port or free_port()
        self.processes.append(
            subprocess.Popen(
                [sys.executable, "-m", "sluice", command, "--port", str(port)],
                cwd=self._folder,
                env=self._env,
                stderr=(self._folder / "log").open("ab"),
            )
        )
        self.urls.append(f"http://127.0.0.1:{port}")
        return len(self.processes) - 1

    def wait_until_up(self) -> None:
        for url, process in zip(self.urls, self.processes, strict=True):
            for _ in range(200):
                if process.poll() is not None:
                    raise RuntimeError(self.log())
                try:
                    httpx.get(url + "/openapi.json", timeout=1)
                    break
                except httpx.TransportError:
                    time.sleep(0.05)
            else:
                raise RuntimeError(f"{url} doesn't answer\n{self.log()}")

    def kill(self, number: int) -> None:
        """As if the machine lost power: no chance to clean up."""
        self.processes[number].send_signal(signal.SIGKILL)
        self.processes[number].wait()

    def stop(self) -> None:
        for process in self.processes:
            process.terminate()
        for process in self.processes:
            try:
                process.wait(10)
            except subprocess.TimeoutExpired:
                process.kill()

    def log(self) -> str:
        return (self._folder / "log").read_text()

    def calls(self) -> list[dict[str, Any]]:
        """Every call that reached the provider."""
        calls: list[dict[str, Any]] = httpx.get(self.provider + "/calls").json()
        return calls


@contextmanager
def running(
    database_url: str,
    limits: list[dict[str, Any]],
    tenants: list[str],
    *,
    servers: int = 2,
    **settings: Any,
) -> Iterator[Servers]:
    """Tenant `x` has the key `key-x`."""
    port = free_port()
    model = {"name": MODEL, "base_url": f"http://127.0.0.1:{port}/v1", "limits": limits}
    model |= settings.pop("model", {})
    config = {
        "tenants": [{"name": name, "key_env": f"KEY_{i}"} for i, name in enumerate(tenants)],
        "models": [model],
        **settings,
    }
    env = {**os.environ, "DATABASE_URL": database_url}
    env |= {f"KEY_{i}": f"key-{name}" for i, name in enumerate(tenants)}
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "sluice.yaml").write_text(yaml.safe_dump(config))
        started = Servers(Path(folder), env, f"http://127.0.0.1:{port}")
        try:
            started.start("fake", port)
            for _ in range(servers):
                started.start()
            started.wait_until_up()
            yield started
        finally:
            started.stop()


def request(tokens_in: int, tokens_out: int, ref: str = "", longest: int = 1024) -> dict[str, Any]:
    return {
        "model": MODEL,
        # About as long as it says, because Sluice makes its own guess from the text.
        "messages": [{"role": "user", "content": "x" * max(0, 3 * tokens_in - 45)}],
        "max_completion_tokens": longest,
        "metadata": {
            "input_tokens": str(tokens_in), "output_tokens": str(tokens_out), "ref": ref,
        },
    }  # fmt: skip


def headers(tenant: str, **more: str) -> dict[str, str]:
    return {"authorization": f"Bearer key-{tenant}"} | {
        "x-sluice-" + name: value for name, value in more.items()
    }
