"""A pretend provider that enforces limits like a real one. For trying things out and measuring.

It counts requests and input when a request comes in, and output when the answer is written. That
is how Anthropic describes its limits. OpenAI warns that a high output limit can itself cause
refusals, so `counts="max_tokens"` counts the longest possible answer as soon as the request comes
in. Groq doesn't say which it does.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .policy import Limit
from .provider import input_tokens

Counts = Literal["output", "max_tokens"]


@dataclass
class _Window:
    limit: Limit
    uses: deque[tuple[float, int, int]] = field(default_factory=deque)
    requests: int = 0
    tokens: int = 0

    def add(self, now: float, requests: int, tokens: int) -> None:
        self.uses.append((now, requests, tokens))
        self.requests += requests
        self.tokens += tokens

    def forget(self, now: float) -> None:
        # A caller that comes back exactly when it was told to isn't early by a rounding error.
        while self.uses and self.uses[0][0] <= now - self.limit.seconds + 1e-6:
            _, requests, tokens = self.uses.popleft()
            self.requests -= requests
            self.tokens -= tokens

    def wait(self, now: float, tokens: int) -> float:
        """Seconds until one more request with this many tokens fits."""
        requests_left, tokens_left = self.requests, self.tokens
        most_requests = self.limit.requests or float("inf")
        most_tokens = self.limit.tokens or float("inf")
        if requests_left + 1 <= most_requests and tokens_left + tokens <= most_tokens:
            return 0.0
        for at, requests, used in self.uses:
            requests_left -= requests
            tokens_left -= used
            if requests_left + 1 <= most_requests and tokens_left + tokens <= most_tokens:
                return at + self.limit.seconds - now
        return self.limit.seconds


class FakeLimits:
    """Works with any clock, so the simulator can use it too."""

    def __init__(self, limits: Sequence[Limit], counts: Counts = "output") -> None:
        self._windows = [_Window(limit) for limit in limits]
        self._counts = counts
        self.refused = 0

    def arrive(self, now: float, tokens_in: int, max_output: int) -> float | None:
        """None if the request is let in, or else how many seconds to wait."""
        tokens = tokens_in + (max_output if self._counts == "max_tokens" else 0)
        for window in self._windows:
            window.forget(now)
        wait = max(window.wait(now, tokens) for window in self._windows)
        if wait > 0:
            self.refused += 1
            return wait
        for window in self._windows:
            window.add(now, 1, tokens)
        return None

    def answer(self, now: float, tokens_out: int) -> None:
        if self._counts == "output":
            for window in self._windows:
                window.add(now, 0, tokens_out)

    def headers(self, now: float) -> dict[str, str]:
        """Like Groq's: requests are about the longest limit, tokens about the shortest."""
        for window in self._windows:
            window.forget(now)
        headers = {}
        longest, shortest = self._windows[-1], self._windows[0]
        if longest.limit.requests:
            left = max(0, longest.limit.requests - longest.requests)
            headers["x-ratelimit-remaining-requests"] = str(left)
        if shortest.limit.tokens:
            left = max(0, shortest.limit.tokens - shortest.tokens)
            headers["x-ratelimit-remaining-tokens"] = str(left)
        return headers


def answer_seconds(tokens_out: int, tokens_per_second: float = 250) -> float:
    return 0.3 + tokens_out / tokens_per_second


def create_fake(
    limits: Sequence[Limit], counts: Counts = "output", tokens_per_second: float = 250
) -> FastAPI:
    app = FastAPI(title="Fake provider")
    fake = FakeLimits(limits, counts)
    calls: list[dict[str, Any]] = []

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> JSONResponse:
        """`metadata` in the request may say how long the input and the answer are."""
        body = await request.json()
        wanted = body.get("metadata") or {}
        tokens_in = int(wanted.get("input_tokens", input_tokens(body)))
        longest = int(body.get("max_completion_tokens") or body.get("max_tokens") or 1024)
        tokens_out = min(longest, int(wanted.get("output_tokens", 50)))
        wait = fake.arrive(time.monotonic(), tokens_in, longest)
        calls.append({"ref": wanted.get("ref"), "at": time.time(), "refused": wait is not None})
        if wait is not None:
            message = {"error": {"message": "Rate limit reached", "type": "rate_limit_exceeded"}}
            return JSONResponse(message, 429, {"retry-after": f"{wait:.3f}"})
        await asyncio.sleep(answer_seconds(tokens_out, tokens_per_second))
        now = time.monotonic()
        fake.answer(now, tokens_out)
        reply = {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "This is a pretend answer."},
                }
            ],
            "usage": {
                "prompt_tokens": tokens_in,
                "completion_tokens": tokens_out,
                "total_tokens": tokens_in + tokens_out,
            },
        }
        return JSONResponse(reply, headers=fake.headers(now))

    @app.get("/calls")
    async def list_calls() -> list[dict[str, Any]]:
        return calls

    return app
