"""Calls the provider and works out what its answer means for the quota."""

from __future__ import annotations

import math
import os
import time
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from .config import ModelConfig
from .store import Broke, Done, Job, Outcome, Refused, Rejected, error_body


async def call(client: httpx.AsyncClient, model: ModelConfig, job: Job) -> Outcome:
    key = os.environ.get(model.api_key_env) if model.api_key_env else None
    try:
        reply = await client.post(
            model.base_url.rstrip("/") + "/chat/completions",
            json={**job.body, "model": model.name},
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=model.timeout_seconds,
        )
        body = reply.json() if reply.content else {}
    except httpx.HTTPError as error:
        return Broke(f"no answer from the provider: {type(error).__name__}")
    except ValueError:
        return Broke(f"the provider's answer isn't JSON (status {reply.status_code})")
    if not isinstance(body, dict):
        return Broke("the provider's answer isn't a JSON object")
    return read_reply(reply.status_code, reply.headers, body, model, job)


def read_reply(
    status: int, headers: httpx.Headers, body: dict[str, Any], model: ModelConfig, job: Job
) -> Outcome:
    if status == 200:
        usage = body.get("usage") or {}
        used_in, used_out = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if not isinstance(used_in, int) or not isinstance(used_out, int):
            # It doesn't say, so what was set aside is the best guess.
            used_in, used_out = job.reserved.tokens, 0
        return Done(body, used_in, used_out, _remaining(headers, model))
    if status == 429:
        return Refused(retry_after(headers))
    if status >= 500 or status in (408, 409, 425):
        return Broke(f"the provider answered with status {status}")
    if status in (401, 403):
        # The caller's own key was fine, so passing this on as it is would mislead.
        return Rejected(502, error_body("the provider refused this server's key", "provider_key"))
    return Rejected(status, body)


def retry_after(headers: httpx.Headers) -> float | None:
    """Seconds to wait, from either header and in either format."""
    for name, unit in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            seconds = float(value) * unit
        except ValueError:
            try:
                seconds = parsedate_to_datetime(value).timestamp() - time.time()
            except ValueError:
                continue
        if math.isfinite(seconds):
            return max(0.0, seconds)
    return None


def _remaining(headers: httpx.Headers, model: ModelConfig) -> list[tuple[str, str, int]]:
    found = []
    for unit, limit in (("requests", model.headers.requests), ("tokens", model.headers.tokens)):
        value = headers.get(f"x-ratelimit-remaining-{unit}", "")
        if limit and value.isdigit():
            found.append((limit, unit, int(value)))
    return found


def input_tokens(body: dict[str, Any]) -> int:
    """A guess, on the high side for English: three bytes for each token."""
    counted = {key: body[key] for key in ("messages", "tools", "response_format") if key in body}
    return len(httpx.Request("POST", "http://x", json=counted).content) // 3
