"""Makes workloads from BurstGPT, a log of real requests to GPT models.

The trace gives arrival times and token counts, and says whether a person was chatting or a
program was calling the API. It doesn't say who sent a request, how long an answer was allowed to
be, or when it was needed. Those are made up here:

- Chats are urgent and shared by two tenants. API calls are batch work, shared by two others.
- Every request allows 2,048 tokens.
- An urgent job is worth waiting 30 seconds for. A batch job can wait until the end.
"""

from __future__ import annotations

import csv
import random
import urllib.request
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from sluice.policy import Lane, Limit

from .simulate import SimJob

URL = "https://raw.githubusercontent.com/HPMLL/BurstGPT/main/data/BurstGPT_1.csv"
FILE = Path(__file__).parent / "data" / "BurstGPT_1.csv"
HOUR = 3_600
MAX_OUTPUT = 2_048
URGENT_WAIT = 30.0
FOREVER = 1e9


def load() -> dict[int, list[SimJob]]:
    """The jobs of every hour."""
    if not FILE.exists():
        FILE.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, FILE)
    rng = random.Random(0)
    hours: dict[int, list[SimJob]] = {}
    with FILE.open() as file:
        for number, row in enumerate(csv.DictReader(file)):
            tokens_in, tokens_out = int(row["Request tokens"]), int(row["Response tokens"])
            if tokens_out == 0:
                continue  # It failed.
            hour, second = divmod(float(row["Timestamp"]), HOUR)
            urgent = row["Log Type"] == "Conversation log"
            job = SimJob(
                id=number,
                at=second + rng.random(),  # The trace only has whole seconds.
                tenant=rng.choice(["chat-1", "chat-2"] if urgent else ["api-1", "api-2"]),
                lane="urgent" if urgent else "batch",
                tokens_in=tokens_in,
                tokens_out=min(tokens_out, MAX_OUTPUT),
                max_output=MAX_OUTPUT,
                wait_at_most=URGENT_WAIT if urgent else FOREVER,
            )
            hours.setdefault(int(hour), []).append(job)
    return hours


def busy_hours(hours: dict[int, list[SimJob]], number: int) -> list[int]:
    """Hours with plenty of both kinds of work, spread over the two months."""
    good = []
    for hour, jobs in sorted(hours.items()):
        lanes = Counter(job.lane for job in jobs)
        if lanes["urgent"] >= 120 and 300 <= lanes["batch"] <= 4_000:
            good.append(hour)
    return [good[i * len(good) // number] for i in range(number)]


def quota_for(jobs: Iterable[SimJob], headroom: float) -> list[Limit]:
    """A limit per minute that is `headroom` times what these jobs need on average."""
    jobs = list(jobs)
    tokens = sum(job.tokens_in + job.tokens_out for job in jobs)
    # The largest jobs have to fit in what one lane can get.
    largest = max(job.tokens_in + job.max_output for job in jobs)
    return [
        Limit(
            "minute",
            60,
            requests=max(10, round(headroom * len(jobs) / 60)),
            tokens=max(round(headroom * tokens / 60), 2 * largest),
        )
    ]


def flood(lane: Lane, seed: int) -> list[SimJob]:
    """One more tenant with 1,500 jobs: batch work all at once, urgent work over half an hour."""
    rng = random.Random(seed)
    return [
        SimJob(
            id=10_000_000 + i,
            at=600 + (rng.uniform(0, 1_800) if lane == "urgent" else i * 0.01),
            tenant="flood",
            lane=lane,
            tokens_in=rng.randint(200, 1_000),
            tokens_out=rng.randint(20, 400),
            max_output=MAX_OUTPUT,
            wait_at_most=URGENT_WAIT if lane == "urgent" else FOREVER,
        )
        for i in range(1_500)
    ]
