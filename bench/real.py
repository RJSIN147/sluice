"""A small run against a real provider: 15 batch jobs at once, and an urgent request now and then.

It uses 19 requests. Set DATABASE_URL, GROQ_API_KEY, SUPPORT_KEY and REPORTS_KEY, start
`sluice serve --config examples/groq.yaml`, and then:

uv run python -m bench.real openai/gpt-oss-20b
"""

from __future__ import annotations

import os
import sys
import time

import httpx
import psycopg

URL = "http://127.0.0.1:8080"
QUESTIONS = [
    "In two sentences, what is a rate limit?",
    "Name three uses of a queue in software.",
    "In one sentence, what does idempotent mean?",
]


def body(model: str, number: int) -> dict[str, object]:
    question = {"role": "user", "content": QUESTIONS[number % len(QUESTIONS)]}
    return {"model": model, "messages": [question], "max_completion_tokens": 600}


def main() -> None:
    model = sys.argv[1]
    began = time.time()
    support = {"authorization": f"Bearer {os.environ['SUPPORT_KEY']}"}
    reports = {"authorization": f"Bearer {os.environ['REPORTS_KEY']}"}
    with httpx.Client(base_url=URL, timeout=90) as client:
        jobs = [
            client.post("/v1/jobs", json=body(model, number), headers=reports)
            .raise_for_status()
            .json()["id"]
            for number in range(15)
        ]
        for number in range(4):
            time.sleep(5)
            start = time.monotonic()
            reply = client.post("/v1/chat/completions", json=body(model, number), headers=support)
            waited = reply.headers.get("x-sluice-waited", "?")
            print(
                f"urgent: status {reply.status_code}, waited {waited} s for its turn,"
                f" {time.monotonic() - start:.1f} s in all",
                flush=True,
            )
        while jobs and time.time() < began + 300:
            rows = {job: client.get(f"/v1/jobs/{job}", headers=reports).json() for job in jobs}
            jobs = [job for job, row in rows.items() if row["status"] is None]
            time.sleep(1)
    print(f"batch: {15 - len(jobs)} of 15 done after {time.time() - began:.0f} s")
    with psycopg.connect(os.environ["DATABASE_URL"]) as db:
        print("what the calls cost, by how they ended:")
        for row in db.execute(
            "select state, count(*), sum(requests), sum(tokens) from sluice_charges"
            " where model = %s and at >= %s group by state",
            [model, began],
        ):
            print("  {}: {} calls, {} requests, {} tokens".format(*row))


if __name__ == "__main__":
    main()
