"""Compares ways to share a quota, on the busiest hours of a real trace.

uv run python -m bench.compare
"""

from __future__ import annotations

import argparse
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from sluice.policy import Lane, Limit, Rules

from . import trace
from .simulate import (
    Result,
    SimJob,
    simulate_fifo,
    simulate_retries,
    simulate_sluice,
    simulate_split,
)

UNTIL = 3_600.0
SHARES: dict[Lane, float] = {"urgent": 0.2, "batch": 0.1}
SCENARIOS = {
    "normal": "The trace as it is",
    "batch flood": "One more tenant submits 1,500 batch jobs at once after 10 minutes",
    "urgent flood": "One more tenant sends 1,500 jobs in half an hour, all marked urgent",
}

Way = Callable[[Sequence[SimJob], Sequence[Limit]], Result]
WAYS: dict[str, Way] = {
    "retries": lambda jobs, limits: simulate_retries(jobs, limits, UNTIL),
    "one line": lambda jobs, limits: simulate_fifo(jobs, limits, UNTIL),
    "split 30/70": lambda jobs, limits: simulate_split(jobs, limits, 0.3, UNTIL),
    "split 50/50": lambda jobs, limits: simulate_split(jobs, limits, 0.5, UNTIL),
    "split 70/30": lambda jobs, limits: simulate_split(jobs, limits, 0.7, UNTIL),
    "priority only": lambda jobs, limits: simulate_sluice(
        [_same_tenant(job) for job in jobs], Rules(limits), until=UNTIL
    ),
    "sluice": lambda jobs, limits: simulate_sluice(
        jobs, Rules(limits, SHARES), until=UNTIL
    ),
    "sluice, no shares": lambda jobs, limits: simulate_sluice(jobs, Rules(limits), until=UNTIL),
    "sluice, max_tokens": lambda jobs, limits: simulate_sluice(
        jobs, Rules(limits, SHARES), reserve="max_tokens", until=UNTIL
    ),
}  # fmt: skip


SWEEP = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def _with_share(share: float) -> Way:
    rules: dict[Lane, float] = {"urgent": share, "batch": 0.1}
    return lambda jobs, limits: simulate_sluice(jobs, Rules(limits, rules), until=UNTIL)


def _same_tenant(job: SimJob) -> SimJob:
    return replace(job, tenant="all")


def measure(jobs: Sequence[SimJob], limits: Sequence[Limit], result: Result) -> dict[str, float]:
    """How it went for everyone but the flood. "On time" is a start within 30 seconds."""
    waits: defaultdict[str, list[float]] = defaultdict(list)
    batch = [job for job in jobs if job.lane == "batch"]
    for job in jobs:
        if job.lane == "urgent" and job.tenant != "flood" and job.at < UNTIL - job.wait_at_most:
            waits[job.tenant].append(result.started.get(job.id, float("inf")) - job.at)
    everyone = sorted(wait for each in waits.values() for wait in each)
    done = [job for job in jobs if job.id in result.ended]
    minutes = UNTIL / 60
    others = [job for job in batch if job.tenant != "flood"]
    return {
        "on_time": _share(everyone),
        "worst_tenant": min(_share(each) for each in waits.values()),
        "median_wait": statistics.median(everyone),
        "batch_done": sum(job.id in result.ended for job in others) / len(others),
        # Of whichever limit is the scarcer one here.
        "quota_used": max(
            len(done) / (limits[0].requests or 0) / minutes,
            sum(job.tokens_in + job.tokens_out for job in done) / (limits[0].tokens or 0) / minutes,
        ),
        "refused": float(result.refused),
    }


def _seconds(value: float) -> str:
    return f"{value:.1f} s" if value < 1e9 else "never"


def _share(waits: Sequence[float]) -> float:
    return sum(wait <= trace.URGENT_WAIT for wait in waits) / len(waits)


def one_hour(
    task: tuple[int, list[SimJob], float, bool],
) -> list[tuple[str, str, dict[str, float]]]:
    hour, normal, headroom, sweep = task
    ways = {f"{share:.0%} for urgent": _with_share(share) for share in SWEEP} if sweep else WAYS
    limits = trace.quota_for(normal, headroom)
    rows = []
    for scenario in SCENARIOS:
        jobs = list(normal)
        if scenario != "normal":
            jobs += trace.flood("urgent" if scenario == "urgent flood" else "batch", seed=hour)
        for name, way in ways.items():
            rows.append((scenario, name, measure(jobs, limits, way(jobs, limits))))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, default=24)
    parser.add_argument("--headroom", type=float, default=1.3)
    parser.add_argument("--sweep", action="store_true", help="try other shares for urgent work")
    args = parser.parse_args()
    hours = trace.load()
    tasks = [
        (hour, hours[hour], args.headroom, args.sweep)
        for hour in trace.busy_hours(hours, args.hours)
    ]
    del hours
    found: defaultdict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    with ProcessPoolExecutor(8) as pool:
        for rows in pool.map(one_hour, tasks):
            for scenario, name, numbers in rows:
                found[scenario, name].append(numbers)
    for scenario, about in SCENARIOS.items():
        print(f"\n{about}. Mean of {args.hours} hours (worst hour).\n")
        print("| | Urgent on time | Worst tenant | Median wait | Batch done | Quota used | 429s |")
        print("|---|---|---|---|---|---|---|")
        for name in dict.fromkeys(name for _, name in found):
            rows_ = found[scenario, name]
            mean = {key: statistics.mean(row[key] for row in rows_) for key in rows_[0]}
            worst = min(row["on_time"] for row in rows_)
            print(
                f"| {name} | {mean['on_time']:.1%} ({worst:.0%}) | {mean['worst_tenant']:.1%} "
                f"| {_seconds(mean['median_wait'])} | {mean['batch_done']:.1%} "
                f"| {mean['quota_used']:.0%} | {mean['refused']:,.0f} |"
            )


if __name__ == "__main__":
    main()
