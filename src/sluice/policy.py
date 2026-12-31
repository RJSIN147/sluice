"""Decides which job goes next, and whether there is quota for it now.

Everything here is a pure function of its arguments: no clock, no database, no network. The
server calls `choose` inside a transaction. The simulator in `bench/` calls the same function
with a pretend clock, so what is measured there is the code that runs in production.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

Lane = Literal["urgent", "batch"]
LANES: tuple[Lane, Lane] = ("urgent", "batch")


@dataclass(frozen=True)
class Limit:
    """What a provider allows in any stretch of `seconds`."""

    name: str
    seconds: float
    requests: int | None = None
    tokens: int | None = None


@dataclass(frozen=True)
class Cost:
    requests: int
    tokens: int


@dataclass(frozen=True)
class Charge:
    """Quota that is used up, or set aside for a job that is still running.

    `lane` is None for use that didn't come through here, such as a script with the same key.
    """

    at: float
    lane: Lane | None
    requests: int
    tokens: int


@dataclass(frozen=True)
class Head:
    """The first job in line for one tenant in one lane."""

    job: str
    lane: Lane
    tenant: str
    cost: Cost
    queued_at: float


@dataclass(frozen=True)
class Turns:
    """Who has had how much. See `next_in_lane`."""

    clock: Mapping[Lane, float] = field(default_factory=dict)
    finish: Mapping[tuple[Lane, str], float] = field(default_factory=dict)


@dataclass(frozen=True)
class Rules:
    limits: Sequence[Limit]
    # The share of every limit that the other lane can't take away.
    guaranteed: Mapping[Lane, float] = field(default_factory=dict)
    weights: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Admit:
    head: Head
    clock: float  # the lane's new clock
    finish: float  # the tenant's new finish time


@dataclass(frozen=True)
class Wait:
    """Nothing can start now. `until` is when to look again, or None if nothing is queued."""

    until: float | None


def choose(
    heads: Sequence[Head], charges: Sequence[Charge], turns: Turns, rules: Rules, now: float
) -> Admit | Wait:
    """Pick the next job, or say how long to wait.

    Urgent work goes first. Batch work goes when nothing urgent waits, or when it stays within the
    share that is guaranteed to it.

    Within a lane, nothing smaller may overtake a job that doesn't fit yet. That leaves some quota
    unused for a moment, but otherwise a stream of small jobs could hold up a large one forever.
    """
    waiting = {head.lane for head in heads}
    wakes = []
    for lane in LANES:
        if lane not in waiting:
            continue
        head = next_in_lane(lane, heads, turns)
        cost = _at_most_a_full_window(head.cost, lane, rules)
        ready = _ready_at(cost, lane, charges, rules.limits, now, _kept(lane, waiting, rules))
        if lane == "batch" and "urgent" in waiting:
            ready = max(ready, _within_share_at(cost, lane, charges, rules, now))
        if ready <= now:
            clock, finish = _take_turn(head, turns, rules)
            return Admit(head, clock, finish)
        wakes.append(ready)
    return Wait(min(wakes, default=None))


# Whose turn it is


def next_in_lane(lane: Lane, heads: Iterable[Head], turns: Turns) -> Head:
    """Start-time fair queueing: the tenant that is furthest behind goes next.

    Every job moves its tenant's finish time forward by what the job costs, divided by the
    tenant's weight. A tenant with many jobs doesn't get ahead: each one pushes it back.

    The lane's clock is the start time of the last job admitted. Nobody starts before it, so a
    tenant that was idle for a day can't save up a day of turns and then block everyone else.
    """
    return min(
        (head for head in heads if head.lane == lane),
        key=lambda head: (_start(head, turns), head.queued_at),
    )


def _start(head: Head, turns: Turns) -> float:
    return max(turns.clock.get(head.lane, 0.0), turns.finish.get((head.lane, head.tenant), 0.0))


def _take_turn(head: Head, turns: Turns, rules: Rules) -> tuple[float, float]:
    start = _start(head, turns)
    return start, start + turn_length(head.cost, head.tenant, rules)


def turn_length(cost: Cost, tenant: str, rules: Rules) -> float:
    return seconds_of_quota(cost, rules.limits) / rules.weights.get(tenant, 1.0)


def seconds_of_quota(cost: Cost, limits: Iterable[Limit]) -> float:
    """How long the provider takes to give back what this costs, for its scarcest limit.

    Requests and tokens can't be added up. But "10 requests a minute" means that a request costs
    6 seconds, and "8,000 tokens a minute" means that 2,000 tokens cost 15. The larger one is
    what the job really takes from the others. This is dominant resource fairness.
    """
    return max(
        (
            amount * limit.seconds / allowed
            for limit in limits
            for amount, allowed in ((cost.requests, limit.requests), (cost.tokens, limit.tokens))
            if allowed
        ),
        default=0.0,
    )


# Whether there is room


def largest_possible(lane: Lane, rules: Rules) -> float:
    """The most tokens a single job in this lane can ever get."""
    share = 1 - rules.guaranteed.get(_other(lane), 0.0)
    return min((limit.tokens * share for limit in rules.limits if limit.tokens), default=math.inf)


def _at_most_a_full_window(cost: Cost, lane: Lane, rules: Rules) -> Cost:
    """A cost is a guess. If the guess is more than a job can ever get, let it have all of that."""
    return Cost(cost.requests, int(min(cost.tokens, largest_possible(lane, rules))))


def _kept(lane: Lane, waiting: set[Lane], rules: Rules) -> float:
    """The share of each limit that this lane has to leave for the other one.

    Urgent work can come at any moment, and running jobs can't be stopped to make room. So its
    share is kept free even when none is waiting. Batch work can wait, so its share is kept only
    while some is in the queue.
    """
    other = _other(lane)
    if other == "batch" and other not in waiting:
        return 0.0
    return rules.guaranteed.get(other, 0.0)


def _within_share_at(
    cost: Cost, lane: Lane, charges: Sequence[Charge], rules: Rules, now: float
) -> float:
    """When this lane's own use would fit in its guaranteed share."""
    share = rules.guaranteed.get(lane, 0.0)
    own = [charge for charge in charges if charge.lane == lane]
    return _ready_at(cost, lane, own, rules.limits, now, kept_share=1 - share)


def _ready_at(
    cost: Cost,
    lane: Lane,
    charges: Sequence[Charge],
    limits: Iterable[Limit],
    now: float,
    kept_share: float,
) -> float:
    """When every limit has room, if nothing else starts before then."""
    ready = now
    for limit in limits:
        recent = [charge for charge in charges if charge.at > now - limit.seconds]
        for needed, allowed, amounts in (
            (cost.requests, limit.requests, [(c.at, c.lane, c.requests) for c in recent]),
            (cost.tokens, limit.tokens, [(c.at, c.lane, c.tokens) for c in recent]),
        ):
            if allowed is None:
                continue
            kept = kept_share * allowed
            free_at = _free_at(needed, allowed, kept, _other(lane), amounts, now, limit.seconds)
            ready = max(ready, free_at)
    return ready


def _free_at(
    needed: int,
    allowed: int,
    kept: float,
    other: Lane,
    amounts: Sequence[tuple[float, Lane | None, int]],
    now: float,
    seconds: float,
) -> float:
    """When enough old use has left the window.

    `kept` is the other lane's guaranteed amount. What that lane has used already counts towards
    it, so only the rest has to stay free.
    """
    used = sum(amount for _, _, amount in amounts)
    used_by_other = sum(amount for _, lane, amount in amounts if lane == other)

    def fits() -> bool:
        return used + needed + max(0.0, kept - used_by_other) <= allowed + 1e-9

    if fits():
        return now
    for at, lane, amount in sorted(amounts, key=lambda item: item[0]):
        used -= amount
        if lane == other:
            used_by_other -= amount
        if fits():
            return at + seconds
    return math.inf


def _other(lane: Lane) -> Lane:
    return "batch" if lane == "urgent" else "urgent"
