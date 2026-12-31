import math

import pytest

from sluice.policy import (
    Admit,
    Charge,
    Cost,
    Head,
    Lane,
    Limit,
    Rules,
    Turns,
    Wait,
    choose,
    seconds_of_quota,
)

MINUTE = Limit("minute", 60, requests=10, tokens=8_000)
DAY = Limit("day", 86_400, requests=100, tokens=200_000)


def head(
    tenant: str = "a", lane: Lane = "urgent", tokens: int = 1_000, queued_at: float = 0
) -> Head:
    return Head(f"{tenant}-{lane}", lane, tenant, Cost(1, tokens), queued_at)


def rules(*limits: Limit, urgent: float = 0.0, batch: float = 0.0, **weights: float) -> Rules:
    return Rules(limits or (MINUTE,), {"urgent": urgent, "batch": batch}, weights)


def test_nothing_queued_means_nothing_to_wait_for() -> None:
    assert choose([], [], Turns(), rules(), now=0) == Wait(None)


def test_admits_when_there_is_room() -> None:
    result = choose([head()], [Charge(0, "batch", 1, 7_000)], Turns(), rules(), now=1)
    assert isinstance(result, Admit)


def test_waits_until_enough_old_use_has_left_the_window() -> None:
    charges = [Charge(10, "urgent", 1, 3_000), Charge(20, "urgent", 1, 4_500)]
    assert choose([head(tokens=3_000)], charges, Turns(), rules(), now=30) == Wait(70)
    assert choose([head(tokens=6_000)], charges, Turns(), rules(), now=30) == Wait(80)


def test_every_limit_counts() -> None:
    a_full_day = [Charge(i, "urgent", 1, 10) for i in range(100)]
    result = choose([head()], a_full_day, Turns(), rules(MINUTE, DAY), now=1_000)
    assert result == Wait(86_400)


def test_urgent_goes_before_batch() -> None:
    result = choose([head(lane="batch"), head(queued_at=9)], [], Turns(), rules(), now=10)
    assert isinstance(result, Admit) and result.head.lane == "urgent"


def test_batch_never_takes_the_urgent_share_even_when_nothing_urgent_waits() -> None:
    charges = [Charge(0, "batch", 1, 6_000)]
    batch = [head(lane="batch")]
    assert choose(batch, charges, Turns(), rules(urgent=0.2), now=1) == Wait(60)
    assert isinstance(choose([head()], charges, Turns(), rules(urgent=0.2), now=1), Admit)


def test_what_urgent_already_used_counts_towards_its_share() -> None:
    charges = [Charge(0, "batch", 1, 5_000), Charge(0, "urgent", 1, 1_600)]
    result = choose([head(lane="batch")], charges, Turns(), rules(urgent=0.2), now=1)
    assert isinstance(result, Admit)


def test_batch_gets_its_share_while_urgent_work_floods_in() -> None:
    charges = [Charge(0, "urgent", 1, 7_200)]
    both = [head(), head(lane="batch", tokens=800)]
    result = choose(both, charges, Turns(), rules(urgent=0.2, batch=0.1), now=1)
    assert isinstance(result, Admit) and result.head.lane == "batch"
    # Without batch work waiting, urgent work may use everything.
    result = choose([head(tokens=800)], charges, Turns(), rules(batch=0.1), now=1)
    assert isinstance(result, Admit)


def test_batch_may_not_go_past_its_share_while_urgent_work_waits() -> None:
    charges = [Charge(0, "urgent", 1, 6_000), Charge(5, "batch", 1, 700)]
    both = [head(tokens=3_000), head(lane="batch", tokens=200)]
    result = choose(both, charges, Turns(), rules(urgent=0.2, batch=0.1), now=10)
    assert result == Wait(60)


def test_a_small_job_does_not_overtake_a_large_one_that_has_to_wait() -> None:
    charges = [Charge(0, "urgent", 1, 6_000)]
    waiting = [head(tokens=5_000), head("b", "batch", tokens=10)]
    assert choose(waiting, charges, Turns(), rules(), now=1) == Wait(60)


def test_a_guess_above_the_whole_limit_can_still_run() -> None:
    big = [head(tokens=50_000)]
    assert isinstance(choose(big, [], Turns(), rules(batch=0.1), now=0), Admit)
    assert choose(big, [Charge(0, "urgent", 1, 1)], Turns(), rules(), now=1) == Wait(60)


def test_use_from_outside_counts_towards_no_lane() -> None:
    charges = [Charge(0, None, 1, 6_000)]
    assert choose([head(lane="batch")], charges, Turns(), rules(urgent=0.2), now=1) == Wait(60)


def serve(heads: list[Head], turns: Turns, rules: Rules, times: int) -> tuple[list[str], Turns]:
    """Admit again and again, as if every tenant always had another job."""
    served = []
    for _ in range(times):
        result = choose(heads, [], turns, rules, now=0)
        assert isinstance(result, Admit)
        lane, tenant = result.head.lane, result.head.tenant
        served.append(tenant)
        turns = Turns(
            {**turns.clock, lane: result.clock}, {**turns.finish, (lane, tenant): result.finish}
        )
    return served, turns


def test_tenants_take_turns() -> None:
    served, _ = serve([head("a"), head("b")], Turns(), rules(), 10)
    assert served.count("a") == served.count("b") == 5


def test_fairness_is_about_cost_not_about_jobs() -> None:
    served, _ = serve([head("a", tokens=4_000), head("b", tokens=1_000)], Turns(), rules(), 50)
    assert served.count("b") == pytest.approx(4 * served.count("a"), abs=4)


def test_a_weight_of_two_gets_twice_as_much() -> None:
    served, _ = serve([head("a"), head("b")], Turns(), rules(a=2), 30)
    assert served.count("a") == 20


def test_an_idle_tenant_cannot_save_up_turns() -> None:
    _, turns = serve([head("a")], Turns(), rules(), 1_000)
    served, _ = serve([head("a"), head("b")], turns, rules(), 10)
    assert 4 <= served.count("b") <= 6


def test_a_cost_is_measured_in_the_scarcest_limit() -> None:
    limits = [MINUTE, DAY]
    assert seconds_of_quota(Cost(1, 0), [MINUTE]) == 6
    assert seconds_of_quota(Cost(1, 2_000), [MINUTE]) == 15
    assert seconds_of_quota(Cost(1, 100), limits) == 864  # one of 100 requests a day
    assert seconds_of_quota(Cost(1, 4_000), limits) == pytest.approx(1_728)


def test_waits_forever_only_if_it_can_never_run() -> None:
    result = choose([head()], [], Turns(), rules(Limit("minute", 60, requests=0)), now=0)
    assert result == Wait(math.inf)
