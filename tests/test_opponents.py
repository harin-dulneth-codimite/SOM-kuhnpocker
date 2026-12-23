import itertools
import random

import pytest

from som_kuhn.kuhn import BET, CARDS, NONTERMINAL_HISTORIES, PASS
from som_kuhn.opponents import (
    AGGRESSIVE,
    ARCHETYPES,
    CONSERVATIVE,
    INTERMEDIATE,
    NashOpponent,
    ParametricOpponent,
    expected_payoff,
    get_opponent,
)

GAME_VALUE_P0 = -1.0 / 18.0


def mage_rule_based_action(policy, card, history):
    """Logic of MAGE KuhnPokerWorker._get_rule_based_action (reference)."""
    if policy == "conservative":
        if card == 2:
            return 1
        return 0
    if policy == "aggressive":
        if "b" in history:
            if card == 0:
                return 0
            return 1
        return 1
    if policy == "intermediate":
        if card == 2:
            return 1
        if card == 0:
            return 0
        if card == 1:
            return 0 if "b" in history else 1
    return 0


@pytest.mark.parametrize("name", ["conservative", "aggressive", "intermediate"])
def test_archetypes_reproduce_mage_rules_exactly(name):
    policy = get_opponent(name)
    rng = random.Random(0)
    for card in CARDS:
        for history in NONTERMINAL_HISTORIES:
            expected = mage_rule_based_action(name, card, history)
            assert policy.bet_probability(card, history) == float(expected)
            assert policy.act(card, history, rng) == expected


def test_parametric_opponent_samples_with_given_probability():
    policy = ParametricOpponent("half", (0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
    rng = random.Random(1)
    n = 20000
    bets = sum(policy.act(1, "", rng) == BET for _ in range(n))
    calls = sum(policy.act(1, "b", rng) == BET for _ in range(n))
    assert abs(bets / n - 0.5) < 0.02
    assert abs(calls / n - 0.25) < 0.02


def test_parametric_opponent_validation():
    with pytest.raises(ValueError):
        ParametricOpponent("bad", (0.0, 1.5, 0.0), (0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        ParametricOpponent("bad", (0.0, 1.0), (0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        CONSERVATIVE.bet_probability(2, "pp")
    with pytest.raises(ValueError):
        CONSERVATIVE.bet_probability(5, "")


def test_registry():
    assert set(ARCHETYPES) == {"conservative", "aggressive", "intermediate", "nash"}
    assert get_opponent("aggressive") is AGGRESSIVE
    with pytest.raises(ValueError):
        get_opponent("cfr")


@pytest.mark.parametrize("a0", [0.0, 1 / 6, 1 / 3])
@pytest.mark.parametrize("a1", [0.0, 1 / 6, 1 / 3])
def test_nash_vs_nash_has_game_value(a0, a1):
    assert expected_payoff(NashOpponent(a0), NashOpponent(a1)) == pytest.approx(GAME_VALUE_P0)


def _pure_strategies():
    """All 64 pure strategies of a seat (bet/call choice for each card)."""
    for bits in itertools.product((0.0, 1.0), repeat=6):
        yield ParametricOpponent("pure", tuple(bits[:3]), tuple(bits[3:]))


@pytest.mark.parametrize("alpha", [0.0, 1 / 6, 1 / 3])
def test_nash_cannot_be_exploited_by_any_pure_strategy(alpha):
    nash = NashOpponent(alpha)
    best_p0 = max(expected_payoff(pure, nash) for pure in _pure_strategies())
    worst_for_nash_p0 = min(expected_payoff(nash, pure) for pure in _pure_strategies())
    assert best_p0 == pytest.approx(GAME_VALUE_P0)
    assert worst_for_nash_p0 == pytest.approx(GAME_VALUE_P0)


def test_nash_alpha_validation():
    with pytest.raises(ValueError):
        NashOpponent(0.5)


def test_expected_payoff_hand_computed():
    # Player 0 always bets; player 1 calls with Q/K, folds J. Per deal (p0, p1):
    # (J,Q) -2, (J,K) -2, (Q,J) +1, (Q,K) -2, (K,J) +1, (K,Q) +2  ->  -2/6.
    calling_station = ParametricOpponent("station", (0.0, 0.0, 1.0), (0.0, 1.0, 1.0))
    always_bet = ParametricOpponent("always_bet", (1.0, 1.0, 1.0), (1.0, 1.0, 1.0))
    assert expected_payoff(always_bet, calling_station) == pytest.approx(-1.0 / 3.0)
    # Both always check: plain showdown for 1 chip, symmetric deals -> 0.
    always_check = ParametricOpponent("check", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    assert expected_payoff(always_check, always_check) == pytest.approx(0.0)
    assert expected_payoff(CONSERVATIVE, AGGRESSIVE) != expected_payoff(AGGRESSIVE, CONSERVATIVE)
    assert (PASS, BET) == (0, 1)
