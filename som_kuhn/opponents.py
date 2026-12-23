"""Opponent policies for Kuhn Poker.

MAGE's rule-based archetypes (``KuhnPokerWorker._get_rule_based_action``)
depend only on the opponent's card and on whether a bet is outstanding, so
each one is exactly a :class:`ParametricOpponent` with 0/1 probabilities:

==============  ==========================  ===========================
archetype       P(BET | not facing a bet)   P(call | facing a bet)
                (J, Q, K)                   (J, Q, K)
==============  ==========================  ===========================
conservative    (0, 0, 1)                   (0, 0, 1)
aggressive      (1, 1, 1)                   (0, 1, 1)
intermediate    (0, 1, 1)                   (0, 0, 1)
==============  ==========================  ===========================

The parametric form ("bet and call probabilities per card", as in the
proposal) also allows intermediate parameter values for drift schedules.

MAGE's fourth archetype, ``cfr``, takes the *argmax* of an OpenSpiel CFR
average policy, which makes it deterministic. Here :class:`NashOpponent`
implements the analytic Kuhn equilibrium family (Kuhn, 1950) instead, so no
solver or checkpoint is needed. See README for this deviation.
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Tuple

from .kuhn import (
    BET,
    CARDS,
    JACK,
    KING,
    PASS,
    QUEEN,
    all_deals,
    current_player,
    facing_bet,
    is_terminal,
    payoffs,
    validate_history,
)


class OpponentPolicy(ABC):
    """A (possibly stochastic) Kuhn Poker policy for either seat."""

    name: str

    @abstractmethod
    def bet_probability(self, card: int, history: str) -> float:
        """P(BET) for the player to act at ``history`` holding ``card``."""

    def act(self, card: int, history: str, rng: random.Random) -> int:
        p = self.bet_probability(card, history)
        if p >= 1.0:
            return BET
        if p <= 0.0:
            return PASS
        return BET if rng.random() < p else PASS


def _check_probs(name: str, probs: Tuple[float, ...]) -> None:
    if len(probs) != 3 or any(not 0.0 <= p <= 1.0 for p in probs):
        raise ValueError(f"{name} must be 3 probabilities in [0, 1], got {probs!r}")


@dataclass(frozen=True)
class ParametricOpponent(OpponentPolicy):
    """Position-independent policy parameterised per card.

    ``bet_prob[c]``: P(BET | card c, not facing a bet)
    ``call_prob[c]``: P(BET, i.e. call | card c, facing a bet)
    """

    name: str
    bet_prob: Tuple[float, float, float]
    call_prob: Tuple[float, float, float]

    def __post_init__(self) -> None:
        _check_probs("bet_prob", self.bet_prob)
        _check_probs("call_prob", self.call_prob)

    def bet_probability(self, card: int, history: str) -> float:
        if card not in CARDS:
            raise ValueError(f"Invalid card {card!r}")
        if is_terminal(history):
            raise ValueError(f"No decision at terminal history {history!r}")
        return self.call_prob[card] if facing_bet(history) else self.bet_prob[card]


@dataclass(frozen=True)
class NashOpponent(OpponentPolicy):
    """Analytic Kuhn Poker equilibrium, parameterised by ``alpha`` in [0, 1/3].

    Player 0: bets J with alpha, never opens Q, bets K with 3*alpha; facing a
    bet calls Q with alpha + 1/3, always calls K, never calls J.
    Player 1: after a check bets J with 1/3, never Q, always K; facing a bet
    calls Q with 1/3, always K, never J. Game value for player 0 is -1/18.
    """

    alpha: float = 1.0 / 6.0
    name: str = "nash"

    def __post_init__(self) -> None:
        if not 0.0 <= self.alpha <= 1.0 / 3.0 + 1e-12:
            raise ValueError(f"alpha must be in [0, 1/3], got {self.alpha}")

    def bet_probability(self, card: int, history: str) -> float:
        if card not in CARDS:
            raise ValueError(f"Invalid card {card!r}")
        validate_history(history)
        a = self.alpha
        table: Dict[str, Dict[int, float]] = {
            "": {JACK: a, QUEEN: 0.0, KING: 3 * a},  # player 0 opens
            "pb": {JACK: 0.0, QUEEN: a + 1.0 / 3.0, KING: 1.0},  # player 0 facing bet
            "p": {JACK: 1.0 / 3.0, QUEEN: 0.0, KING: 1.0},  # player 1 after check
            "b": {JACK: 0.0, QUEEN: 1.0 / 3.0, KING: 1.0},  # player 1 facing bet
        }
        if history not in table:
            raise ValueError(f"No decision at terminal history {history!r}")
        return table[history][card]


CONSERVATIVE = ParametricOpponent("conservative", (0.0, 0.0, 1.0), (0.0, 0.0, 1.0))
AGGRESSIVE = ParametricOpponent("aggressive", (1.0, 1.0, 1.0), (0.0, 1.0, 1.0))
INTERMEDIATE = ParametricOpponent("intermediate", (0.0, 1.0, 1.0), (0.0, 0.0, 1.0))

ARCHETYPES: Dict[str, OpponentPolicy] = {
    "conservative": CONSERVATIVE,
    "aggressive": AGGRESSIVE,
    "intermediate": INTERMEDIATE,
    "nash": NashOpponent(),
}


def get_opponent(name: str) -> OpponentPolicy:
    try:
        return ARCHETYPES[name]
    except KeyError:
        raise ValueError(f"Unknown opponent {name!r}; available: {sorted(ARCHETYPES)}") from None


def expected_payoff(player0: OpponentPolicy, player1: OpponentPolicy) -> float:
    """Exact expected net chips for player 0 when ``player0`` plays seat 0 and
    ``player1`` plays seat 1, enumerating all deals and betting sequences."""

    def value(cards: Tuple[int, int], history: str) -> float:
        if is_terminal(history):
            return float(payoffs(history, cards)[0])
        seat = current_player(history)
        policy = player0 if seat == 0 else player1
        p_bet = policy.bet_probability(cards[seat], history)
        total = 0.0
        if p_bet > 0.0:
            total += p_bet * value(cards, history + "b")
        if p_bet < 1.0:
            total += (1.0 - p_bet) * value(cards, history + "p")
        return total

    deals = all_deals()
    return sum(value(cards, "") for cards in deals) / len(deals)
