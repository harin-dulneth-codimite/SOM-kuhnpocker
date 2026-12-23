"""Kuhn Poker rules engine.

Pure-Python re-implementation of the parts of OpenSpiel's ``kuhn_poker`` game
that MAGE uses (``MAGE/agent_system/environments/kuhnpoker/envs.py``), so the
project runs without ``pyspiel`` (which has no Windows wheels).

Conventions follow pyspiel exactly, so the two are interchangeable:

* cards: 0 = Jack, 1 = Queen, 2 = King
* actions: 0 = PASS (history char ``'p'``), 1 = BET (history char ``'b'``)
* ``information_state_string(player) == f"{card}{history}"``, e.g. ``"1pb"``
* each player antes 1 chip; ``returns()`` gives the net chips of each player
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Tuple

JACK, QUEEN, KING = 0, 1, 2
CARDS = (JACK, QUEEN, KING)
CARD_NAMES = {JACK: "Jack", QUEEN: "Queen", KING: "King"}

PASS, BET = 0, 1
ACTIONS = (PASS, BET)
ACTION_NAMES = {PASS: "PASS", BET: "BET"}
ACTION_CHARS = {PASS: "p", BET: "b"}
CHAR_TO_ACTION = {"p": PASS, "b": BET}

TERMINAL_HISTORIES = frozenset({"pp", "bp", "bb", "pbp", "pbb"})
SHOWDOWN_HISTORIES = frozenset({"pp", "bb", "pbb"})
NONTERMINAL_HISTORIES = ("", "p", "b", "pb")
_VALID_HISTORIES = frozenset(NONTERMINAL_HISTORIES) | TERMINAL_HISTORIES


def validate_history(history: str) -> None:
    if history not in _VALID_HISTORIES:
        raise ValueError(f"Invalid Kuhn Poker betting history: {history!r}")


def is_terminal(history: str) -> bool:
    validate_history(history)
    return history in TERMINAL_HISTORIES


def is_showdown(history: str) -> bool:
    validate_history(history)
    return history in SHOWDOWN_HISTORIES


def current_player(history: str) -> int:
    """Player to act at a non-terminal history ('' -> 0, 'p' -> 1, 'b' -> 1, 'pb' -> 0)."""
    if is_terminal(history):
        raise ValueError(f"No player to act at terminal history {history!r}")
    return len(history) % 2


def facing_bet(history: str) -> bool:
    """Whether the player to act faces an outstanding bet (PASS = fold, BET = call)."""
    validate_history(history)
    return "b" in history


def payoffs(history: str, cards: Tuple[int, int]) -> Tuple[int, int]:
    """Net chips (player 0, player 1) at a terminal history."""
    if not is_terminal(history):
        raise ValueError(f"History {history!r} is not terminal")
    if history == "bp":  # player 1 folds to player 0's bet
        winner, amount = 0, 1
    elif history == "pbp":  # player 0 folds to player 1's bet
        winner, amount = 1, 1
    else:  # showdown
        amount = 1 if history == "pp" else 2
        winner = 0 if cards[0] > cards[1] else 1
    return (amount, -amount) if winner == 0 else (-amount, amount)


@dataclass(frozen=True)
class KuhnState:
    """Immutable Kuhn Poker state after the chance deal."""

    cards: Tuple[int, int]
    history: str = ""

    def __post_init__(self) -> None:
        if len(self.cards) != 2 or any(c not in CARDS for c in self.cards):
            raise ValueError(f"Invalid cards: {self.cards!r}")
        if self.cards[0] == self.cards[1]:
            raise ValueError("Players cannot hold the same card")
        validate_history(self.history)

    def is_terminal(self) -> bool:
        return is_terminal(self.history)

    def is_showdown(self) -> bool:
        return is_showdown(self.history)

    def current_player(self) -> int:
        return current_player(self.history)

    def legal_actions(self) -> Tuple[int, ...]:
        return () if self.is_terminal() else ACTIONS

    def apply_action(self, action: int) -> "KuhnState":
        if action not in self.legal_actions():
            raise ValueError(f"Illegal action {action!r} at history {self.history!r}")
        return KuhnState(self.cards, self.history + ACTION_CHARS[action])

    def returns(self) -> Tuple[int, int]:
        return payoffs(self.history, self.cards)

    def information_state_string(self, player: int) -> str:
        return f"{self.cards[player]}{self.history}"


def deal(rng: random.Random) -> KuhnState:
    """Deal one card to each player uniformly at random (third card unseen)."""
    c0, c1 = rng.sample(CARDS, 2)
    return KuhnState((c0, c1))


def all_deals() -> Tuple[Tuple[int, int], ...]:
    """The 6 equally likely deals."""
    return tuple((a, b) for a in CARDS for b in CARDS if a != b)


def readable_obs(info_state: str) -> str:
    """Verbatim port of MAGE's ``KuhnPokerWorker.get_readable_obs``.

    ``"1pb"`` -> ``"Your Card: Queen | Actions: Player 0: Pass -> Player 1: Bet"``
    """
    card_map = {"0": "Jack", "1": "Queen", "2": "King"}
    my_card_raw = info_state[0]
    my_card_name = card_map.get(my_card_raw, my_card_raw)
    actions_raw = info_state[1:]
    action_list = []
    for i, char in enumerate(actions_raw):
        player_id = i % 2
        action_name = "Pass" if char == "p" else "Bet"
        action_list.append(f"Player {player_id}: {action_name}")
    actions_display = " -> ".join(action_list) if action_list else "No actions yet"
    return f"Your Card: {my_card_name} | Actions: {actions_display}"


def describe_history(history: str, agent_player: int) -> str:
    """Public betting sequence labelled with agent/opponent roles.

    Used for the SOM ``betting_history`` observation variable. At a
    non-terminal history it also states who acts next and whether they face a
    bet, which is public information that decides what PASS/BET mean.
    """
    validate_history(history)
    roles = {agent_player: "agent", 1 - agent_player: "opponent"}
    moves = [
        f"Player {i % 2} ({roles[i % 2]}): {ACTION_NAMES[CHAR_TO_ACTION[ch]]}"
        for i, ch in enumerate(history)
    ]
    text = " -> ".join(moves) if moves else "no actions yet"
    if not is_terminal(history):
        nxt = current_player(history)
        situation = "facing a bet" if facing_bet(history) else "not facing a bet"
        text += f" | next to act: Player {nxt} ({roles[nxt]}), {situation}"
    return text
