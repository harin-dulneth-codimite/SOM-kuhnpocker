"""Observation variables of the Kuhn Poker SOM graph.

SOM (G0.8A number game)            ->  Kuhn Poker adaptation
---------------------------------      -----------------------------------
shared:  round, previous_best_number,  betting_history,
         all_hps,                      opponent_card_at_showdown,
         other_players_previous_choices episode_outcome
per-opp: previous_choice,              opponent_bet_rate_by_card,
         historical_choices            opponent_fold_rate,
                                       opponent_open_bet_rate (added)
private: (none)                        my_card

All values are computed *before* the opponent acts, from public information
and the agent's own card only. The opponent's card of the current hand is
never an input: it is hidden at prediction time and is used afterwards, in
reflection, only when a showdown revealed it.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .interface import HandResult
from .kuhn import BET, CARD_NAMES, CARDS, describe_history, facing_bet

SHARED_VARS = ("betting_history", "opponent_card_at_showdown", "episode_outcome")
PER_OPPONENT_VARS = ("opponent_bet_rate_by_card", "opponent_fold_rate", "opponent_open_bet_rate")
PRIVATE_VARS = ("my_card",)
OBSERVATION_VARS = SHARED_VARS + PER_OPPONENT_VARS + PRIVATE_VARS

ACTION_NODE = "action"

NODE_DESCRIPTIONS: Dict[str, str] = {
    "betting_history": (
        "Betting actions so far in the current hand, who acts next and whether "
        "they face a bet (facing a bet: BET = call, PASS = fold)."
    ),
    "opponent_card_at_showdown": (
        "Opponent cards revealed at showdown in recent hands, with the betting in those hands."
    ),
    "episode_outcome": "The agent's chip results so far in the current episode.",
    "opponent_bet_rate_by_card": (
        "For each card the opponent was seen holding at showdown: how often it bet when "
        "not facing a bet and how often it called when facing a bet."
    ),
    "opponent_fold_rate": "How often the opponent folded (PASS) when facing a bet, over all hands.",
    "opponent_open_bet_rate": "How often the opponent bet when not facing a bet, over all hands.",
    "my_card": "The agent's own private card; the opponent cannot see it and cannot hold the same card.",
    ACTION_NODE: "The opponent's next action: PASS or BET.",
}


def format_rate(hits: int, total: int) -> str:
    if total == 0:
        return "no data yet"
    return f"{hits}/{total} ({hits / total:.2f})"


class OpponentStats:
    """Running per-opponent statistics from public hand outcomes.

    Rates by card are only updated from hands whose showdown revealed the
    opponent's card, so they are conditioned on reaching showdown (a selection
    effect the reflection prompt is told about implicitly via the counts).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.open_decisions = 0
        self.open_bets = 0
        self.facing_decisions = 0
        self.facing_calls = 0
        self.by_card: Dict[int, Dict[str, List[int]]] = {
            c: {"open": [0, 0], "facing": [0, 0]} for c in CARDS
        }
        self.showdowns: List[Dict[str, Any]] = []

    def record_hand(self, result: HandResult) -> None:
        revealed = result.opponent_card
        for history, action in result.opponent_decisions():
            bet = int(action == BET)
            key = "facing" if facing_bet(history) else "open"
            if key == "facing":
                self.facing_decisions += 1
                self.facing_calls += bet
            else:
                self.open_decisions += 1
                self.open_bets += bet
            if revealed is not None:
                self.by_card[revealed][key][0] += bet
                self.by_card[revealed][key][1] += 1
        if revealed is not None:
            self.showdowns.append(
                {
                    "episode": result.episode_index,
                    "hand": result.hand_index,
                    "opponent_card": CARD_NAMES[revealed],
                    "betting": describe_history(result.history, result.agent_player),
                }
            )

    def open_bet_rate(self) -> str:
        return f"bet when not facing a bet: {format_rate(self.open_bets, self.open_decisions)}"

    def fold_rate(self) -> str:
        folds = self.facing_decisions - self.facing_calls
        return f"folded when facing a bet: {format_rate(folds, self.facing_decisions)}"

    def bet_rate_by_card(self) -> Dict[str, Dict[str, str]]:
        return {
            CARD_NAMES[c]: {
                "bet_when_not_facing_bet": format_rate(*self.by_card[c]["open"]),
                "call_when_facing_bet": format_rate(*self.by_card[c]["facing"]),
            }
            for c in CARDS
        }

    def recent_showdowns(self, window: int) -> Any:
        if not self.showdowns or window <= 0:
            return "no showdowns yet"
        return [dict(s) for s in self.showdowns[-window:]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "open_decisions": self.open_decisions,
            "open_bets": self.open_bets,
            "facing_decisions": self.facing_decisions,
            "facing_calls": self.facing_calls,
            "by_card": {CARD_NAMES[c]: v for c, v in self.by_card.items()},
            "showdowns": list(self.showdowns),
        }


def build_observation(
    history: str,
    agent_player: int,
    agent_card: int,
    stats: OpponentStats,
    episode_hands: int,
    episode_net: int,
    last_hand_payoff: Optional[int],
    showdown_window: int,
) -> Dict[str, Any]:
    """Values of every observation variable at an opponent decision point."""
    return {
        "betting_history": describe_history(history, agent_player),
        "opponent_card_at_showdown": stats.recent_showdowns(showdown_window),
        "episode_outcome": {
            "hands_played_this_episode": episode_hands,
            "agent_net_chips_this_episode": episode_net,
            "agent_result_last_hand": last_hand_payoff,
        },
        "opponent_bet_rate_by_card": stats.bet_rate_by_card(),
        "opponent_fold_rate": stats.fold_rate(),
        "opponent_open_bet_rate": stats.open_bet_rate(),
        "my_card": CARD_NAMES[agent_card],
    }
