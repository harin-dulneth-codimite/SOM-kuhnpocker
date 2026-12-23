"""Agent-facing views and the base agent interface.

The runner talks to every agent (SOM now, baselines B0-B3 later) through
:class:`BaseKuhnAgent`. Agents only ever receive *public* information plus
their own card: :class:`HandResult` refuses to carry the opponent's card
unless the hand ended in a showdown.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

from .kuhn import (
    ACTIONS,
    CARDS,
    CHAR_TO_ACTION,
    is_showdown,
    is_terminal,
    readable_obs,
    validate_history,
)


@dataclass(frozen=True)
class AgentView:
    """What the agent knows at one of its decision points (or the opponent's)."""

    player: int
    card: int
    history: str
    episode_index: int = 0
    hand_index: int = 0

    def __post_init__(self) -> None:
        if self.player not in (0, 1):
            raise ValueError(f"player must be 0 or 1, got {self.player!r}")
        if self.card not in CARDS:
            raise ValueError(f"Invalid card {self.card!r}")
        validate_history(self.history)

    @property
    def opponent(self) -> int:
        return 1 - self.player

    @property
    def legal_actions(self) -> Tuple[int, ...]:
        return () if is_terminal(self.history) else ACTIONS

    @property
    def info_state(self) -> str:
        return f"{self.card}{self.history}"

    @property
    def readable(self) -> str:
        return readable_obs(self.info_state)


@dataclass(frozen=True)
class HandResult:
    """Public outcome of one hand, from the agent's perspective.

    ``opponent_card`` is the card revealed at showdown, or ``None`` when a
    player folded (the card is then never shown in Kuhn Poker).
    """

    episode_index: int
    hand_index: int
    agent_player: int
    agent_card: int
    history: str
    agent_payoff: int
    opponent_card: Optional[int] = None

    def __post_init__(self) -> None:
        if not is_terminal(self.history):
            raise ValueError(f"Hand history {self.history!r} is not terminal")
        if self.showdown and self.opponent_card is None:
            raise ValueError("A showdown always reveals the opponent's card")
        if not self.showdown and self.opponent_card is not None:
            raise ValueError("The opponent's card is only public at a showdown")
        if self.opponent_card is not None and self.opponent_card == self.agent_card:
            raise ValueError("Opponent cannot hold the agent's card")

    @property
    def showdown(self) -> bool:
        return is_showdown(self.history)

    @property
    def opponent_player(self) -> int:
        return 1 - self.agent_player

    def opponent_decisions(self) -> List[Tuple[str, int]]:
        """``(history_before_decision, action)`` for every opponent move."""
        return [
            (self.history[:i], CHAR_TO_ACTION[ch])
            for i, ch in enumerate(self.history)
            if i % 2 == self.opponent_player
        ]

    def to_dict(self) -> dict:
        return asdict(self)


class BaseKuhnAgent:
    """Hooks called by :mod:`som_kuhn.runner`, in this order per meta-episode::

        start_episode(e)
            start_hand(view)
                on_opponent_turn(view) / act(view)   (alternating, per move)
            end_hand(result)
        end_episode()
    """

    name = "base"

    def start_episode(self, episode_index: int) -> None:
        pass

    def start_hand(self, view: AgentView) -> None:
        pass

    def on_opponent_turn(self, view: AgentView) -> None:
        """Called just before the opponent acts; ``view.history`` is the
        history the opponent is about to act at."""

    def act(self, view: AgentView) -> int:
        raise NotImplementedError

    def end_hand(self, result: HandResult) -> None:
        pass

    def end_episode(self) -> None:
        pass
