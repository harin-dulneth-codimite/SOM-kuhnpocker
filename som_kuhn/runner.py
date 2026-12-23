"""Play hands / episodes / meta-episodes between an agent and opponents.

Terminology (proposal): a *hand* is one deal of Kuhn Poker; an *episode* is
``hands_per_episode`` hands against one opponent policy; a *meta-episode* is
a sequence of episodes. Passing one opponent per episode is how opponent
schedules (S0-S3, Objective 1) plug in.

:class:`HandRecord` is the evaluator's ground truth (both cards, opponent
name); the agent only receives the public :class:`HandResult`.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

from .interface import AgentView, BaseKuhnAgent, HandResult
from .kuhn import KuhnState, deal
from .opponents import OpponentPolicy

POSITION_MODES = ("first", "second", "alternate")


@dataclass(frozen=True)
class HandRecord:
    episode_index: int
    hand_index: int
    opponent: str
    agent_player: int
    cards: Tuple[int, int]
    history: str
    agent_payoff: int

    def to_dict(self) -> dict:
        return asdict(self)


def agent_seat(mode: str, global_hand_index: int) -> int:
    """MAGE ``play_mode``: 'first' (player 0), 'second' (player 1); plus
    'alternate', which swaps seats every hand."""
    if mode == "first":
        return 0
    if mode == "second":
        return 1
    if mode == "alternate":
        return global_hand_index % 2
    raise ValueError(f"position must be one of {POSITION_MODES}, got {mode!r}")


def play_hand(
    agent: BaseKuhnAgent,
    opponent: OpponentPolicy,
    agent_player: int,
    deal_rng: random.Random,
    opponent_rng: random.Random,
    episode_index: int = 0,
    hand_index: int = 0,
    state: Optional[KuhnState] = None,
) -> HandRecord:
    state = state if state is not None else deal(deal_rng)
    opp = 1 - agent_player

    def view() -> AgentView:
        return AgentView(agent_player, state.cards[agent_player], state.history, episode_index, hand_index)

    agent.start_hand(view())
    while not state.is_terminal():
        if state.current_player() == agent_player:
            action = agent.act(view())
            if action not in state.legal_actions():
                raise ValueError(f"Agent returned illegal action {action!r}")
        else:
            agent.on_opponent_turn(view())
            action = opponent.act(state.cards[opp], state.history, opponent_rng)
        state = state.apply_action(action)

    payoff = state.returns()[agent_player]
    agent.end_hand(
        HandResult(
            episode_index=episode_index,
            hand_index=hand_index,
            agent_player=agent_player,
            agent_card=state.cards[agent_player],
            history=state.history,
            agent_payoff=payoff,
            opponent_card=state.cards[opp] if state.is_showdown() else None,
        )
    )
    return HandRecord(episode_index, hand_index, opponent.name, agent_player, state.cards, state.history, payoff)


def play_meta_episode(
    agent: BaseKuhnAgent,
    opponents: Sequence[OpponentPolicy],
    hands_per_episode: int,
    seed: int,
    position: str = "alternate",
) -> List[HandRecord]:
    """Play ``len(opponents)`` episodes; episode ``e`` uses ``opponents[e]``.

    Deals and opponent randomness use separate seeded streams, so the same
    seed gives the same deals to every agent (paired comparisons)."""
    if hands_per_episode < 1:
        raise ValueError("hands_per_episode must be >= 1")
    if position not in POSITION_MODES:
        raise ValueError(f"position must be one of {POSITION_MODES}, got {position!r}")
    master = random.Random(seed)
    deal_rng = random.Random(master.getrandbits(64))
    opponent_rng = random.Random(master.getrandbits(64))
    records: List[HandRecord] = []
    for e, opponent in enumerate(opponents):
        agent.start_episode(e)
        for h in range(hands_per_episode):
            seat = agent_seat(position, e * hands_per_episode + h)
            records.append(play_hand(agent, opponent, seat, deal_rng, opponent_rng, e, h))
        agent.end_episode()
    return records
