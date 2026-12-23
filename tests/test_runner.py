import random

import pytest
from conftest import ScriptedAgent

from som_kuhn.kuhn import BET, JACK, KING, PASS, QUEEN, KuhnState
from som_kuhn.opponents import AGGRESSIVE, CONSERVATIVE, INTERMEDIATE
from som_kuhn.runner import agent_seat, play_hand, play_meta_episode


def hand(agent, opponent, cards, agent_player):
    rng = random.Random(0)
    return play_hand(agent, opponent, agent_player, rng, rng, 2, 3, state=KuhnState(cards))


def test_hook_order_as_first_player():
    agent = ScriptedAgent(PASS)
    rec = hand(agent, AGGRESSIVE, (QUEEN, KING), agent_player=0)
    assert rec.history == "pbp" and rec.agent_payoff == -1
    assert agent.events == [
        ("start_hand", ""),
        ("act", ""),
        ("opponent_turn", "p"),
        ("act", "pb"),
        ("end_hand", "pbp"),
    ]


def test_hook_order_as_second_player():
    agent = ScriptedAgent(BET)
    rec = hand(agent, CONSERVATIVE, (KING, JACK), agent_player=1)
    assert rec.history == "bb" and rec.agent_payoff == -2
    assert agent.events == [("start_hand", ""), ("opponent_turn", ""), ("act", "b"), ("end_hand", "bb")]


def test_agent_only_sees_opponent_card_at_showdown():
    agent = ScriptedAgent(BET)
    hand(agent, CONSERVATIVE, (QUEEN, JACK), agent_player=0)  # opponent folds J
    hand(agent, INTERMEDIATE, (QUEEN, KING), agent_player=0)  # opponent calls K
    fold, showdown = agent.results
    assert fold.history == "bp" and fold.opponent_card is None and fold.agent_payoff == 1
    assert showdown.history == "bb" and showdown.opponent_card == KING
    assert (showdown.episode_index, showdown.hand_index) == (2, 3)


def test_illegal_agent_action_raises():
    with pytest.raises(ValueError):
        hand(ScriptedAgent(7), CONSERVATIVE, (QUEEN, JACK), agent_player=0)


@pytest.mark.parametrize("mode, seats", [("first", [0, 0, 0, 0]), ("second", [1, 1, 1, 1]), ("alternate", [0, 1, 0, 1])])
def test_agent_seat(mode, seats):
    assert [agent_seat(mode, i) for i in range(4)] == seats


def test_meta_episode_schedule_seats_and_hooks():
    agent = ScriptedAgent(PASS)
    records = play_meta_episode(agent, [CONSERVATIVE, AGGRESSIVE], hands_per_episode=3, seed=1)
    assert [r.opponent for r in records] == ["conservative"] * 3 + ["aggressive"] * 3
    assert [(r.episode_index, r.hand_index) for r in records] == [(e, h) for e in range(2) for h in range(3)]
    assert [r.agent_player for r in records] == [0, 1, 0, 1, 0, 1]
    starts = [ev for ev in agent.events if ev[0] in ("start_episode", "end_episode")]
    assert starts == [("start_episode", 0), ("end_episode",), ("start_episode", 1), ("end_episode",)]
    for r in records:
        assert KuhnState(r.cards, r.history).returns()[r.agent_player] == r.agent_payoff


def test_meta_episode_is_reproducible_and_paired_across_agents():
    a = play_meta_episode(ScriptedAgent(PASS), [AGGRESSIVE] * 2, 5, seed=42)
    b = play_meta_episode(ScriptedAgent(PASS), [AGGRESSIVE] * 2, 5, seed=42)
    c = play_meta_episode(ScriptedAgent(BET), [AGGRESSIVE] * 2, 5, seed=42)
    d = play_meta_episode(ScriptedAgent(PASS), [AGGRESSIVE] * 2, 5, seed=43)
    assert a == b
    assert [r.cards for r in a] == [r.cards for r in c]  # same deals for every agent
    assert [r.cards for r in a] != [r.cards for r in d]


def test_meta_episode_validation():
    with pytest.raises(ValueError):
        play_meta_episode(ScriptedAgent(), [CONSERVATIVE], 0, seed=0)
    with pytest.raises(ValueError):
        play_meta_episode(ScriptedAgent(), [CONSERVATIVE], 1, seed=0, position="mixed")
