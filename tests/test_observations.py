import pytest

from som_kuhn.interface import AgentView, HandResult
from som_kuhn.kuhn import BET, JACK, KING, PASS, QUEEN
from som_kuhn.observations import OBSERVATION_VARS, OpponentStats, build_observation, format_rate


def hand(history, agent_player, agent_card, opp_card=None, payoff=0, e=0, h=0):
    return HandResult(e, h, agent_player, agent_card, history, payoff, opp_card)


def test_hand_result_refuses_hidden_card_and_requires_showdown_card():
    with pytest.raises(ValueError, match="only public at a showdown"):
        hand("bp", 0, KING, opp_card=JACK, payoff=1)
    with pytest.raises(ValueError, match="always reveals"):
        hand("pp", 0, KING, opp_card=None, payoff=1)
    with pytest.raises(ValueError):
        hand("pp", 0, KING, opp_card=KING, payoff=1)
    with pytest.raises(ValueError):
        hand("pb", 0, KING)


@pytest.mark.parametrize(
    "history, agent_player, expected",
    [
        ("pbb", 0, [("p", BET)]),  # opponent is player 1
        ("pbb", 1, [("", PASS), ("pb", BET)]),  # opponent is player 0
        ("bp", 0, [("b", PASS)]),
        ("bp", 1, [("", BET)]),
    ],
)
def test_opponent_decisions(history, agent_player, expected):
    opp_card = QUEEN if history in ("pp", "bb", "pbb") else None
    assert hand(history, agent_player, KING, opp_card).opponent_decisions() == expected


def test_agent_view_properties():
    v = AgentView(1, QUEEN, "b")
    assert v.opponent == 0 and v.legal_actions == (PASS, BET)
    assert v.readable == "Your Card: Queen | Actions: Player 0: Bet"
    assert AgentView(0, QUEEN, "bb").legal_actions == ()
    with pytest.raises(ValueError):
        AgentView(2, QUEEN, "")


def test_stats_use_revealed_cards_only():
    stats = OpponentStats()
    # Showdown: agent P0 checks, opponent (P1, King) bets, agent calls.
    stats.record_hand(hand("pbb", 0, QUEEN, opp_card=KING, payoff=-2))
    # Fold: agent P0 bets, opponent (P1) folds -> card hidden.
    stats.record_hand(hand("bp", 0, KING, payoff=1, h=1))
    # Showdown: agent P0 bets, opponent (P1, Queen) calls.
    stats.record_hand(hand("bb", 0, KING, opp_card=QUEEN, payoff=2, h=2))

    assert (stats.open_bets, stats.open_decisions) == (1, 1)
    assert (stats.facing_calls, stats.facing_decisions) == (1, 2)
    assert stats.fold_rate() == "folded when facing a bet: 1/2 (0.50)"
    assert stats.open_bet_rate() == "bet when not facing a bet: 1/1 (1.00)"
    by_card = stats.bet_rate_by_card()
    assert by_card["King"] == {"bet_when_not_facing_bet": "1/1 (1.00)", "call_when_facing_bet": "no data yet"}
    assert by_card["Queen"] == {"bet_when_not_facing_bet": "no data yet", "call_when_facing_bet": "1/1 (1.00)"}
    assert by_card["Jack"]["call_when_facing_bet"] == "no data yet"  # the fold is not attributed
    assert [s["opponent_card"] for s in stats.showdowns] == ["King", "Queen"]
    assert stats.recent_showdowns(1) == [stats.showdowns[-1]]


def test_stats_reset_and_empty_formatting():
    stats = OpponentStats()
    assert stats.recent_showdowns(5) == "no showdowns yet"
    assert stats.fold_rate() == "folded when facing a bet: no data yet"
    stats.record_hand(hand("pp", 1, JACK, opp_card=QUEEN, payoff=-1))
    stats.reset()
    assert stats.open_decisions == 0 and stats.showdowns == []
    assert format_rate(0, 0) == "no data yet" and format_rate(1, 3) == "1/3 (0.33)"


def test_build_observation_has_exactly_the_graph_variables():
    stats = OpponentStats()
    obs = build_observation("b", 0, KING, stats, 2, -1, -2, showdown_window=3)
    assert tuple(obs) == OBSERVATION_VARS
    assert obs["my_card"] == "King"
    assert obs["betting_history"].endswith("next to act: Player 1 (opponent), facing a bet")
    assert obs["episode_outcome"] == {
        "hands_played_this_episode": 2,
        "agent_net_chips_this_episode": -1,
        "agent_result_last_hand": -2,
    }
