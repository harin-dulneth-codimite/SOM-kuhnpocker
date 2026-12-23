import random
from collections import Counter

import pytest

from som_kuhn.kuhn import (
    BET,
    JACK,
    KING,
    NONTERMINAL_HISTORIES,
    PASS,
    QUEEN,
    TERMINAL_HISTORIES,
    KuhnState,
    all_deals,
    current_player,
    deal,
    describe_history,
    facing_bet,
    is_showdown,
    is_terminal,
    payoffs,
    readable_obs,
)


def mage_get_readable_obs(info_str):
    """Verbatim copy of MAGE KuhnPokerWorker.get_readable_obs (reference)."""
    card_map = {"0": "Jack", "1": "Queen", "2": "King"}
    my_card_raw = info_str[0]
    my_card_name = card_map.get(my_card_raw, my_card_raw)
    actions_raw = info_str[1:]
    action_list = []
    for i, char in enumerate(actions_raw):
        player_id = i % 2
        action_name = "Pass" if char == "p" else "Bet"
        action_list.append(f"Player {player_id}: {action_name}")
    actions_display = " -> ".join(action_list) if action_list else "No actions yet"
    return f"Your Card: {my_card_name} | Actions: {actions_display}"


@pytest.mark.parametrize(
    "history, cards, expected",
    [
        ("pp", (KING, JACK), (1, -1)),
        ("pp", (JACK, QUEEN), (-1, 1)),
        ("bb", (QUEEN, JACK), (2, -2)),
        ("bb", (QUEEN, KING), (-2, 2)),
        ("pbb", (KING, QUEEN), (2, -2)),
        ("pbb", (JACK, KING), (-2, 2)),
        ("bp", (JACK, KING), (1, -1)),  # player 1 folds even with the King
        ("pbp", (KING, JACK), (-1, 1)),  # player 0 folds even with the King
    ],
)
def test_payoffs(history, cards, expected):
    assert payoffs(history, cards) == expected


def test_payoffs_are_zero_sum_for_every_deal_and_terminal():
    for cards in all_deals():
        for h in TERMINAL_HISTORIES:
            r0, r1 = payoffs(h, cards)
            assert r0 + r1 == 0 and abs(r0) in (1, 2)


def test_turn_order_and_bet_facing():
    assert [current_player(h) for h in NONTERMINAL_HISTORIES] == [0, 1, 1, 0]
    assert [facing_bet(h) for h in NONTERMINAL_HISTORIES] == [False, False, True, True]
    with pytest.raises(ValueError):
        current_player("pp")


def test_terminal_and_showdown_sets():
    assert {h for h in TERMINAL_HISTORIES if is_showdown(h)} == {"pp", "bb", "pbb"}
    assert not any(is_terminal(h) for h in NONTERMINAL_HISTORIES)
    for bad in ("x", "ppp", "bpb", "pp b"):
        with pytest.raises(ValueError):
            is_terminal(bad)


def test_state_transitions_and_info_state_strings():
    s = KuhnState((QUEEN, KING))
    assert s.current_player() == 0 and s.legal_actions() == (PASS, BET)
    s = s.apply_action(PASS).apply_action(BET)
    assert s.history == "pb"
    assert s.information_state_string(0) == "1pb"  # pyspiel format
    assert s.information_state_string(1) == "2pb"
    s = s.apply_action(BET)
    assert s.is_terminal() and s.is_showdown() and s.returns() == (-2, 2)
    assert s.legal_actions() == ()
    with pytest.raises(ValueError):
        s.apply_action(PASS)


def test_state_validation():
    with pytest.raises(ValueError):
        KuhnState((KING, KING))
    with pytest.raises(ValueError):
        KuhnState((3, 0))
    with pytest.raises(ValueError):
        KuhnState((0, 1), "bpb")


def test_deal_covers_all_six_deals_uniformly():
    rng = random.Random(0)
    counts = Counter(deal(rng).cards for _ in range(6000))
    assert set(counts) == set(all_deals())
    assert all(abs(c - 1000) < 150 for c in counts.values())


def test_readable_obs_matches_mage_reference():
    for card in "012":
        for h in NONTERMINAL_HISTORIES + tuple(TERMINAL_HISTORIES):
            assert readable_obs(card + h) == mage_get_readable_obs(card + h)
    assert readable_obs("1pb") == "Your Card: Queen | Actions: Player 0: Pass -> Player 1: Bet"


def test_describe_history_labels_roles_and_next_actor():
    assert describe_history("", 1) == (
        "no actions yet | next to act: Player 0 (opponent), not facing a bet"
    )
    assert describe_history("b", 0) == (
        "Player 0 (agent): BET | next to act: Player 1 (opponent), facing a bet"
    )
    assert describe_history("pbp", 1) == (
        "Player 0 (opponent): PASS -> Player 1 (agent): BET -> Player 0 (opponent): PASS"
    )


def test_matches_pyspiel_when_available():
    pyspiel = pytest.importorskip("pyspiel")
    game = pyspiel.load_game("kuhn_poker")
    for cards in all_deals():
        for h in TERMINAL_HISTORIES:
            ps = game.new_initial_state()
            ps.apply_action(cards[0])
            ps.apply_action(cards[1])
            ours = KuhnState(cards)
            for ch in h:
                assert ps.information_state_string(ps.current_player()) == ours.information_state_string(
                    ours.current_player()
                )
                a = PASS if ch == "p" else BET
                ps.apply_action(a)
                ours = ours.apply_action(a)
            assert tuple(ps.returns()) == ours.returns()
