import pytest

from som_kuhn.kuhn import BET, PASS
from som_kuhn.prompts import (
    KUHN_RULES,
    SOM_SYSTEM_PROMPT,
    TASK_INFER,
    build_decision_prompt,
    format_som_memory,
    parse_action,
    som_messages,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I think so. <action>BET</action>", BET),
        ("<action> PASS </action>", PASS),
        ("<action>bet</action>", BET),  # case-insensitive (MAGE was not)
        ("<action>BET</action> or maybe <action>PASS</action>", BET),  # first tag, as MAGE
        ("<think><action>BET</action></think><action>PASS</action>", PASS),
        ("BET", None),
        ("<action>FOLD</action>", None),
        ("<action>BET", None),
        ("", None),
    ],
)
def test_parse_action_follows_mage_projection(text, expected):
    assert parse_action(text) == expected


def test_decision_prompt_uses_mage_template_and_memory_slot():
    prompt = build_decision_prompt(1, "Your Card: King | Actions: Player 0: Bet", "# Opponent Model\nX")
    assert KUHN_RULES in prompt
    assert "You are playing as Player 1, opponent is Player 0." in prompt
    assert prompt.index("Your Card: King") < prompt.index("# Opponent Model") < prompt.index(
        "Now it's your turn"
    )
    assert prompt.endswith("<action>PASS</action> or <action>BET</action>.")


def test_decision_prompt_without_memory_has_no_empty_block():
    prompt = build_decision_prompt(0, "Your Card: Jack | Actions: No actions yet")
    assert "# Opponent Model" not in prompt
    assert "\n\n\n" not in prompt


def test_format_som_memory_variants():
    both = format_som_memory({BET: "PASS (fold)", PASS: "BET (bet)"}, "GRAPH")
    lines = both.splitlines()
    assert lines[0] == "# Opponent Model"
    assert lines[2] == "- If you PASS, the opponent is predicted to BET (bet)."
    assert lines[3] == "- If you BET, the opponent is predicted to PASS (fold)."
    assert lines[-1] == "GRAPH"
    assert "no opponent response to predict" in format_som_memory({})
    graph_only = format_som_memory(None, "GRAPH")
    assert graph_only == "# Opponent Model\nGRAPH"


def test_som_messages_single_system_then_user_with_task_line():
    msgs = som_messages(TASK_INFER, "  do it  ")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SOM_SYSTEM_PROMPT
    assert msgs[1]["content"] == f"Task: {TASK_INFER}\n\ndo it"


def test_match_prompt_labels_observations_and_hidden_factors():
    from som_kuhn.prompts import match_inquiry

    candidates = {"opponent_card_at_showdown": "cards seen", "opponent_hand_strength": "likely card"}
    text = match_inquiry("estimated_opponent_card_strength", candidates, ["opponent_card_at_showdown"])
    obs_line = next(l for l in text.splitlines() if l.startswith("1. Observation variables"))
    hidden_line = next(l for l in text.splitlines() if l.startswith("2. Hidden factors"))
    assert "opponent_card_at_showdown" in obs_line and "opponent_hand_strength" not in obs_line
    assert "opponent_hand_strength" in hidden_line and "opponent_card_at_showdown" not in hidden_line
    assert "inferred FROM an observation is a hidden factor, NOT the observation" in text
    # a fresh graph has no hidden factors yet
    fresh = match_inquiry("x", {"opponent_card_at_showdown": "cards seen"}, ["opponent_card_at_showdown"])
    assert "2. Hidden factors: unobserved properties of the opponent that were inferred earlier. (none)" in fresh


def test_two_step_prompts_show_only_their_group():
    from som_kuhn.prompts import hidden_match_inquiry, kind_inquiry, observation_match_inquiry

    obs = {"opponent_fold_rate": "fold rate"}
    hidden = {"bluffing_tendency": "bets weak cards"}
    kind = kind_inquiry("guess_x", obs)
    assert "opponent_fold_rate" in kind and '{"kind": "measured"}' in kind and '{"kind": "hidden"}' in kind
    assert "inferred FROM measured data is \"hidden\"" in kind
    o = observation_match_inquiry("x", obs)
    h = hidden_match_inquiry("x", hidden)
    assert "opponent_fold_rate" in o and "bluffing_tendency" not in o
    assert "bluffing_tendency" in h and "opponent_fold_rate" not in h
