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
