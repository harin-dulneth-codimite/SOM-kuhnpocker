"""scripts/eval_matcher.py: labelled cases are consistent and scoring is right."""
import importlib.util
import json
from pathlib import Path

from conftest import FakeLLM

from som_kuhn.observations import OBSERVATION_VARS
from som_kuhn.prompts import match_inquiry

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_matcher.py"
_spec = importlib.util.spec_from_file_location("eval_matcher", _PATH)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def answers(values):
    it = iter(values)
    return FakeLLM(match=lambda m: json.dumps({"match": next(it)}))


def test_cases_are_well_formed_and_avoid_prompt_examples():
    prompt_text = match_inquiry("NEW", ev.MATURE, OBSERVATION_VARS)
    for name, graph, expected, kind in ev.CASES:
        assert graph in ev.GRAPHS
        if expected is not None:
            assert expected in ev.GRAPHS[graph], (name, expected)
        assert name not in ev.GRAPHS[graph]  # exact names never reach the matcher
        assert f"'{name}'" not in prompt_text  # not one of the prompt's own examples
        if kind == ev.REWORDED:
            assert expected in OBSERVATION_VARS
    # the smoke-run failure is in the set
    assert ("estimated_opponent_card_strength", "fresh", None, ev.NEW_HIDDEN) in ev.CASES


def test_perfect_matcher_scores_100_percent():
    result = ev.evaluate(answers([c[2] for c in ev.CASES]), "new")
    assert result["accuracy"] == 1.0 and result["absorbed"] == 0 and result["parse_failures"] == 0


def test_absorbing_into_observation_is_counted_separately():
    # answer every case with an observation variable, as the 4B model did once
    result = ev.evaluate(answers(["opponent_card_at_showdown"] * len(ev.CASES)), "old")
    hidden_cases = sum(1 for c in ev.CASES if c[3] != ev.REWORDED)
    assert result["absorbed"] == hidden_cases
    text = ev.report(result)
    assert "estimated_opponent_card_strength [fresh] expected None, got opponent_card_at_showdown  (absorbed)" in text


def test_missed_rewordings_and_invented_names():
    reworded = [c for c in ev.CASES if c[3] == ev.REWORDED][:2]
    result = ev.evaluate(answers([None, "made_up_node"]), "new", cases=reworded)
    assert [r["outcome"] for r in result["rows"]] == ["missed rewording", "missed rewording"]


def test_old_prompt_does_not_separate_node_kinds():
    old = ev.legacy_match_inquiry("x", ev.FRESH, OBSERVATION_VARS)
    assert "Hidden factors" not in old and "semantically equivalent" in old
