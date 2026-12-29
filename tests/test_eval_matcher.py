"""scripts/eval_matcher.py: labelled cases are consistent and scoring is right."""
import importlib.util
import json
from pathlib import Path

from conftest import FakeLLM

from som_kuhn.observations import NODE_DESCRIPTIONS, OBSERVATION_VARS
from som_kuhn.prompts import hidden_match_inquiry, kind_inquiry, match_inquiry, observation_match_inquiry

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_matcher.py"
_spec = importlib.util.spec_from_file_location("eval_matcher", _PATH)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

ALL_CASES = ev.CASES + ev.HELDOUT


def answers(values):
    it = iter(values)
    return FakeLLM(match=lambda m: json.dumps({"match": next(it)}))


def has_hidden(graph):
    return any(n not in OBSERVATION_VARS for n in ev.GRAPHS[graph])


def two_step_fake(cases, kind_of=None, match_of=None):
    """Scripted answers in call order: one kind call per case, then a match
    call unless the chosen group is empty (hidden kind in a fresh graph)."""
    kind_of = kind_of or (lambda c: "measured" if c[3] == ev.REWORDED else "hidden")
    match_of = match_of or (lambda c: c[2])
    kinds, matches = [], []
    for case in cases:
        kind = kind_of(case)
        kinds.append(kind)
        if kind == "measured" or has_hidden(case[1]):
            matches.append(match_of(case))
    k, m = iter(kinds), iter(matches)
    return FakeLLM(kind=lambda msgs: json.dumps({"kind": next(k)}),
                   match=lambda msgs: json.dumps({"match": next(m)}))


def test_cases_are_well_formed():
    for name, graph, expected, kind in ALL_CASES:
        assert graph in ev.GRAPHS
        assert name not in ev.GRAPHS[graph]  # exact names never reach the matcher
        if expected is not None:
            assert expected in ev.GRAPHS[graph], (name, expected)
        if kind == ev.REWORDED:
            assert expected in OBSERVATION_VARS
        if kind == ev.SAME_HIDDEN:
            assert expected not in OBSERVATION_VARS
    dev_pairs = {(c[0], c[1]) for c in ev.CASES}
    assert not any((c[0], c[1]) in dev_pairs for c in ev.HELDOUT)  # held-out really is new
    assert ("estimated_opponent_card_strength", "fresh", None, ev.NEW_HIDDEN) in ev.CASES  # smoke-run failure


def test_no_case_is_an_example_inside_any_prompt():
    obs = {n: NODE_DESCRIPTIONS[n] for n in OBSERVATION_VARS}
    hidden = {n: d for n, d in ev.MATURE.items() if n not in OBSERVATION_VARS}
    prompts = [
        match_inquiry("NEW", ev.MATURE, OBSERVATION_VARS),
        kind_inquiry("NEW", obs),
        observation_match_inquiry("NEW", obs),
        hidden_match_inquiry("NEW", hidden),
    ]
    for name, *_ in ALL_CASES:
        for text in prompts:
            assert f"'{name}'" not in text, name


def test_perfect_single_step_matcher_scores_100_percent_on_both_splits():
    result = ev.evaluate(answers([c[2] for c in ALL_CASES]), "new")
    for split in ("dev", "heldout"):
        sm = result["splits"][split]
        assert sm["accuracy"] == 1.0 and sm["absorbed"] == sm["over_merged"] == sm["under_merged"] == 0


def test_perfect_two_step_matcher_scores_100_percent():
    result = ev.evaluate(two_step_fake(ALL_CASES), "two-step")
    assert all(sm["accuracy"] == 1.0 for sm in result["splits"].values())


def test_two_step_cannot_absorb_a_hidden_factor_into_an_observation():
    """Even if step 2 answers with an observation, a hidden node is only
    compared with hidden factors, so the answer is rejected."""
    fake = two_step_fake(ALL_CASES, kind_of=lambda c: "hidden", match_of=lambda c: "opponent_card_at_showdown")
    result = ev.evaluate(fake, "two-step")
    assert all(sm["absorbed"] == 0 for sm in result["splits"].values())


def test_old_prompt_absorbing_everything_is_reported_per_split():
    result = ev.evaluate(answers(["opponent_card_at_showdown"] * len(ALL_CASES)), "old")
    for split, cases in ev.SPLITS.items():
        hidden_cases = sum(1 for c in cases if c[3] != ev.REWORDED)
        assert result["splits"][split]["absorbed"] == hidden_cases
    text = ev.report(result)
    assert "x [dev] estimated_opponent_card_strength [fresh] expected None, got opponent_card_at_showdown  (absorbed)" in text
    assert "[heldout]" in text


def test_missed_rewordings_and_invented_names_are_under_merges():
    reworded = [c for c in ev.CASES if c[3] == ev.REWORDED][:2]
    result = ev.evaluate(answers([None, "made_up_node"]), "new", splits={"dev": reworded})
    assert [r["outcome"] for r in result["rows"]] == ["missed rewording", "missed rewording"]
    assert result["splits"]["dev"]["under_merged"] == 2


def test_unparseable_kind_counts_as_parse_failure():
    case = [("risk_aversion", "mature", None, ev.NEW_HIDDEN)]
    result = ev.evaluate(FakeLLM(kind="not json"), "two-step", splits={"dev": case})
    sm = result["splits"]["dev"]
    assert sm["parse_failures"] == 1 and sm["accuracy"] == 1.0  # no match = a new node


def test_old_prompt_does_not_separate_node_kinds():
    old = ev.legacy_match_inquiry("x", ev.FRESH, OBSERVATION_VARS)
    assert "Hidden factors" not in old and "semantically equivalent" in old
