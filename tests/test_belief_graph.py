import json

import networkx as nx
import pytest

from som_kuhn.belief_graph import BeliefGraph, UpdateStats, normalize_node_name
from som_kuhn.observations import ACTION_NODE, NODE_DESCRIPTIONS, OBSERVATION_VARS

INITIAL = (("betting_history", ACTION_NODE), ("opponent_bet_rate_by_card", ACTION_NODE))
STRENGTH = "estimated_opponent_card_strength"


class Recorder:
    """Matcher/describer doubles that record calls."""

    def __init__(self, matches=None):
        self.matches = matches or {}
        self.match_calls = []
        self.describe_calls = []

    def match(self, name, candidates):
        self.match_calls.append((name, dict(candidates)))
        return self.matches.get(name)

    def describe(self, name, chain):
        self.describe_calls.append((name, list(chain)))
        return f"desc of {name}"


def make_graph(K=2):
    return BeliefGraph(OBSERVATION_VARS, NODE_DESCRIPTIONS, INITIAL, K=K)


def merge(g, chains, rec=None):
    rec = rec or Recorder()
    return g.merge_chains(chains, rec.match, rec.describe), rec


def test_initial_graph():
    g = make_graph()
    assert set(g.graph.nodes) == set(OBSERVATION_VARS) | {ACTION_NODE}
    assert set(g.graph.edges) == set(INITIAL)
    assert g.edge_counts == {e: 0 for e in INITIAL}
    assert g.intermediate_nodes == [] and g.node_counts == {}
    assert g.inference_order() == [ACTION_NODE]
    with pytest.raises(ValueError):
        BeliefGraph(OBSERVATION_VARS, NODE_DESCRIPTIONS, [("action", "betting_history")])
    with pytest.raises(ValueError):
        BeliefGraph(OBSERVATION_VARS, NODE_DESCRIPTIONS, [("made_up", ACTION_NODE)])


def test_new_node_starts_at_one_and_is_described():
    g = make_graph()
    stats, rec = merge(g, [["opponent_bet_rate_by_card", STRENGTH, "action"]])
    assert g.node_counts == {STRENGTH: 1}
    assert g.descriptions[STRENGTH] == f"desc of {STRENGTH}"
    assert stats.new_nodes == [STRENGTH] and stats.confirmed_nodes == []
    assert stats.new_edges == [("opponent_bet_rate_by_card", STRENGTH), (STRENGTH, ACTION_NODE)]
    assert stats.new_node_fraction == 1.0
    assert rec.describe_calls == [(STRENGTH, ["opponent_bet_rate_by_card", STRENGTH, "action"])]
    assert g.inference_order() == [STRENGTH, ACTION_NODE]


def test_exact_rediscovery_confirms_without_llm_match():
    g = make_graph()
    merge(g, [["opponent_bet_rate_by_card", STRENGTH, "action"]])
    stats, rec = merge(g, [["Opponent Bet-Rate by Card", "Estimated Opponent Card Strength", "action"]])
    assert g.node_counts == {STRENGTH: 2}
    assert stats.confirmed_nodes == [STRENGTH] and stats.new_nodes == []
    assert stats.new_node_fraction == 0.0
    assert g.edge_counts[(STRENGTH, ACTION_NODE)] == 2
    assert rec.match_calls == [] and rec.describe_calls == []


def test_matched_synonym_is_confirmed_and_used_for_next_edge():
    """Regression for SOM bug: the raw synonym must not become an orphan node."""
    g = make_graph()
    merge(g, [["opponent_bet_rate_by_card", STRENGTH, "action"]])
    rec = Recorder(matches={"card_strength": STRENGTH})
    stats, _ = merge(g, [["opponent_fold_rate", "card_strength", "action"]], rec)
    assert "card_strength" not in g.graph
    assert g.node_counts == {STRENGTH: 2}
    assert ("opponent_fold_rate", STRENGTH) in g.graph.edges
    assert stats.confirmed_nodes == [STRENGTH]
    assert STRENGTH in rec.match_calls[0][1]  # candidates include existing nodes
    g.prune()  # SOM crashed here with KeyError


def test_action_is_never_counted_and_last_node_forced_to_action():
    g = make_graph()
    stats, rec = merge(g, [["betting_history", "opponent_next_move"]])
    assert stats.confirmed_edges == [("betting_history", ACTION_NODE)]
    assert g.node_counts == {} and "opponent_next_move" not in g.graph
    stats, _ = merge(g, [["betting_history", "action", "action"]])
    assert g.node_counts == {} and stats.new_nodes == []
    assert g.edge_counts[("betting_history", ACTION_NODE)] == 2


def test_start_node_must_be_an_observation_variable():
    g = make_graph()
    stats, _ = merge(g, [["gut_feeling", "action"]])
    assert stats.rejected_chains[0]["reason"].startswith("start node")
    assert "gut_feeling" not in g.graph
    rec = Recorder(matches={"fold_frequency": "opponent_fold_rate"})
    stats, _ = merge(g, [["fold_frequency", "action"]], rec)
    assert stats.rejected_chains == []
    assert g.edge_counts[("opponent_fold_rate", ACTION_NODE)] == 1


def test_intermediate_matching_an_observation_restarts_chain_there():
    g = make_graph()
    rec = Recorder(matches={"folding": "opponent_fold_rate"})
    stats, _ = merge(g, [["betting_history", "folding", "action"]], rec)
    assert g.node_counts == {}
    assert stats.new_edges == [("opponent_fold_rate", ACTION_NODE)]


@pytest.mark.parametrize(
    "chain",
    [
        ["betting_history"],
        ["betting_history", "a", "b", "action"],
        "betting_history -> action",
        ["betting_history", 3],
        [],
    ],
)
def test_malformed_chains_are_rejected(chain):
    g = make_graph()
    stats, _ = merge(g, [chain])
    assert len(stats.rejected_chains) == 1
    assert set(g.graph.edges) == set(INITIAL)


def test_prune_keeps_top_k_with_discovery_order_tiebreak():
    g = make_graph(K=2)
    for name in ["n_a", "n_b", "n_c"]:
        merge(g, [["betting_history", name, "action"]])
    merge(g, [["betting_history", "n_c", "action"]])  # n_c: 2, n_a: 1, n_b: 1
    pruned = g.prune()
    assert pruned == ["n_b"]  # n_a wins the tie (discovered first)
    assert g.intermediate_nodes == ["n_a", "n_c"]
    assert all("n_b" not in e for e in g.edge_counts)
    assert "n_b" not in g.descriptions and "n_b" not in g.node_counts
    # A pruned node that comes back starts again at 1 (SOM behaviour).
    merge(g, [["betting_history", "n_b", "action"]])
    assert g.node_counts["n_b"] == 1


def test_no_pruning_ablation_and_k_zero():
    g = BeliefGraph(OBSERVATION_VARS, NODE_DESCRIPTIONS, INITIAL, K=None)
    for name in ["n_a", "n_b", "n_c"]:
        merge(g, [["betting_history", name, "action"]])
    assert g.prune() == [] and len(g.intermediate_nodes) == 3
    g0 = make_graph(K=0)
    merge(g0, [["betting_history", "n_a", "action"]])
    assert g0.prune() == ["n_a"] and nx.is_directed_acyclic_graph(g0.graph)


def test_inference_order_excludes_nodes_not_feeding_the_action():
    g = make_graph(K=None)
    merge(g, [["betting_history", "n_a", "action"]])
    g.graph.add_node("dangling")
    g.node_counts["dangling"] = 1
    g.descriptions["dangling"] = "x"
    g.graph.add_edge("my_card", "dangling")
    assert g.inference_order() == ["n_a", ACTION_NODE]
    assert set(g.parents(ACTION_NODE)) == {"betting_history", "opponent_bet_rate_by_card", "n_a"}


def test_update_stats_fraction():
    assert UpdateStats().new_node_fraction is None
    s = UpdateStats(new_nodes=["a"], confirmed_nodes=["b", "c", "d"])
    assert s.new_node_fraction == 0.25
    assert json.dumps(s.to_dict())


def test_snapshot_roundtrip_and_prompt_text():
    g = make_graph()
    merge(g, [["opponent_bet_rate_by_card", STRENGTH, "action"]])
    merge(g, [["opponent_bet_rate_by_card", STRENGTH, "action"]])
    data = json.loads(json.dumps(g.to_dict()))
    g2 = BeliefGraph.from_dict(data)
    assert g2.snapshot() == g.snapshot()
    assert g2.node_counts == g.node_counts and g2.edge_counts == g.edge_counts
    text = g.to_prompt_text()
    assert f"- {STRENGTH} (confirmed 2x): desc of {STRENGTH}" in text
    assert f"- {STRENGTH} -> action (seen 2x)" in text
    assert "- betting_history -> action (prior)" in text
    assert "no latent factors" in make_graph().to_prompt_text()


@pytest.mark.parametrize(
    "raw, expected",
    [("Estimated Card-Strength", "estimated_card_strength"), ("'action'", "action"), ("  x__y ", "x_y")],
)
def test_normalize_node_name(raw, expected):
    assert normalize_node_name(raw) == expected
