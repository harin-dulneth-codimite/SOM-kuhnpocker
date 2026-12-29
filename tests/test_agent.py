import json
import random

import pytest
from conftest import CountingEmbedder, FakeLLM, node_of

from som_kuhn.agent import SOMConfig, SOMKuhnAgent, normalize_action_value
from som_kuhn.interface import AgentView
from som_kuhn.kuhn import BET, JACK, KING, PASS, QUEEN, KuhnState
from som_kuhn.observations import ACTION_NODE
from som_kuhn.opponents import AGGRESSIVE, CONSERVATIVE, ParametricOpponent
from som_kuhn.runner import play_hand, play_meta_episode
from som_kuhn.prompts import FORCE_ACTION_PROMPT

STRENGTH = "estimated_opponent_card_strength"


def make_agent(llm=None, **cfg):
    llm = llm or FakeLLM()
    return SOMKuhnAgent(llm, SOMConfig(**cfg), embedder=CountingEmbedder()), llm


def run_hand(agent, opponent, cards, agent_player=0, e=0, h=0):
    rng = random.Random(0)
    return play_hand(agent, opponent, agent_player, rng, rng, e, h, state=KuhnState(cards))


def infer_value(action_value="BET", other="strong"):
    def handler(messages):
        node = node_of(messages)
        value = action_value if node == ACTION_NODE else other
        return json.dumps({"value": value, "reasoning": f"because {node}"})

    return handler


# ------------------------------------------------------------------ prediction
def test_first_player_predicts_response_to_both_actions():
    agent, llm = make_agent()
    view = AgentView(0, KING, "")
    agent.start_episode(0)
    agent.start_hand(view)
    assert agent.act(view) == PASS  # fake decision
    assert set(agent._pending) == {"p", "b"}
    infer = llm.prompts("infer")
    assert len(infer) == 2
    assert any("not facing a bet, so BET means bet" in p for p in infer)
    assert any("facing a bet, so BET means call" in p for p in infer)
    assert all('"my_card": "King"' in p for p in infer)  # private info, SOM-style
    decision = llm.prompts("decision")[0]
    assert "- If you PASS, the opponent is predicted to BET (bet)." in decision
    assert "- If you BET, the opponent is predicted to BET (call)." in decision
    assert "Your Card: King | Actions: No actions yet" in decision


def test_no_prediction_when_every_agent_action_ends_the_hand():
    agent, llm = make_agent()
    view = AgentView(1, QUEEN, "b")
    agent.act(view)
    assert llm.count("infer") == 0
    assert "no opponent response to predict" in llm.prompts("decision")[0]


def test_opening_move_is_predicted_once_and_can_be_disabled():
    agent, llm = make_agent()
    view = AgentView(1, JACK, "")
    agent.on_opponent_turn(view)
    agent.on_opponent_turn(view)
    assert llm.count("infer") == 1 and "" in agent._pending
    agent, llm = make_agent(predict_opening_moves=False)
    agent.on_opponent_turn(view)
    assert llm.count("infer") == 0


def test_topological_traversal_passes_inferred_values_downstream():
    agent, llm = make_agent()
    agent.graph.merge_chains(
        [["opponent_bet_rate_by_card", STRENGTH, "action"]], lambda n, c: None, lambda n, c: "d"
    )
    pred = agent._predict("b", AgentView(0, KING, ""))
    assert [s.node for s in pred.trajectory] == [STRENGTH, ACTION_NODE]
    assert pred.trajectory[1].parent_values[STRENGTH] == "strong"
    assert set(pred.trajectory[0].parent_values) == {"opponent_bet_rate_by_card"}
    assert pred.action == "BET"
    assert [node_of(m) for k, m in llm.calls if k == "infer"] == [STRENGTH, ACTION_NODE]


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("BET", "BET"),
        (" pass ", "PASS"),
        ("call", "BET"),
        ("Fold", "PASS"),
        ("check", "PASS"),
        ("bet or fold", "UNKNOWN"),
        (None, "UNKNOWN"),
        ("maybe", "UNKNOWN"),
    ],
)
def test_normalize_action_value(raw, expected):
    assert normalize_action_value(raw) == expected


# ------------------------------------------------------------- logging/update
def test_correct_prediction_is_logged_and_added_to_example_pool():
    agent, llm = make_agent(update_granularity="hand")
    agent.start_episode(0)
    # Agent P0 (Queen) checks; aggressive opponent (King) bets; agent folds.
    record = run_hand(agent, AGGRESSIVE, (QUEEN, KING))
    assert record.history == "pbp"
    assert agent.prediction_log == [
        {"episode": 0, "hand": 0, "history": "p", "predicted": "BET", "actual": "BET", "correct": True}
    ]
    assert agent.prediction_error() == 0.0
    assert len(agent.pool) == 1 and agent.pool.examples[0].node == ACTION_NODE
    assert agent.hand_log[0].opponent_card is None  # folded: card stays hidden
    assert "Opponent's card: not revealed" in llm.prompts("reflect")[0]


def test_wrong_prediction_adds_no_example_but_still_reflects():
    agent, llm = make_agent(FakeLLM(infer=infer_value("PASS")), update_granularity="hand")
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING))
    assert agent.prediction_log[0]["correct"] is False
    assert agent.prediction_error() == 1.0
    assert len(agent.pool) == 0
    assert llm.count("reflect") == 1


def test_graph_grows_from_reflections_and_is_snapshotted():
    agent, llm = make_agent(update_granularity="hand")
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING), h=0)
    assert agent.graph.node_counts == {STRENGTH: 1}
    assert agent.graph_update_log[0]["new_nodes"] == [STRENGTH]
    assert agent.graph_update_log[0]["new_node_fraction"] == 1.0
    run_hand(agent, CONSERVATIVE, (KING, QUEEN), h=1)
    assert agent.graph.node_counts == {STRENGTH: 2}
    assert agent.graph_update_log[1]["confirmed_nodes"] == [STRENGTH]
    assert llm.count("describe") == 1  # only for the new node
    assert [s["hand"] for s in agent.graph_snapshots] == [0, 1]
    # The second hand went to showdown: the reflection sees the revealed card.
    assert "Opponent's card: Queen" in llm.prompts("reflect")[1]


def test_episode_granularity_defers_updates_to_end_of_episode():
    agent, llm = make_agent()  # default: "episode"
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING), h=0)
    run_hand(agent, AGGRESSIVE, (JACK, QUEEN), h=1)
    assert llm.count("reflect") == 0 and len(agent.pool) == 0
    agent.end_episode()
    assert llm.count("reflect") == 2
    assert len(agent.graph_snapshots) == 1
    agent.end_episode()  # nothing pending: no extra work
    assert llm.count("reflect") == 2 and len(agent.graph_snapshots) == 1


def test_build_graph_false_freezes_graph_but_keeps_examples():
    agent, llm = make_agent(build_graph=False, update_granularity="hand")
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING))
    assert llm.count("reflect") == llm.count("extract") == 0
    assert agent.graph.intermediate_nodes == [] and len(agent.pool) == 1


def test_retrieved_examples_reach_the_prompt_and_ablation_removes_them():
    agent, llm = make_agent(update_granularity="hand")
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING), h=0)  # 2 action inferences, 1 correct -> pool
    run_hand(agent, AGGRESSIVE, (QUEEN, JACK), h=1)
    action_prompts = [m[-1]["content"] for k, m in llm.calls if k == "infer" and node_of(m) == ACTION_NODE]
    assert len(action_prompts) == 4
    assert all("similar examples for guidance: []" in p for p in action_prompts[:2])
    assert all("fake reasoning for action" in p for p in action_prompts[2:])

    agent, llm = make_agent(use_retrieval=False, update_granularity="hand")
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING), h=0)
    run_hand(agent, AGGRESSIVE, (QUEEN, JACK), h=1)
    assert len(agent.pool) > 0 and agent.pool.embedder.texts == []
    assert all("similar examples for guidance: []" in p for p in llm.prompts("infer"))


def test_no_pruning_ablation_keeps_all_nodes():
    names = iter(["factor_a", "factor_b", "factor_c"])

    def extract(_):
        return json.dumps({"chains": [["betting_history", next(names), "action"]]})

    agent, _ = make_agent(FakeLLM(extract=extract), K=1, use_pruning=False, update_granularity="hand")
    agent.start_episode(0)
    for h, cards in enumerate([(QUEEN, KING), (KING, JACK), (JACK, QUEEN)]):
        run_hand(agent, AGGRESSIVE, cards, h=h)
    assert agent.graph.intermediate_nodes == ["factor_a", "factor_b", "factor_c"]


# --------------------------------------------------------------- robustness
def test_decision_retry_then_fallback_to_pass():
    responses = iter(["I will bet.", "<action>BET</action>"])
    agent, _ = make_agent(FakeLLM(decision=lambda m: next(responses)))
    assert agent.act(AgentView(1, KING, "b")) == BET
    assert agent.parse_failures["decision"] == 1 and agent.decision_log[-1]["fallback"] is False

    assert agent.decision_log[-1]["forced"] is True

    agent, _ = make_agent(FakeLLM(decision="no tags at all"), decision_attempts=3)
    assert agent.act(AgentView(1, KING, "b")) == PASS
    assert agent.parse_failures["decision"] == 3
    log = agent.decision_log[-1]
    assert log["fallback"] is True and len(log["responses"]) == 3 and log["action"] == "PASS"


def test_truncated_decision_is_forced_with_reasoning_kept():
    """The Ollama smoke-run failure: long step-by-step reasoning cut off at
    max_tokens with no <action> tag. The retry keeps that reasoning and asks
    only for the final action, leaving the MAGE prompt itself untouched."""
    truncated = "Let's reason step-by-step... the opponent probably holds"
    responses = iter([truncated, "<action>BET</action>"])
    llm = FakeLLM(decision=lambda m: next(responses))
    agent, _ = make_agent(llm)
    assert agent.act(AgentView(1, KING, "b")) == BET

    first, second = [m for key, m in llm.calls if key == "decision"]
    assert len(first) == 1 and first[0]["role"] == "user"
    assert second[0] == first[0]  # original MAGE prompt unchanged
    assert second[1] == {"role": "assistant", "content": truncated}
    assert second[2] == {"role": "user", "content": FORCE_ACTION_PROMPT}
    log = agent.decision_log[-1]
    assert (log["forced"], log["fallback"], log["responses"]) == (True, False, [truncated, "<action>BET</action>"])


def test_empty_decision_response_is_resampled_not_forced():
    responses = iter(["", "<action>BET</action>"])
    llm = FakeLLM(decision=lambda m: next(responses))
    agent, _ = make_agent(llm)
    assert agent.act(AgentView(1, KING, "b")) == BET
    second = [m for key, m in llm.calls if key == "decision"][1]
    assert len(second) == 1  # nothing to continue from, so plain resample
    assert agent.decision_log[-1]["forced"] is False


def test_unparseable_inference_gives_unknown_counted_as_wrong():
    agent, llm = make_agent(FakeLLM(infer="not json"), update_granularity="hand")
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING))
    assert agent.parse_failures["node_inference"] == 2  # both branches failed
    assert llm.count("infer") == 2 * 2  # json_retries per prediction
    assert agent.prediction_log[0]["predicted"] == "UNKNOWN"
    assert agent.prediction_log[0]["correct"] is False
    assert "act unpredictably" in llm.prompts("decision")[0]


def test_malformed_chain_output_is_counted_not_fatal():
    agent, _ = make_agent(FakeLLM(extract='{"chains": "nope"}'), update_granularity="hand")
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING))
    assert agent.parse_failures["chain_extraction"] == 1
    assert agent.graph.intermediate_nodes == []


def test_match_output_outside_candidates_is_ignored():
    agent, _ = make_agent(FakeLLM(match='{"match": "invented_node"}'), matcher="single")
    assert agent._match_node("x", {"betting_history": "d"}) is None
    agent, _ = make_agent(FakeLLM(match='{"match": "Betting History"}'), matcher="single")
    assert agent._match_node("x", {"betting_history": "d"}) == "betting_history"


@pytest.mark.parametrize(
    "mode, has_predictions, has_graph",
    [("predictions", True, False), ("graph", False, True), ("both", True, True)],
)
def test_context_modes(mode, has_predictions, has_graph):
    agent, llm = make_agent(context_mode=mode)
    agent.act(AgentView(0, KING, ""))
    prompt = llm.prompts("decision")[0]
    assert ("predicted to" in prompt) == has_predictions
    assert ("Causal factors behind the opponent's action" in prompt) == has_graph


def test_config_validation():
    for bad in ({"update_granularity": "round"}, {"context_mode": "text"}, {"M": -1}, {"decision_attempts": 0}):
        with pytest.raises(ValueError):
            SOMConfig(**bad)


# -------------------------------------------------------------- integration
class SpyAgent(SOMKuhnAgent):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.seen = []

    def _observation(self, history, view):
        obs = super()._observation(history, view)
        self.seen.append((view.episode_index, view.hand_index, obs))
        return obs


def test_meta_episode_end_to_end_without_information_leakage():
    llm = FakeLLM()
    agent = SpyAgent(llm, SOMConfig(update_granularity="hand"), embedder=CountingEmbedder())
    mixed = ParametricOpponent("mixed", (0.5, 0.5, 1.0), (0.0, 0.5, 1.0))
    records = play_meta_episode(agent, [CONSERVATIVE, mixed, AGGRESSIVE], hands_per_episode=4, seed=7)

    n_opp_decisions = sum(len(r.history[1 - r.agent_player :: 2]) for r in records)
    assert len(agent.prediction_log) == n_opp_decisions
    assert all(p["predicted"] is not None for p in agent.prediction_log)
    assert len(agent.decision_log) == sum(len(r.history[r.agent_player :: 2]) for r in records)
    assert len(agent.graph_snapshots) == len(records)

    showdown_records = [r for r in records if r.history in ("pp", "bb", "pbb")]
    assert len(agent.stats.showdowns) == len(showdown_records) > 0
    assert agent.stats.open_decisions + agent.stats.facing_decisions == n_opp_decisions

    checked = 0
    for e, h, obs in agent.seen:
        showdowns = obs["opponent_card_at_showdown"]
        if isinstance(showdowns, list):
            assert all((s["episode"], s["hand"]) < (e, h) for s in showdowns)
            checked += 1
        assert obs["episode_outcome"]["hands_played_this_episode"] == h
    assert checked > 0  # the leakage check is not vacuous

    blob = json.dumps(agent.to_dict())
    assert '"prediction_error"' in blob


def test_matching_uses_its_own_client_with_grouped_candidates():
    """Matching goes to ``match_llm`` (run_som.py passes a temperature-0
    client); the prompt separates observations from hidden factors."""
    main = FakeLLM()
    matcher = FakeLLM(match='{"match": null}')
    agent = SOMKuhnAgent(main, SOMConfig(update_granularity="hand", matcher="single"),
                         embedder=CountingEmbedder(), match_llm=matcher)
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING))  # default chain proposes estimated_opponent_card_strength
    assert main.count("match") == 0 and matcher.count("match") == 1
    prompt = matcher.prompts("match")[0]
    obs_line = next(l for l in prompt.splitlines() if l.startswith("1. Observation variables"))
    assert "opponent_card_at_showdown" in obs_line
    assert "2. Hidden factors: unobserved properties of the opponent that were inferred earlier. (none)" in prompt
    assert agent.graph.intermediate_nodes == ["estimated_opponent_card_strength"]


def test_match_llm_defaults_to_main_llm_and_matcher_to_two_step():
    agent, llm = make_agent(FakeLLM(kind='{"kind": "measured"}', match='{"match": "betting_history"}'))
    assert agent.match_llm is llm and agent.config.matcher == "two_step"
    assert agent._match_node("x", {"betting_history": "d"}) == "betting_history"
    assert (llm.count("kind"), llm.count("match")) == (1, 1)


def test_two_step_matcher_classifies_then_matches_within_kind():
    """Fresh graph: the proposed node is classified hidden and there are no
    hidden factors yet, so it becomes a node without a match call. Next update:
    the paraphrase is matched against the hidden factor only."""
    responses = iter([
        {"chains": [["opponent_bet_rate_by_card", "estimated_opponent_card_strength", "action"]]},
        {"chains": [["opponent_bet_rate_by_card", "opponent_card_strength", "action"]]},
    ])
    matcher = FakeLLM(kind='{"kind": "hidden"}', match='{"match": "estimated_opponent_card_strength"}')
    main = FakeLLM(extract=lambda m: json.dumps(next(responses)))
    agent = SOMKuhnAgent(main, SOMConfig(update_granularity="hand", matcher="two_step"),
                         embedder=CountingEmbedder(), match_llm=matcher)
    agent.start_episode(0)
    run_hand(agent, AGGRESSIVE, (QUEEN, KING))
    assert (matcher.count("kind"), matcher.count("match")) == (1, 0)
    assert agent.graph.intermediate_nodes == ["estimated_opponent_card_strength"]

    run_hand(agent, AGGRESSIVE, (QUEEN, KING), h=1)
    assert (matcher.count("kind"), matcher.count("match")) == (2, 1)
    match_prompt = matcher.prompts("match")[0]
    assert "estimated_opponent_card_strength" in match_prompt and "opponent_card_at_showdown" not in match_prompt
    assert agent.graph.node_counts["estimated_opponent_card_strength"] == 2  # confirmed, not duplicated


def test_matcher_option_is_validated():
    with pytest.raises(ValueError):
        SOMConfig(matcher="three_step")
