"""scripts/show_run.py renders a run log written the same way run_som.py does."""
import importlib.util
import json
import re
from pathlib import Path

from conftest import CountingEmbedder, FakeLLM

from som_kuhn.agent import SOMConfig, SOMKuhnAgent
from som_kuhn.opponents import AGGRESSIVE, CONSERVATIVE
from som_kuhn.runner import play_meta_episode

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "show_run.py"
_spec = importlib.util.spec_from_file_location("show_run", _PATH)
show_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(show_run)


def make_log(llm, hands=3, **cfg):
    agent = SOMKuhnAgent(llm, SOMConfig(**cfg), embedder=CountingEmbedder())
    records = play_meta_episode(agent, [CONSERVATIVE, AGGRESSIVE], hands, seed=3)
    log = {
        "args": {"model": "fake", "opponents": "conservative,aggressive", "hands": hands, "seed": 3},
        "hands": [r.to_dict() for r in records],
        "agent": agent.to_dict(),
        "usage": {"calls": 10, "failures": 0, "prompt_tokens": 600, "completion_tokens": 0, "truncated": 0},
    }
    return json.loads(json.dumps(log)), records, agent  # same JSON round trip as the real log


def test_render_tells_every_hand_and_matches_ground_truth():
    log, records, agent = make_log(FakeLLM())
    text = show_run.render(log)
    assert "EPISODE 0  vs conservative" in text and "EPISODE 1  vs aggressive" in text
    assert text.count("  Hand ") == len(records)
    assert f"agent net chips {sum(r.agent_payoff for r in records):+d}" in text
    # one line per move in every hand
    agent_lines = len(re.findall(r"^\s+\d+\. Agent ", text, re.MULTILINE))
    opp_lines = len(re.findall(r"^\s+\d+\. Opponent ", text, re.MULTILINE))
    assert agent_lines == len(agent.decision_log)
    assert opp_lines == len(agent.prediction_log)
    n_ok = sum(p["correct"] for p in agent.prediction_log)
    assert f"opponent predictions correct {n_ok}/{len(agent.prediction_log)}" in text


def test_render_shows_new_latent_node_and_change_signal():
    log, _, _ = make_log(FakeLLM())  # fake matcher says "no match" -> new latent node
    text = show_run.render(log)
    assert "NEW node estimated_opponent_card_strength" in text
    assert "change signal (new_node_fraction): 1.00" in text
    assert "latent node estimated_opponent_card_strength (confirmed" in text
    assert "was matched into" not in text


def test_render_flags_latent_node_absorbed_into_observation():
    """The smoke-run failure: the matcher maps the proposed latent node onto an
    observation variable, so no node is created and the signal is n/a."""
    llm = FakeLLM(match=json.dumps({"match": "opponent_card_at_showdown"}))
    log, _, _ = make_log(llm, matcher="single")  # two-step cannot produce this failure
    text = show_run.render(log)
    assert ("latent node 'estimated_opponent_card_strength' was matched into "
            "observation 'opponent_card_at_showdown'") in text
    assert "n/a (no latent node in this update)" in text
    assert "latent nodes: none" in text


def test_forced_and_fallback_decisions_are_labelled():
    responses = iter(["long reasoning cut off", "<action>BET</action>"] + ["no tags"] * 100)
    log, _, _ = make_log(FakeLLM(decision=lambda m: next(responses)), hands=2)
    text = show_run.render(log)
    assert "[forced: first answer cut off at 22 chars]" in text
    assert "[FALLBACK: no readable answer, defaulted to PASS]" in text


def test_to_ascii_keeps_llm_punctuation_readable():
    assert show_run.to_ascii("a \u2192 b \u2014 it\u2019s") == "a -> b -- it's"
