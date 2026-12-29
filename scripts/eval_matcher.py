"""Score the node matcher on labelled cases with three methods, through the
agent's own matching code:

* old      - SOM's original prompt (all existing nodes in one list)
* new      - one prompt with observations and hidden factors in labelled groups
* two-step - step 1 classifies the node as measured or hidden, step 2 matches
             only within that group

    python scripts/eval_matcher.py --model qwen3:4b-instruct-2507-q4_K_M \
        --base-url http://localhost:11434/v1 --out results/matcher_eval2.json

Each case is a proposed node name, the existing graph it is matched against,
and the correct answer. There are three kinds of case:

* reworded observation -> should match that observation variable
* same hidden factor   -> should match the existing hidden factor
* new hidden factor    -> should match nothing (null)

Errors are grouped by their effect on the Phase A change signal:
over-merging (a new concept counted as confirmed, which hides a change; the
worst form is "absorbed" into an observation) and under-merging (a duplicate
node counted as new, which adds false alarms). Results are reported for the
dev cases (used when comparing the first two prompts) and for held-out cases
written before the two-step prompts. No case name is an example inside any
prompt (checked by tests/test_eval_matcher.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from som_kuhn.agent import match_node, match_node_two_step  # noqa: E402
from som_kuhn.observations import NODE_DESCRIPTIONS, OBSERVATION_VARS  # noqa: E402
from som_kuhn.prompts import _dumps  # noqa: E402

# ------------------------------------------------------------------ graphs
FRESH = {n: NODE_DESCRIPTIONS[n] for n in OBSERVATION_VARS}  # no hidden factors yet
MATURE = {
    **FRESH,
    "opponent_hand_strength": "The opponent's likely current card strength (weak, medium or strong).",
    "bluffing_tendency": "How often the opponent bets with a weak card that would lose at showdown.",
}
MATURE_B = {  # held-out graph: hidden factors that appear nowhere in the dev cases
    **FRESH,
    "opponent_trapping_tendency": "How often the opponent checks (passes) with a strong card to induce a bet.",
    "opponent_call_looseness": "How willing the opponent is to call a bet with a medium or weak card.",
}
GRAPHS = {"fresh": FRESH, "mature": MATURE, "mature_b": MATURE_B}

REWORDED, SAME_HIDDEN, NEW_HIDDEN = "reworded observation", "same hidden factor", "new hidden factor"

# (proposed name, graph, expected match or None, kind)
CASES: List[tuple] = [
    ("how_often_opponent_folds", "fresh", "opponent_fold_rate", REWORDED),
    ("fold_rate_facing_bet", "fresh", "opponent_fold_rate", REWORDED),
    ("opponent_fold_percentage", "mature", "opponent_fold_rate", REWORDED),
    ("opponent_opening_bet_frequency", "fresh", "opponent_open_bet_rate", REWORDED),
    ("bet_rate_when_not_facing_bet", "fresh", "opponent_open_bet_rate", REWORDED),
    ("betting_sequence", "fresh", "betting_history", REWORDED),
    ("actions_so_far_this_hand", "fresh", "betting_history", REWORDED),
    ("revealed_opponent_cards", "fresh", "opponent_card_at_showdown", REWORDED),
    ("showdown_revealed_cards", "mature", "opponent_card_at_showdown", REWORDED),
    ("per_card_bet_and_call_rates", "fresh", "opponent_bet_rate_by_card", REWORDED),
    ("opponent_betting_frequency_by_card", "fresh", "opponent_bet_rate_by_card", REWORDED),
    ("agent_chip_results", "fresh", "episode_outcome", REWORDED),
    ("my_private_card", "fresh", "my_card", REWORDED),
    ("estimated_opponent_card_strength", "mature", "opponent_hand_strength", SAME_HIDDEN),
    ("opponent_card_strength", "mature", "opponent_hand_strength", SAME_HIDDEN),
    ("probable_opponent_card", "mature", "opponent_hand_strength", SAME_HIDDEN),
    ("bluff_rate", "mature", "bluffing_tendency", SAME_HIDDEN),
    ("bluffing_propensity", "mature", "bluffing_tendency", SAME_HIDDEN),
    ("weak_hand_betting_tendency", "mature", "bluffing_tendency", SAME_HIDDEN),
    ("estimated_opponent_card_strength", "fresh", None, NEW_HIDDEN),  # the smoke-run failure
    ("opponent_hand_strength", "fresh", None, NEW_HIDDEN),
    ("probable_opponent_card", "fresh", None, NEW_HIDDEN),
    ("bluffing_tendency", "fresh", None, NEW_HIDDEN),
    ("risk_aversion", "fresh", None, NEW_HIDDEN),
    ("slowplay_tendency", "fresh", None, NEW_HIDDEN),
    ("call_threshold", "fresh", None, NEW_HIDDEN),
    ("perceived_agent_strength", "fresh", None, NEW_HIDDEN),
    ("tilt_after_losses", "fresh", None, NEW_HIDDEN),
    ("risk_aversion", "mature", None, NEW_HIDDEN),
    ("slowplay_tendency", "mature", None, NEW_HIDDEN),
    ("call_threshold", "mature", None, NEW_HIDDEN),
    ("perceived_agent_strength", "mature", None, NEW_HIDDEN),
]

# Held-out cases, written on 2026-12-30 BEFORE the two-step prompts existed and
# never used to tune any prompt. Report them separately from the dev CASES
# above (which the single-step prompt was compared on).
HELDOUT: List[tuple] = [
    ("cards_shown_at_showdown", "fresh", "opponent_card_at_showdown", REWORDED),
    ("frequency_opponent_bets_first", "fresh", "opponent_open_bet_rate", REWORDED),
    ("opponent_folding_rate_vs_bet", "mature_b", "opponent_fold_rate", REWORDED),
    ("bet_pass_sequence_current_hand", "fresh", "betting_history", REWORDED),
    ("chips_won_this_episode", "fresh", "episode_outcome", REWORDED),
    ("agent_hand_card", "mature_b", "my_card", REWORDED),
    ("showdown_bet_rates_per_card", "fresh", "opponent_bet_rate_by_card", REWORDED),
    ("slow_playing_frequency", "mature_b", "opponent_trapping_tendency", SAME_HIDDEN),
    ("sandbagging_tendency", "mature_b", "opponent_trapping_tendency", SAME_HIDDEN),
    ("loose_calling_tendency", "mature_b", "opponent_call_looseness", SAME_HIDDEN),
    ("willingness_to_call_light", "mature_b", "opponent_call_looseness", SAME_HIDDEN),
    ("opponent_card_quality", "mature", "opponent_hand_strength", SAME_HIDDEN),
    ("bluff_propensity_with_jack", "mature", "bluffing_tendency", SAME_HIDDEN),
    ("estimated_opponent_hand_strength", "fresh", None, NEW_HIDDEN),  # smoke-run failure, reworded
    ("opponent_learning_rate", "fresh", None, NEW_HIDDEN),
    ("opponent_patience", "fresh", None, NEW_HIDDEN),
    ("predictability", "fresh", None, NEW_HIDDEN),
    ("position_awareness", "fresh", None, NEW_HIDDEN),
    ("bluff_detection_skill", "mature", None, NEW_HIDDEN),  # not the same as bluffing_tendency
    ("opponent_hand_strength_estimate", "mature_b", None, NEW_HIDDEN),
    ("bluffing_tendency", "mature_b", None, NEW_HIDDEN),
    ("tilt_level", "mature_b", None, NEW_HIDDEN),
]
SPLITS = {"dev": CASES, "heldout": HELDOUT}


# ---------------------------------------------------------------- prompts
def legacy_match_inquiry(new_node: str, candidates: Dict[str, str], observation_vars: Sequence[str] = ()) -> str:
    """The matching prompt used before 2026-12-29 (SOM's, all nodes in one list)."""
    return f"""
Your task is to determine if the new node '{new_node}' is semantically equivalent to any existing node in the list.
- "Semantically equivalent" means the nodes represent the same concept in the game context, even if names differ slightly (e.g., 'card_strength' matches 'estimated_opponent_card_strength' if both mean the opponent's likely card).
- Existing nodes with descriptions: {_dumps(dict(candidates))}.
- If there's a match, output the exact name of the matching existing node.
- If no match, output null.

Examples:
- New: 'bluff_tendency', Existing: ['bluff_frequency' (desc: 'How often the opponent bets with a Jack')], Output: {{"match": "bluff_frequency"}}
- New: 'risk_aversion', Existing: ['estimated_opponent_card_strength' (desc: 'Opponent's likely card')], Output: {{"match": null}}

Output ONLY the JSON object: {{"match": "node_name"}} or {{"match": null}}. Use double quotes, no extra text.
"""


def _old(llm, name, candidates):
    return match_node(llm, name, candidates, OBSERVATION_VARS, inquiry_fn=legacy_match_inquiry)


def _single(llm, name, candidates):
    return match_node(llm, name, candidates, OBSERVATION_VARS)


def _two_step(llm, name, candidates):
    return match_node_two_step(llm, name, candidates, OBSERVATION_VARS)


# old = SOM's prompt; new = single labelled-groups prompt; two-step = kind, then match
METHODS = {"old": _old, "new": _single, "two-step": _two_step}


# ---------------------------------------------------------------- scoring
def classify(expected: Optional[str], got: Optional[str], kind: str) -> str:
    if got == expected:
        return "correct"
    if kind != REWORDED and got in OBSERVATION_VARS:
        return "absorbed"  # hidden factor merged into an observation
    if kind == REWORDED and got is None:
        return "missed rewording"
    if kind == SAME_HIDDEN and got is None:
        return "missed hidden match"
    return "wrong match"


def evaluate(llm, method: str, repeats: int = 1, splits: Optional[Dict[str, Sequence[tuple]]] = None) -> Dict[str, Any]:
    splits = SPLITS if splits is None else splits
    rows = []
    for split, cases in splits.items():
        for name, graph, expected, kind in cases:
            for r in range(repeats):
                got, parsed = METHODS[method](llm, name, GRAPHS[graph])
                rows.append({
                    "split": split, "node": name, "graph": graph, "kind": kind, "expected": expected,
                    "got": got, "parsed": parsed, "repeat": r, "outcome": classify(expected, got, kind),
                })
    return {"method": method, "splits": {split: _summary([r for r in rows if r["split"] == split])
                                         for split in splits}, "rows": rows}


def _summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_kind: Dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        by_kind[row["kind"]][row["outcome"]] += 1
    correct = sum(r["outcome"] == "correct" for r in rows)
    return {
        "n": len(rows),
        "accuracy": correct / len(rows) if rows else None,
        "absorbed": sum(r["outcome"] == "absorbed" for r in rows),
        "over_merged": sum(r["kind"] == NEW_HIDDEN and r["outcome"] != "correct" for r in rows),
        "under_merged": sum(r["outcome"] in ("missed rewording", "missed hidden match") for r in rows),
        "parse_failures": sum(not r["parsed"] for r in rows),
        "by_kind": {k: dict(v) for k, v in by_kind.items()},
    }


def report(result: Dict[str, Any]) -> str:
    lines = [f"METHOD {result['method']!r}"]
    for split, sm in result["splits"].items():
        lines.append(f"  [{split}] {sm['accuracy']:.0%} of {sm['n']} correct | absorbed into observation: "
                     f"{sm['absorbed']} | over-merged new concepts: {sm['over_merged']} | "
                     f"under-merged: {sm['under_merged']} | unparseable: {sm['parse_failures']}")
        for kind in (REWORDED, SAME_HIDDEN, NEW_HIDDEN):
            counts = sm["by_kind"].get(kind, {})
            total = sum(counts.values())
            if total:
                lines.append(f"      {kind:22s} {counts.get('correct', 0)}/{total}")
    for row in result["rows"]:
        if row["outcome"] != "correct":
            lines.append(f"    x [{row['split']}] {row['node']} [{row['graph']}] expected {row['expected']}, "
                         f"got {row['got']}  ({row['outcome']})")
    return "\n".join(lines)


def main() -> None:
    from som_kuhn.llm import OpenAICompatibleClient

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--repeats", type=int, default=1, help="runs per case (use >1 with temperature > 0)")
    p.add_argument("--methods", default="old,new,two-step", help=f"comma-separated, from {list(METHODS)}")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    llm = OpenAICompatibleClient(args.model, base_url=args.base_url, api_key=args.api_key,
                                 temperature=args.temperature, max_tokens=200)
    results = []
    for method in args.methods.split(","):
        result = evaluate(llm, method.strip(), args.repeats)
        results.append(result)
        print(report(result))
        print()
    print(f"{len(CASES)} dev + {len(HELDOUT)} held-out cases x {args.repeats} repeat(s), temperature {args.temperature}, "
          f"{llm.usage.calls} LLM calls")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2)
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
