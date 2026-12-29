"""Score the node matcher on labelled cases, comparing the old SOM prompt with
the current one. It runs the agent's own ``match_node`` code path.

    python scripts/eval_matcher.py --model qwen3:4b-instruct-2507-q4_K_M \
        --base-url http://localhost:11434/v1 --out results/matcher_eval.json

Each case is a proposed node name, the existing graph it is matched against,
and the correct answer. There are three kinds of case:

* reworded observation -> should match that observation variable
* same hidden factor   -> should match the existing hidden factor
* new hidden factor    -> should match nothing (null)

The error that matters most is "absorbed": a hidden factor matched into an
observation variable, so no latent node is created and the Phase A change
signal disappears (the 2026-12-23 smoke-run failure). Case names avoid the
exact examples used inside the prompt, so the score is not inflated by them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from som_kuhn.agent import match_node  # noqa: E402
from som_kuhn.observations import NODE_DESCRIPTIONS, OBSERVATION_VARS  # noqa: E402
from som_kuhn.prompts import _dumps, match_inquiry  # noqa: E402

# ------------------------------------------------------------------ graphs
FRESH = {n: NODE_DESCRIPTIONS[n] for n in OBSERVATION_VARS}  # no hidden factors yet
MATURE = {
    **FRESH,
    "opponent_hand_strength": "The opponent's likely current card strength (weak, medium or strong).",
    "bluffing_tendency": "How often the opponent bets with a weak card that would lose at showdown.",
}
GRAPHS = {"fresh": FRESH, "mature": MATURE}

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


PROMPTS = {"old": legacy_match_inquiry, "new": match_inquiry}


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


def evaluate(llm, prompt: str, repeats: int = 1, cases: Sequence[tuple] = CASES) -> Dict[str, Any]:
    rows = []
    for name, graph, expected, kind in cases:
        for r in range(repeats):
            got, parsed = match_node(llm, name, GRAPHS[graph], OBSERVATION_VARS, inquiry_fn=PROMPTS[prompt])
            rows.append({
                "node": name, "graph": graph, "kind": kind, "expected": expected, "got": got,
                "parsed": parsed, "repeat": r, "outcome": classify(expected, got, kind),
            })
    by_kind: Dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        by_kind[row["kind"]][row["outcome"]] += 1
    correct = sum(r["outcome"] == "correct" for r in rows)
    return {
        "prompt": prompt,
        "accuracy": correct / len(rows) if rows else None,
        "absorbed": sum(r["outcome"] == "absorbed" for r in rows),
        "parse_failures": sum(not r["parsed"] for r in rows),
        "by_kind": {k: dict(v) for k, v in by_kind.items()},
        "rows": rows,
    }


def report(result: Dict[str, Any]) -> str:
    lines = [f"PROMPT {result['prompt']!r}: {result['accuracy']:.0%} correct, "
             f"{result['absorbed']} absorbed into an observation, {result['parse_failures']} unparseable"]
    for kind in (REWORDED, SAME_HIDDEN, NEW_HIDDEN):
        counts = result["by_kind"].get(kind, {})
        total = sum(counts.values())
        if total:
            lines.append(f"  {kind:22s} {counts.get('correct', 0)}/{total} correct   {dict(counts)}")
    for row in result["rows"]:
        if row["outcome"] != "correct":
            lines.append(f"    x {row['node']} [{row['graph']}] expected {row['expected']}, "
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
    p.add_argument("--prompts", default="old,new")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    llm = OpenAICompatibleClient(args.model, base_url=args.base_url, api_key=args.api_key,
                                 temperature=args.temperature, max_tokens=200)
    results = []
    for prompt in args.prompts.split(","):
        result = evaluate(llm, prompt.strip(), args.repeats)
        results.append(result)
        print(report(result))
        print()
    print(f"{len(CASES)} cases x {args.repeats} repeat(s), temperature {args.temperature}, "
          f"{llm.usage.calls} LLM calls")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2)
        print(f"written to {args.out}")


if __name__ == "__main__":
    main()
