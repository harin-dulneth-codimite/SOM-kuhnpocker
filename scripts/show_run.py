"""Print a run log (written by ``run_som.py --out``) as a readable,
hand-by-hand story: what happened, what the agent was told and chose, which
opponent predictions were right, and what the belief graph learned.

    python scripts/show_run.py results/smoke.json
    python scripts/show_run.py results/smoke.json --full    # whole reflections + LLM responses

Output is plain ASCII so it prints in any Windows console.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from som_kuhn.belief_graph import normalize_node_name  # noqa: E402
from som_kuhn.kuhn import CARD_NAMES, is_showdown  # noqa: E402

ACTION = {"p": "PASS", "b": "BET"}


def _clip(text: str, limit: Optional[int]) -> str:
    text = " ".join(str(text).split())
    if limit is None or len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _move_word(action: str, history_before: str) -> str:
    """PASS/BET plus its meaning in context (check/fold, bet/call)."""
    facing = history_before.endswith("b")
    if action == "PASS":
        return "PASS (fold)" if facing else "PASS (check)"
    return "BET (call)" if facing else "BET (bet)"


def _told(predictions: Dict[str, str]) -> str:
    if not predictions:
        return "no prediction (its move ends the hand)"
    return "; ".join(f"if {a} -> opp {p}" for a, p in predictions.items())


def _rate(k: int, n: int) -> str:
    return f"{k}/{n} ({k / n:.0%})" if n else "no data"


def _absorbed(entry: Dict[str, Any], obs_vars: List[str]) -> List[Tuple[str, Optional[str]]]:
    """Proposed latent (intermediate) nodes that produced no node at all, i.e.
    were matched into an observation variable. Returns (proposed, target)."""
    resolved = set(entry.get("new_nodes", [])) | set(entry.get("confirmed_nodes", []))
    starts, proposed = set(), []
    for chain in entry.get("chains", []):
        names = [normalize_node_name(x) for x in chain if isinstance(x, str)]
        if len(names) < 3:
            continue
        starts.add(names[0])
        proposed += [n for n in names[1:-1] if n not in obs_vars and n != "action"]
    missing = len(proposed) - len(resolved)
    if missing <= 0:
        return []
    edges = entry.get("new_edges", []) + entry.get("confirmed_edges", [])
    targets = [p for p, _ in edges if p in obs_vars and p not in starts]
    unresolved = [n for n in proposed if n not in resolved][:missing]
    return [(n, targets[i] if i < len(targets) else None) for i, n in enumerate(unresolved)]


def render(log: Dict[str, Any], full: bool = False, reflection_chars: int = 400) -> str:
    out: List[str] = []
    w = out.append
    args, agent, usage = log.get("args", {}), log["agent"], log.get("usage", {})
    hands = log["hands"]
    obs_vars = agent["graph"]["observation_vars"]
    refl_limit = None if full else reflection_chars

    decisions = {(d["episode"], d["hand"], d["history"]): d for d in agent["decision_log"]}
    predictions = {(p["episode"], p["hand"], p["history"]): p for p in agent["prediction_log"]}
    updates = defaultdict(list)
    for u in agent["graph_update_log"]:
        updates[u["episode"]].append(u)

    # ------------------------------------------------------------- header
    w("=" * 78)
    w(f"RUN  model={args.get('model', '?')}  seed={args.get('seed', '?')}  "
      f"position={args.get('position', '?')}  max_tokens={args.get('max_tokens', '?')}")
    w(f"     opponents per episode: {args.get('opponents', '?')}  |  hands per episode: {args.get('hands', '?')}")
    total = sum(h["agent_payoff"] for h in hands)
    n_pred = len(agent["prediction_log"])
    n_ok = sum(1 for p in agent["prediction_log"] if p["correct"])
    w(f"RESULT  {len(hands)} hands, agent net chips {total:+d}  |  "
      f"opponent predictions correct {n_ok}/{n_pred}")
    calls = usage.get("calls", 0)
    tokens = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
    per_hand = f", ~{tokens // len(hands)} per hand" if hands else ""
    w(f"LLM     {calls} calls, {tokens} tokens{per_hand}, "
      f"{usage.get('truncated', 0)} hit max_tokens, {usage.get('failures', 0)} connection failures")
    n_forced = sum(1 for d in agent["decision_log"] if d.get("forced"))
    n_fallback = sum(1 for d in agent["decision_log"] if d.get("fallback"))
    w(f"DECIDE  {len(agent['decision_log'])} decisions: {n_forced} forced (first answer cut off), "
      f"{n_fallback} fallback-to-PASS  |  parse failures: {agent.get('parse_failures') or 'none'}")
    w("=" * 78)

    # ----------------------------------------------------------- episodes
    episodes: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for h in hands:
        episodes[h["episode_index"]].append(h)

    for ep in sorted(episodes):
        ep_hands = episodes[ep]
        w("")
        w(f"EPISODE {ep}  vs {ep_hands[0]['opponent']}")
        for h in ep_hands:
            me = h["agent_player"]
            cards, hist = h["cards"], h["history"]
            sd = "showdown" if is_showdown(hist) else "no showdown (someone folded)"
            w(f"  Hand {h['hand_index']}: agent = P{me} holding {CARD_NAMES[cards[me]]}, "
              f"opponent = P{1 - me} holding {CARD_NAMES[cards[1 - me]]}")
            for i, ch in enumerate(hist):
                before, act = hist[:i], ACTION[ch]
                key = (ep, h["hand_index"], before)
                if i % 2 == me:
                    d = decisions.get(key, {})
                    tag = ""
                    if d.get("fallback"):
                        tag = "  [FALLBACK: no readable answer, defaulted to PASS]"
                    elif d.get("forced"):
                        tag = f"  [forced: first answer cut off at {len(d['responses'][0])} chars]"
                    w(f"    {i + 1}. Agent    {_move_word(act, before):12s}  told: {_told(d.get('predictions', {}))}{tag}")
                    if full:
                        for r_i, r in enumerate(d.get("responses", []), 1):
                            w(f"         response {r_i}: {_clip(r, None)}")
                else:
                    p = predictions.get(key)
                    if p is None or p["predicted"] is None:
                        verdict = "(no prediction)"
                    else:
                        verdict = f"predicted {p['predicted']:4s}  {'OK' if p['correct'] else 'WRONG'}"
                    w(f"    {i + 1}. Opponent {_move_word(act, before):12s}  {verdict}")
            w(f"    => agent {h['agent_payoff']:+d} chips   [{hist}, {sd}]")

        net = sum(h["agent_payoff"] for h in ep_hands)
        ep_preds = [p for p in agent["prediction_log"] if p["episode"] == ep]
        w(f"  Episode {ep} total: {net:+d} chips, predictions "
          f"{sum(p['correct'] for p in ep_preds)}/{len(ep_preds)} correct")

        if updates.get(ep):
            w(f"  Learning at end of episode {ep}:")
        for u in updates.get(ep, []):
            w(f"    from hand {u['hand']}:")
            w(f"      reflection: {_clip(u['reflection'], refl_limit) or '(empty)'}")
            chains = [" -> ".join(c) for c in u.get("chains", [])]
            w(f"      chain(s):   {'; '.join(chains) or '(none extracted)'}")
            changes = (
                [f"NEW node {n}" for n in u.get("new_nodes", [])]
                + [f"confirmed node {n}" for n in u.get("confirmed_nodes", [])]
                + [f"NEW edge {a}->{b}" for a, b in u.get("new_edges", [])]
                + [f"confirmed edge {a}->{b}" for a, b in u.get("confirmed_edges", [])]
            )
            w(f"      graph:      {', '.join(changes) or 'no change'}")
            for r in u.get("rejected_chains", []):
                w(f"      rejected:   {r.get('chain')} ({r.get('reason')})")
            for proposed, target in _absorbed(u, obs_vars):
                into = f"observation '{target}'" if target else "an observation variable"
                w(f"      NOTE:       latent node '{proposed}' was matched into {into}, so no node was created")
            nnf = u.get("new_node_fraction")
            w(f"      change signal (new_node_fraction): "
              f"{'n/a (no latent node in this update)' if nnf is None else f'{nnf:.2f}'}")

    # ------------------------------------------------------- final state
    snap = agent["graph"]["snapshot"]
    w("")
    w("=" * 78)
    w("FINAL BELIEF GRAPH")
    latent = [n for n in snap["nodes"] if n["kind"] == "intermediate"]
    if latent:
        for n in latent:
            w(f"  latent node {n['name']} (confirmed {n['count']}x): {n['description']}")
    else:
        w("  latent nodes: none")
    for e in snap["edges"]:
        seen = "prior, never confirmed" if e["count"] == 0 else f"seen {e['count']}x"
        w(f"  edge {e['parent']} -> {e['child']} ({seen})")

    st = agent["opponent_stats"]
    w("WHAT THE AGENT KNOWS ABOUT THE OPPONENT (all episodes pooled)")
    w(f"  bets when acting first: {_rate(st['open_bets'], st['open_decisions'])}   "
      f"calls when facing a bet: {_rate(st['facing_calls'], st['facing_decisions'])}")
    for card, v in st["by_card"].items():
        if v["open"][1] or v["facing"][1]:
            w(f"  with {card:5s} (from showdowns): bet {_rate(*v['open'])}, call {_rate(*v['facing'])}")
    w(f"  showdowns seen: {len(st['showdowns'])}   |   example pool: {len(agent['example_pool'])} correct predictions stored")
    w("=" * 78)
    return "\n".join(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", nargs="?", default="results/smoke.json")
    p.add_argument("--full", action="store_true", help="print whole reflections and raw LLM responses")
    p.add_argument("--reflection-chars", type=int, default=400)
    args = p.parse_args()
    with open(args.log, encoding="utf-8") as f:
        log = json.load(f)
    text = render(log, full=args.full, reflection_chars=args.reflection_chars)
    sys.stdout.write(to_ascii(text) + "\n")


_ASCII = str.maketrans({"\u2192": "->", "\u2014": "--", "\u2013": "-", "\u2018": "'", "\u2019": "'",
                        "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u2265": ">=", "\u2264": "<="})


def to_ascii(text: str) -> str:
    """LLM text often has arrows and smart quotes; Windows consoles may not."""
    return text.translate(_ASCII).encode("ascii", "replace").decode("ascii")


if __name__ == "__main__":
    main()
