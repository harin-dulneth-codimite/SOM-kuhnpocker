"""Run the SOM Kuhn Poker agent for one meta-episode against a local LLM.

Example (Qwen3 served by vLLM on the default port):

    python scripts/run_som.py --model Qwen/Qwen3-8B \
        --opponents conservative,conservative,conservative,aggressive,aggressive,aggressive \
        --hands 6 --seed 0 --out results/som_s1_seed0.json

``--opponents`` lists one archetype per episode, so it also expresses simple
switching schedules (S0/S1) until the Objective 1 schedule module exists.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from som_kuhn import SOMConfig, SOMKuhnAgent, get_opponent, play_meta_episode  # noqa: E402
from som_kuhn.llm import OpenAICompatibleClient, OpenAICompatibleEmbedder  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    p.add_argument("--embed-model", default=None, help="embedding model on the same server (default: offline hashing)")
    p.add_argument("--opponents", default="conservative", help="comma-separated archetype per episode")
    p.add_argument("--hands", type=int, default=6, help="hands per episode")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--position", default="alternate", choices=["first", "second", "alternate"])
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--M", type=int, default=3)
    p.add_argument("--no-pruning", action="store_true")
    p.add_argument("--no-retrieval", action="store_true")
    p.add_argument("--granularity", default="episode", choices=["hand", "episode"])
    p.add_argument("--context-mode", default="predictions", choices=["predictions", "graph", "both"])
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=800, help="completion token cap per LLM call")
    p.add_argument("--matcher", default="two_step", choices=["single", "two_step"],
                   help="node matching: one labelled prompt, or classify kind then match within it")
    p.add_argument("--match-temperature", type=float, default=0.0,
                   help="temperature for the node-matching judgement (default 0: same answer every time)")
    p.add_argument("--out", default=None, help="write the full JSON log here")
    args = p.parse_args()

    llm = OpenAICompatibleClient(
        args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    match_llm = OpenAICompatibleClient(
        args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.match_temperature,
        max_tokens=200,  # the answer is a one-line JSON object
    )
    embedder = (
        OpenAICompatibleEmbedder(args.embed_model, base_url=args.base_url, api_key=args.api_key)
        if args.embed_model
        else None
    )
    config = SOMConfig(
        K=args.K,
        M=args.M,
        use_pruning=not args.no_pruning,
        use_retrieval=not args.no_retrieval,
        update_granularity=args.granularity,
        context_mode=args.context_mode,
        matcher=args.matcher,
    )
    agent = SOMKuhnAgent(llm, config, embedder=embedder, match_llm=match_llm)
    opponents = [get_opponent(name.strip()) for name in args.opponents.split(",")]
    records = play_meta_episode(agent, opponents, args.hands, args.seed, args.position)

    total = sum(r.agent_payoff for r in records)
    print(f"hands: {len(records)}  agent net chips: {total:+d}")
    print(f"opponent-action prediction error: {agent.prediction_error()}")
    usage = llm.usage + match_llm.usage
    print(f"LLM calls: {usage.calls} ({match_llm.usage.calls} matching)  tokens: {usage.total_tokens}")
    print(f"parse failures: {dict(agent.parse_failures)}")
    if llm.usage.truncated:
        print(
            f"WARNING: {llm.usage.truncated}/{llm.usage.calls} responses hit --max-tokens "
            f"({args.max_tokens}). If responses contain <think>, the model is in thinking mode "
            "(use an Instruct-2507 build); otherwise its reasoning is just long "
            "(raise --max-tokens; truncated decisions are recovered by a forced-answer follow-up)."
        )
    print(agent.graph.to_prompt_text())

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        log = {
            "args": vars(args),
            "hands": [r.to_dict() for r in records],
            "agent": agent.to_dict(),
            "usage": vars(usage),
            "usage_matching": vars(match_llm.usage),
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)
        print(f"log written to {args.out}")


if __name__ == "__main__":
    main()
