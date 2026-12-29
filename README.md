# SOM for Kuhn Poker

This package adapts the SOM structured opponent model (`CROMAgent` in `../SOM`) from the 5-player G0.8A number game to two-player Kuhn Poker. It uses the parts of MAGE (`../MAGE`) that a Kuhn Poker agent needs: the game rules, the opponent archetypes, the decision prompt and the action parser. This is the B4 agent from the proposal: structured SOM belief context, with no archive or change detection.

## Layout

| File | Contents |
|---|---|
| `som_kuhn/kuhn.py` | Pure-Python Kuhn Poker engine that matches pyspiel's conventions (`"1pb"` info states, the same returns), plus MAGE's `get_readable_obs` |
| `som_kuhn/opponents.py` | MAGE archetypes as parametric policies, an analytic Nash opponent, and exact `expected_payoff` |
| `som_kuhn/interface.py` | `AgentView`, `HandResult` (public view only) and the `BaseKuhnAgent` hooks that every agent, including later baselines, implements |
| `som_kuhn/observations.py` | Kuhn observation variables and `OpponentStats` |
| `som_kuhn/belief_graph.py` | The SOM causal graph: confirmation counts, chain merge, top-K pruning, snapshots, prompt serialisation |
| `som_kuhn/examples.py` | SOM example pool with embedding retrieval |
| `som_kuhn/prompts.py` | MAGE decision prompt and parser, plus the SOM prompts adapted to Kuhn Poker |
| `som_kuhn/agent.py` | `SOMKuhnAgent` and `SOMConfig` |
| `som_kuhn/runner.py` | Hand, episode and meta-episode loop, where one opponent per episode is the hook for the S0-S3 schedules |
| `som_kuhn/llm.py` | OpenAI-compatible client (Qwen3 non-thinking mode, token usage), embedders, JSON extraction |
| `scripts/run_som.py` | CLI for one meta-episode against a local model |
| `scripts/eval_matcher.py` | Scores three matchers (old SOM prompt, single labelled prompt, two-step) on dev and held-out labelled cases; reports over-merges (incl. absorbed into observations) and under-merges |
| `scripts/show_run.py` | Prints a run log hand by hand: moves, predictions (OK/WRONG), forced/fallback decisions, what each reflection added to the graph, and latent nodes absorbed into observations |

## Setup and tests

```bash
py -3.14 -m venv .venv
.venv/Scripts/python -m pip install networkx pytest      # + openai for real runs
.venv/Scripts/python -m pytest
```

The tests need no LLM and no network. `tests/conftest.py` provides a fake LLM that routes each prompt by SOM's `Task:` line. One test cross-checks the engine against `pyspiel` and is skipped when pyspiel is not installed.

## Running against Qwen3

```bash
vllm serve Qwen/Qwen3-8B            # any OpenAI-compatible server works
.venv/Scripts/python scripts/run_som.py --model Qwen/Qwen3-8B \
    --opponents conservative,conservative,conservative,aggressive,aggressive,aggressive \
    --hands 6 --seed 0 --out results/som_seed0.json
```

The JSON log contains the ground-truth hands, the per-decision prediction log, the decision log with raw responses, the reflections and chains, a graph snapshot after every belief update, parse-failure counts and token usage.

## How SOM was adapted

### Observation variables

| Role | SOM (number game) | Kuhn Poker |
|---|---|---|
| shared | `round`, `previous_best_number`, `all_hps`, `other_players_previous_choices` | `betting_history`, `opponent_card_at_showdown`, `episode_outcome` |
| per-opponent | `previous_choice`, `historical_choices` | `opponent_bet_rate_by_card`, `opponent_fold_rate`, `opponent_open_bet_rate` |
| private | none | `my_card` |
| target | `action` (a number) | `action` (PASS or BET) |

- **`opponent_open_bet_rate` is new.** It is not in the proposal. Folds hide the opponent's card, so `opponent_bet_rate_by_card` only learns from showdowns. The open-bet rate is observable in every hand, and it is what separates the aggressive archetype from the conservative one before any showdown has happened.
- **Rates by card are conditioned on reaching a showdown.** The opponent's card is attributed only when it was revealed. This is a selection effect: a policy that folds Jacks never shows its Jacks.
- **No current-hand card in prediction inputs.** Every variable is computed from public information and the agent's own card, before the opponent acts. The current hand's opponent card is never an input. `HandResult` raises an error if a card is attached to a hand that ended in a fold.
- **Initial graph.** SOM started from a single edge, `previous_choice -> action`. The Kuhn graph starts from `betting_history -> action` (whether a bet is outstanding decides what PASS and BET mean) and `opponent_bet_rate_by_card -> action`. The edges can be changed with `SOMConfig.initial_edges`.

### Prediction in a sequential game

In SOM, every opponent chose a number at the same time, and the agent predicted each choice. In Kuhn Poker the opponent's decision depends on the agent's own move, so at each decision the agent predicts the opponent's response to every candidate action that passes the turn to the opponent. The decision prompt then reads, for example, "If you BET, the opponent is predicted to PASS (fold)." When the opponent opens as player 0, that move is predicted too (`predict_opening_moves`), so every opponent action has a prediction for the prediction-error metric. Predictions still use SOM's topological traversal, with one LLM call per node, the top-M examples and the private-information caveat.

### Belief update

The SOM loop stays the same: correct predictions add their inference steps to the example pool, then the agent reflects, extracts chains, merges them into the graph (new node = 1, confirmation +1) and prunes to the top K. In the Kuhn version:

- **Correctness check.** Correctness is an exact PASS/BET match. SOM used an LLM judge that accepted numbers within 20%.
- **One reflection per hand.** Reflection runs after the hand, so it can use the card revealed at showdown. The proposal's "after each episode" is `update_granularity="episode"` (the default), which processes the pending hands at the end of each episode.
- **`new_node_fraction` is logged.** Every merge logs the fraction of updates that created a node rather than confirmed one. This is the change signal planned for Phase A.
- **Ablations.** `use_pruning=False` keeps every node, and `use_retrieval=False` retrieves no examples.

### SOM bugs fixed (regression-tested)

1. **Matched names were not carried along the chain.** When a child node matched an existing node, the next edge still started from the raw name. This added an uncounted node, and `_prune_graph` then crashed with a `KeyError`.
2. **`action` could be counted.** If a chain matched `action`, SOM incremented `node_counts['action']`, a key that does not exist (`KeyError`).
3. **Chains could start anywhere.** A start node that was not an observation variable became an orphan node.
4. **Examples stored the wrong parent values.** They were re-read from the shared observation dict, which lost per-opponent and intermediate values.
5. **The example pool was re-embedded on every query.** Retrieval also now only compares examples for the same node.

### Other deliberate deviations

- **Prompt layout.** Each prompt is one system message followed by one user message. SOM stacked several system messages, which Qwen chat templates do not handle. The Kuhn rules are included in every SOM prompt.
- **Matcher calls.** An exact name match skips the LLM matcher, which gives the same result with fewer calls.
- **Matcher prompt and temperature (2026-12-29).** SOM's prompt listed all existing nodes in one list. The 4B model then merged the hidden factor `estimated_opponent_card_strength` into the observation `opponent_card_at_showdown`, so no latent node was created. The prompt now shows observation variables and hidden factors as two labelled groups, and matches an observation only for a rewording of the same measured quantity: something inferred from an observation is a hidden factor. Matching runs on its own client (`match_llm`), which `run_som.py` sets to temperature 0 (`--match-temperature`), so the same proposal always gets the same answer. `scripts/eval_matcher.py` scores the matchers on labelled cases through the agent's own matching code.
- **Two-step matching (2026-12-30, `matcher="two_step"`, `--matcher two_step`).** The first eval showed the old prompt over-merges (new concepts swallowed by existing nodes) and the single labelled prompt under-merges (paraphrases missed). Two-step matching asks one question at a time: step 1 classifies the proposed node as *measured* or *hidden*; step 2 compares a measured node strictly with observation variables, and a hidden node only with existing hidden factors (no call if there are none). A hidden factor therefore can never be merged into an observation in step 2. **It is the default since 2026-12-30.** On the 22 held-out cases (`results/matcher_eval2.json`, qwen3 4B, temperature 0) it had 0 absorbed, 2 over-merges (the same as `single`) and 3 under-merges (against 6 for `single`), which meets the decision rule set before the run. Its remaining errors are shared with every method: poker jargon such as 'slow_playing' or 'sandbagging' is not recognised as trapping, and related traits get merged (for example `bluff_detection_skill` into `bluffing_tendency`). These look like limits of the 4B model, so rerun the eval when the final model is chosen. The eval reports dev cases (32) and held-out cases (22, written before the two-step prompts) separately.
- **Inference scope.** Only ancestors of `action` are inferred.
- **No persistence across runs.** SOM pickled its graph after every action and reloaded it by default, so its memory carried over between games. Here every meta-episode starts fresh; `to_dict()` gives you snapshots.
- **Synchronous LLM calls.** Parallelism across meta-episodes can come later from a thread pool.
- **Failure handling.** If a decision response has no usable `<action>` tag (usually step-by-step reasoning cut off at `max_tokens`), the retry keeps that reasoning in the conversation and asks only for the final action (`FORCE_ACTION_PROMPT`). The MAGE prompt itself is unchanged, and such decisions are logged with `forced: true`. A response that still cannot be parsed after the retries falls back to PASS and is counted in `parse_failures`. Node inference that cannot be parsed returns `UNKNOWN`, which counts as a wrong prediction.

## Relation to MAGE

These parts are taken from MAGE:

- **Rules text and decision prompt.** They are verbatim and shared through `build_decision_prompt`, so baselines can reuse them with a different memory block.
- **`get_readable_obs`.** Verbatim.
- **The `<action>` parser.** The logic is the same, except that it strips `<think>` blocks and ignores case.
- **The conservative, aggressive and intermediate archetypes.** They are reproduced exactly; tests compare them with MAGE's rule code on every card and history.

Differences from MAGE that matter for the next steps:

- **Opponent for `cfr`.** MAGE's `cfr` opponent takes the argmax of an OpenSpiel CFR average policy, which makes it deterministic. `NashOpponent` is instead the analytic equilibrium family. Tests check that its game value is -1/18 and that no pure strategy can exploit it.
- **Meaning of an episode.** In MAGE, `restart()` replays the same deal: all `num_attempts=3` trials in a meta-episode use identical cards. The proposal defines an episode as K different hands. This runner follows the proposal.
- **No pyspiel or ray.** This is a single-process engine.

## Not done yet (Objective 1 and Phase A)

- Exact best-response values and per-decision Q* for the dynamic-regret metric. `expected_payoff` and the parametric opponents are the building blocks.
- Opponent schedules S0-S3, including drift by parameter interpolation.
- Baselines B0-B3, which subclass `BaseKuhnAgent` and use `build_decision_prompt`.
- Change detection with threshold τ, belief archiving (B5) and the CUSUM reference.
- Bootstrap confidence intervals and aggregation scripts.
