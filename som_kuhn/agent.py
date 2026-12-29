"""SOM agent for Kuhn Poker (B4 in the proposal: structured SOM belief
context, no archive / change detection).

Port of ``CROMAgent`` with the game-specific parts redesigned for a
sequential two-player game with hidden cards:

* Prediction is per opponent decision point. When the agent decides, it
  predicts the opponent's response to *each* candidate action that hands the
  turn to the opponent (e.g. "if you BET, the opponent folds"), because the
  agent's own action changes what the opponent faces. The opponent's opening
  move as player 0 is also predicted (``predict_opening_moves``) so every
  opponent action has a prediction for the prediction-error metric.
* Correctness is exact PASS/BET equality (SOM used an LLM judge with a 20%
  tolerance for numbers).
* Reflection runs once per hand, after the hand ends, so it can use the card
  revealed at showdown. The proposal's "after each episode" is
  ``update_granularity="episode"`` (pending hands are processed then).
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .belief_graph import BeliefGraph, normalize_node_name
from .examples import Example, ExamplePool
from .interface import AgentView, BaseKuhnAgent, HandResult
from .kuhn import (
    ACTION_CHARS,
    ACTION_NAMES,
    ACTIONS,
    CARD_NAMES,
    PASS,
    describe_history,
    facing_bet,
    is_terminal,
)
from .llm import Embedder, HashingEmbedder, LLMClient, complete_json
from .observations import (
    ACTION_NODE,
    NODE_DESCRIPTIONS,
    OBSERVATION_VARS,
    PRIVATE_VARS,
    OpponentStats,
    build_observation,
)
from .prompts import (
    KIND_HIDDEN,
    KIND_MEASURED,
    TASK_DESCRIBE,
    TASK_EXTRACT,
    TASK_INFER,
    TASK_KIND,
    TASK_MATCH,
    TASK_REFLECT,
    action_decision_context,
    FORCE_ACTION_PROMPT,
    build_decision_prompt,
    description_inquiry,
    extraction_inquiry,
    format_som_memory,
    hidden_match_inquiry,
    kind_inquiry,
    match_inquiry,
    node_inference_inquiry,
    observation_match_inquiry,
    parse_action,
    reflection_inquiry,
    som_messages,
)

logger = logging.getLogger(__name__)

UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class SOMConfig:
    K: Optional[int] = 2  # top-K intermediate nodes kept (SOM default)
    M: int = 3  # retrieved examples per node inference (SOM default)
    use_pruning: bool = True  # ablation: False keeps every node
    use_retrieval: bool = True  # ablation: False retrieves no examples
    build_graph: bool = True  # SOM flag: False freezes the graph
    max_chains: int = 1  # SOM extracts at most one chain per reflection
    update_granularity: str = "episode"  # "hand" or "episode"
    context_mode: str = "predictions"  # "predictions" (SOM), "graph", "both"
    predict_opening_moves: bool = True
    showdown_window: int = 5
    reflection_window: int = 5
    json_retries: int = 2
    decision_attempts: int = 2
    example_reasoning_chars: int = 300
    matcher: str = "single"  # "single" (one labelled-groups prompt) or "two_step" (kind, then match)
    initial_edges: Tuple[Tuple[str, str], ...] = (
        ("betting_history", ACTION_NODE),
        ("opponent_bet_rate_by_card", ACTION_NODE),
    )

    def __post_init__(self) -> None:
        if self.update_granularity not in ("hand", "episode"):
            raise ValueError("update_granularity must be 'hand' or 'episode'")
        if self.context_mode not in ("predictions", "graph", "both"):
            raise ValueError("context_mode must be 'predictions', 'graph' or 'both'")
        if self.matcher not in ("single", "two_step"):
            raise ValueError("matcher must be 'single' or 'two_step'")
        if self.M < 0 or self.max_chains < 0 or self.decision_attempts < 1:
            raise ValueError("M, max_chains must be >= 0 and decision_attempts >= 1")


@dataclass
class TrajectoryStep:
    node: str
    parent_values: Dict[str, Any]
    value: str
    reasoning: str


@dataclass
class Prediction:
    history: str
    observation: Dict[str, Any]
    action: str  # "PASS", "BET" or "UNKNOWN"
    trajectory: List[TrajectoryStep] = field(default_factory=list)


@dataclass
class OpponentDecision:
    history: str
    actual: str
    prediction: Optional[Prediction]

    @property
    def correct(self) -> bool:
        return self.prediction is not None and self.prediction.action == self.actual


@dataclass
class _PendingHand:
    result: HandResult
    decisions: List[OpponentDecision]


def normalize_action_value(value: Any) -> str:
    """Map an LLM node value to PASS / BET / UNKNOWN."""
    text = str(value).strip().upper()
    if text in ("PASS", "BET"):
        return text
    is_bet = any(w in text for w in ("BET", "CALL", "RAISE"))
    is_pass = any(w in text for w in ("PASS", "FOLD", "CHECK"))
    if is_bet and not is_pass:
        return "BET"
    if is_pass and not is_bet:
        return "PASS"
    return UNKNOWN


def _response_label(action: str, facing: bool) -> str:
    if action == UNKNOWN:
        return "act unpredictably (no reliable prediction)"
    meaning = {("BET", True): "call", ("PASS", True): "fold", ("BET", False): "bet", ("PASS", False): "check"}
    return f"{action} ({meaning[(action, facing)]})"


def match_node(
    llm: LLMClient,
    new_node: str,
    candidates: Dict[str, str],
    observation_vars: Sequence[str],
    retries: int = 2,
    inquiry_fn: Callable[[str, Dict[str, str], Sequence[str]], str] = match_inquiry,
) -> Tuple[Optional[str], bool]:
    """Ask the LLM whether ``new_node`` names one of ``candidates``.

    Returns ``(match, parsed)``: ``match`` is a candidate name or ``None``, and
    ``parsed`` is False when no valid JSON came back. A name outside the
    candidates counts as no match. Shared by the agent and
    ``scripts/eval_matcher.py`` so the evaluation measures this exact code
    (``inquiry_fn`` lets it swap in the old prompt for comparison)."""
    inquiry = inquiry_fn(new_node, candidates, observation_vars)
    return _ask_match(llm, inquiry, candidates, retries)


def _ask_match(
    llm: LLMClient, inquiry: str, candidates: Dict[str, str], retries: int
) -> Tuple[Optional[str], bool]:
    parsed = complete_json(llm, som_messages(TASK_MATCH, inquiry), retries, ("match",))
    if parsed is None:
        return None, False
    match = parsed.get("match")
    if not isinstance(match, str):
        return None, True
    match = normalize_node_name(match)
    return (match if match in candidates else None), True


def classify_node_kind(
    llm: LLMClient, new_node: str, observations: Dict[str, str], retries: int = 2
) -> Optional[str]:
    """Step 1 of two-step matching: KIND_MEASURED, KIND_HIDDEN or None (unparseable)."""
    parsed = complete_json(llm, som_messages(TASK_KIND, kind_inquiry(new_node, observations)), retries, ("kind",))
    if parsed is None:
        return None
    kind = str(parsed.get("kind", "")).strip().lower()
    if kind.startswith(KIND_MEASURED) or kind.startswith("observ"):
        return KIND_MEASURED
    if kind.startswith(KIND_HIDDEN):
        return KIND_HIDDEN
    return None


def match_node_two_step(
    llm: LLMClient,
    new_node: str,
    candidates: Dict[str, str],
    observation_vars: Sequence[str],
    retries: int = 2,
) -> Tuple[Optional[str], bool]:
    """Two-step matching: classify the node's kind, then match only within it.

    A measured node is compared strictly with observation variables; a hidden
    node only with existing hidden factors (no LLM call when there are none),
    so a hidden factor can never be merged into an observation in step 2.
    Same return contract as :func:`match_node`. An unparseable kind counts as
    a parse failure and gives no match (a new node: the safer error)."""
    observations = {n: d for n, d in candidates.items() if n in observation_vars}
    hidden = {n: d for n, d in candidates.items() if n not in observation_vars}
    kind = classify_node_kind(llm, new_node, observations or candidates, retries)
    if kind is None:
        return None, False
    group, inquiry_fn = (
        (observations, observation_match_inquiry) if kind == KIND_MEASURED else (hidden, hidden_match_inquiry)
    )
    if not group:
        return None, True
    return _ask_match(llm, inquiry_fn(new_node, group), group, retries)


MATCHERS = {"single": match_node, "two_step": match_node_two_step}


class SOMKuhnAgent(BaseKuhnAgent):
    name = "som"

    def __init__(
        self,
        llm: LLMClient,
        config: Optional[SOMConfig] = None,
        embedder: Optional[Embedder] = None,
        decision_llm: Optional[LLMClient] = None,
        match_llm: Optional[LLMClient] = None,
    ) -> None:
        """``decision_llm`` and ``match_llm`` default to ``llm``. Pass a
        temperature-0 client as ``match_llm`` so the same/different judgement
        is deterministic (``run_som.py`` does this by default)."""
        self.config = config or SOMConfig()
        self.llm = llm
        self.decision_llm = decision_llm or llm
        self.match_llm = match_llm or llm
        self.graph = BeliefGraph(
            OBSERVATION_VARS,
            NODE_DESCRIPTIONS,
            self.config.initial_edges,
            K=self.config.K,
        )
        self.pool = ExamplePool(embedder or HashingEmbedder())
        self.stats = OpponentStats()

        self.hand_log: List[HandResult] = []
        self.prediction_log: List[Dict[str, Any]] = []
        self.decision_log: List[Dict[str, Any]] = []
        self.graph_update_log: List[Dict[str, Any]] = []
        self.graph_snapshots: List[Dict[str, Any]] = []
        self.parse_failures: Counter = Counter()

        self._episode_index = 0
        self._episode_hands = 0
        self._episode_net = 0
        self._pending: Dict[str, Prediction] = {}
        self._pending_hands: List[_PendingHand] = []

    # ------------------------------------------------------------ runner hooks
    def start_episode(self, episode_index: int) -> None:
        self._episode_index = episode_index
        self._episode_hands = 0
        self._episode_net = 0

    def start_hand(self, view: AgentView) -> None:
        self._pending = {}

    def on_opponent_turn(self, view: AgentView) -> None:
        if self.config.predict_opening_moves and view.history not in self._pending:
            self._predict(view.history, view)

    def act(self, view: AgentView) -> int:
        predictions: Dict[int, Prediction] = {}
        for action in view.legal_actions:
            next_history = view.history + ACTION_CHARS[action]
            if not is_terminal(next_history):
                predictions[action] = self._pending.get(next_history) or self._predict(next_history, view)
        labels = {
            a: _response_label(p.action, facing_bet(p.history)) for a, p in predictions.items()
        }
        mode = self.config.context_mode
        graph_text = self.graph.to_prompt_text() if mode in ("graph", "both") else None
        memory = format_som_memory(labels if mode in ("predictions", "both") else None, graph_text)
        prompt = build_decision_prompt(view.player, view.readable, memory)
        return self._decide(view, prompt, labels)

    def end_hand(self, result: HandResult) -> None:
        decisions: List[OpponentDecision] = []
        for history, action in result.opponent_decisions():
            pred = self._pending.get(history)
            dec = OpponentDecision(history, ACTION_NAMES[action], pred)
            decisions.append(dec)
            self.prediction_log.append(
                {
                    "episode": result.episode_index,
                    "hand": result.hand_index,
                    "history": history,
                    "predicted": pred.action if pred else None,
                    "actual": dec.actual,
                    "correct": dec.correct,
                }
            )
        # Statistics are updated only after the predictions above were made,
        # so a hand never informs its own predictions.
        self.stats.record_hand(result)
        self.hand_log.append(result)
        self._episode_hands += 1
        self._episode_net += result.agent_payoff
        self._pending = {}
        self._pending_hands.append(_PendingHand(result, decisions))
        if self.config.update_granularity == "hand":
            self.update_beliefs()

    def end_episode(self) -> None:
        if self.config.update_granularity == "episode":
            self.update_beliefs()

    # -------------------------------------------------------------- prediction
    def _observation(self, history: str, view: AgentView) -> Dict[str, Any]:
        last = self.hand_log[-1].agent_payoff if self.hand_log else None
        return build_observation(
            history,
            view.player,
            view.card,
            self.stats,
            self._episode_hands,
            self._episode_net,
            last,
            self.config.showdown_window,
        )

    def _predict(self, history: str, view: AgentView) -> Prediction:
        """Topological traversal of the graph (SOM ``predict_opponent_action``)."""
        observation = self._observation(history, view)
        values: Dict[str, Any] = dict(observation)
        trajectory: List[TrajectoryStep] = []
        for node in self.graph.inference_order():
            parent_values = {p: values.get(p) for p in self.graph.parents(node)}
            examples = (
                self.pool.retrieve(node, parent_values, self.config.M)
                if self.config.use_retrieval
                else []
            )
            value, reasoning = self._infer_node(node, parent_values, examples, observation, history, view)
            values[node] = value
            trajectory.append(TrajectoryStep(node, parent_values, value, reasoning))
        pred = Prediction(history, observation, values.get(ACTION_NODE, UNKNOWN), trajectory)
        self._pending[history] = pred
        return pred

    def _infer_node(
        self,
        node: str,
        parent_values: Dict[str, Any],
        examples: List[Example],
        observation: Dict[str, Any],
        history: str,
        view: AgentView,
    ) -> Tuple[str, str]:
        private = {v: observation[v] for v in PRIVATE_VARS if v not in parent_values}
        context = (
            action_decision_context(view.opponent, facing_bet(history)) if node == ACTION_NODE else None
        )
        inquiry = node_inference_inquiry(
            node,
            self.graph.descriptions.get(node, node),
            parent_values,
            [e.to_prompt_dict(self.config.example_reasoning_chars) for e in examples],
            private,
            context,
        )
        parsed = complete_json(
            self.llm, som_messages(TASK_INFER, inquiry), self.config.json_retries, ("value",)
        )
        if parsed is None:
            self.parse_failures["node_inference"] += 1
            return (UNKNOWN if node == ACTION_NODE else "unknown"), ""
        value, reasoning = parsed.get("value"), str(parsed.get("reasoning", ""))
        if node == ACTION_NODE:
            value = normalize_action_value(value)
            if value == UNKNOWN:
                self.parse_failures["action_value"] += 1
            return value, reasoning
        return str(value), reasoning

    # ---------------------------------------------------------------- decision
    def _decide(self, view: AgentView, prompt: str, labels: Dict[int, str]) -> int:
        prompt_msg = {"role": "user", "content": prompt}
        messages = [prompt_msg]
        responses: List[str] = []
        action: Optional[int] = None
        forced = False
        for _ in range(self.config.decision_attempts):
            text = self.decision_llm.complete(messages)
            responses.append(text)
            action = parse_action(text)
            if action is not None and action in view.legal_actions:
                break
            self.parse_failures["decision"] += 1
            action = None
            # Retry by asking for the final answer, keeping the (usually
            # truncated) reasoning in context instead of resampling it.
            forced = bool(text.strip())
            messages = (
                [prompt_msg, {"role": "assistant", "content": text}, {"role": "user", "content": FORCE_ACTION_PROMPT}]
                if forced
                else [prompt_msg]
            )
        fallback = action is None
        if fallback:
            action = PASS  # always legal; logged as a fallback
        self.decision_log.append(
            {
                "episode": view.episode_index,
                "hand": view.hand_index,
                "player": view.player,
                "card": CARD_NAMES[view.card],
                "history": view.history,
                "predictions": {ACTION_NAMES[a]: l for a, l in labels.items()},
                "responses": responses,
                "action": ACTION_NAMES[action],
                "fallback": fallback,
                "forced": forced and not fallback,
            }
        )
        return action

    # ------------------------------------------------------------ belief update
    def update_beliefs(self) -> None:
        """SOM ``update``: grow the example pool from correct predictions, then
        reflect -> extract chains -> merge per hand, then prune once."""
        pending, self._pending_hands = self._pending_hands, []
        if not pending:
            return
        for hand in pending:
            for dec in hand.decisions:
                if dec.correct:
                    for step in dec.prediction.trajectory:
                        self.pool.add(Example(step.node, step.parent_values, step.value, step.reasoning))
            if not self.config.build_graph:
                continue
            reflection = self._reflect(hand)
            chains = self._extract_chains(reflection) if reflection else []
            stats = self.graph.merge_chains(chains, self._match_node, self._describe_node)
            self.graph_update_log.append(
                {
                    "episode": hand.result.episode_index,
                    "hand": hand.result.hand_index,
                    "reflection": reflection,
                    "chains": chains,
                    **stats.to_dict(),
                }
            )
        pruned: List[str] = []
        if self.config.build_graph and self.config.use_pruning:
            pruned = self.graph.prune()
        last = pending[-1].result
        self.graph_snapshots.append(
            {
                "episode": last.episode_index,
                "hand": last.hand_index,
                "pruned": pruned,
                "graph": self.graph.snapshot(),
            }
        )

    def _hand_summary(self, result: HandResult) -> str:
        card = (
            CARD_NAMES[result.opponent_card]
            if result.opponent_card is not None
            else "not revealed (a player folded)"
        )
        outcome = "won" if result.agent_payoff > 0 else "lost"
        return (
            f"You (the agent) were Player {result.agent_player} with {CARD_NAMES[result.agent_card]}. "
            f"Betting: {describe_history(result.history, result.agent_player)}. "
            f"You {outcome} {abs(result.agent_payoff)} chip(s). Opponent's card: {card}."
        )

    def _reflect(self, hand: _PendingHand) -> str:
        decisions = [
            {
                "observation": d.prediction.observation if d.prediction else "not recorded",
                "predicted": d.prediction.action if d.prediction else "no prediction",
                "actual": d.actual,
            }
            for d in hand.decisions
        ]
        idx = next(i for i, r in enumerate(self.hand_log) if r is hand.result)
        window = self.config.reflection_window
        recent = [self._hand_summary(r) for r in self.hand_log[max(0, idx - window) : idx]]
        inquiry = reflection_inquiry(
            self.graph.descriptions,
            self.graph.to_prompt_text(),
            self._hand_summary(hand.result),
            decisions,
            recent,
        )
        try:
            return self.llm.complete(som_messages(TASK_REFLECT, inquiry))
        except Exception as exc:
            logger.warning("Reflection failed: %s", exc)
            self.parse_failures["reflection"] += 1
            return ""

    def _extract_chains(self, reflection: str) -> List[Any]:
        inquiry = extraction_inquiry(
            reflection,
            self.graph.observation_vars,
            self.graph.intermediate_nodes,
            self.config.max_chains,
        )
        parsed = complete_json(
            self.llm, som_messages(TASK_EXTRACT, inquiry), self.config.json_retries, ("chains",)
        )
        chains = parsed.get("chains") if parsed else None
        if not isinstance(chains, list):
            self.parse_failures["chain_extraction"] += 1
            return []
        return chains[: self.config.max_chains]

    def _match_node(self, new_node: str, candidates: Dict[str, str]) -> Optional[str]:
        match, parsed = MATCHERS[self.config.matcher](
            self.match_llm, new_node, candidates, self.graph.observation_vars, self.config.json_retries
        )
        if not parsed:
            self.parse_failures["node_match"] += 1
        return match

    def _describe_node(self, new_node: str, chain: List[str]) -> str:
        parsed = complete_json(
            self.llm,
            som_messages(TASK_DESCRIBE, description_inquiry(new_node, chain)),
            self.config.json_retries,
            ("description",),
        )
        if parsed is None:
            self.parse_failures["node_description"] += 1
            return f"Intermediate: {new_node}"
        return str(parsed["description"])

    # ------------------------------------------------------------------ export
    def prediction_error(self) -> Optional[float]:
        """Fraction of opponent actions mispredicted (missing/UNKNOWN = wrong)."""
        if not self.prediction_log:
            return None
        return sum(not p["correct"] for p in self.prediction_log) / len(self.prediction_log)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": asdict(self.config),
            "graph": self.graph.to_dict(),
            "example_pool": self.pool.to_list(),
            "opponent_stats": self.stats.to_dict(),
            "prediction_log": self.prediction_log,
            "prediction_error": self.prediction_error(),
            "decision_log": self.decision_log,
            "graph_update_log": self.graph_update_log,
            "graph_snapshots": self.graph_snapshots,
            "parse_failures": dict(self.parse_failures),
        }
