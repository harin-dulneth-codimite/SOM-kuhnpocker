"""Shared test doubles: a routing fake LLM, scripted agents, counting embedder."""
from __future__ import annotations

import json
import re
from typing import Callable, Dict, List, Union

import pytest

from som_kuhn.interface import AgentView, BaseKuhnAgent, HandResult
from som_kuhn.kuhn import BET, PASS
from som_kuhn.llm import HashingEmbedder
from som_kuhn.prompts import TASK_DESCRIBE, TASK_EXTRACT, TASK_INFER, TASK_KIND, TASK_MATCH, TASK_REFLECT

TASK_KEYS = {
    TASK_INFER: "infer",
    TASK_REFLECT: "reflect",
    TASK_EXTRACT: "extract",
    TASK_MATCH: "match",
    TASK_KIND: "kind",
    TASK_DESCRIBE: "describe",
}
_NODE_RE = re.compile(r"infer the value of the node '([^']+)'")

Handler = Union[str, Callable[[List[Dict[str, str]]], str]]


def user_text(messages) -> str:
    return messages[-1]["content"]


def node_of(messages) -> str:
    m = _NODE_RE.search(user_text(messages))
    assert m, "not a node-inference prompt"
    return m.group(1)


def task_of(messages) -> str:
    text = user_text(messages)
    m = re.match(r"Task: (.+)", text)
    if m:
        return TASK_KEYS[m.group(1).strip()]
    if "<action>" in text:
        return "decision"
    raise AssertionError(f"Unrecognised prompt: {text[:200]}")


def _default_infer(messages) -> str:
    node = node_of(messages)
    value = "BET" if node == "action" else "strong"
    return json.dumps({"value": value, "reasoning": f"fake reasoning for {node}"})


class FakeLLM:
    """Routes each prompt by its SOM ``Task:`` line (or the MAGE ``<action>``
    instruction) to a canned handler and records every call."""

    def __init__(self, **handlers: Handler) -> None:
        self.handlers: Dict[str, Handler] = {
            "infer": _default_infer,
            "reflect": "The opponent bets strong cards: opponent_bet_rate_by_card -> "
            "estimated_opponent_card_strength -> action",
            "extract": json.dumps(
                {"chains": [["opponent_bet_rate_by_card", "estimated_opponent_card_strength", "action"]]}
            ),
            "match": json.dumps({"match": None}),
            "kind": json.dumps({"kind": "hidden"}),
            "describe": json.dumps({"description": "fake description"}),
            "decision": "Step by step... <action>PASS</action>",
        }
        unknown = set(handlers) - set(self.handlers)
        assert not unknown, f"unknown handler keys {unknown}"
        self.handlers.update(handlers)
        self.calls: List[tuple] = []

    def complete(self, messages) -> str:
        key = task_of(messages)
        self.calls.append((key, messages))
        handler = self.handlers[key]
        return handler(messages) if callable(handler) else handler

    def count(self, key: str) -> int:
        return sum(1 for k, _ in self.calls if k == key)

    def prompts(self, key: str) -> List[str]:
        return [user_text(m) for k, m in self.calls if k == key]


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=64)
        self.texts: List[str] = []

    def embed(self, texts):
        self.texts.extend(texts)
        return super().embed(texts)


class ScriptedAgent(BaseKuhnAgent):
    """Plays a fixed action (or a function of the view) and records hooks."""

    name = "scripted"

    def __init__(self, policy=PASS) -> None:
        self.policy = policy
        self.events: List[tuple] = []
        self.results: List[HandResult] = []

    def start_episode(self, episode_index):
        self.events.append(("start_episode", episode_index))

    def start_hand(self, view: AgentView):
        self.events.append(("start_hand", view.history))

    def on_opponent_turn(self, view: AgentView):
        self.events.append(("opponent_turn", view.history))

    def act(self, view: AgentView) -> int:
        self.events.append(("act", view.history))
        return self.policy(view) if callable(self.policy) else self.policy

    def end_hand(self, result: HandResult):
        self.events.append(("end_hand", result.history))
        self.results.append(result)

    def end_episode(self):
        self.events.append(("end_episode",))


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


__all__ = ["BET", "PASS", "CountingEmbedder", "FakeLLM", "ScriptedAgent", "node_of", "task_of"]
