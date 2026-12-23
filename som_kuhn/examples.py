"""SOM example pool: past correct inference steps retrieved by similarity.

Port of ``CROMAgent.example_pool`` / ``_retrieve_examples``. Differences:

* an example stores the parent values actually used during inference (SOM
  re-read them from the shared observation dict, which lost per-opponent and
  intermediate-node values);
* retrieval only considers examples for the same target node (parent values
  of different nodes are not comparable);
* embeddings are cached per text (SOM re-embedded the whole pool per query).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping

from .llm import Embedder, cosine_similarity


def parent_key(parent_values: Mapping[str, Any]) -> str:
    return json.dumps(dict(parent_values), sort_keys=True, default=str)


@dataclass(frozen=True)
class Example:
    node: str
    parent_values: Dict[str, Any]
    value: str
    reasoning: str

    @property
    def key(self) -> str:
        return parent_key(self.parent_values)

    def to_prompt_dict(self, max_reasoning_chars: int = 300) -> Dict[str, Any]:
        return {
            "parent_values": self.parent_values,
            "value": self.value,
            "reasoning": self.reasoning[:max_reasoning_chars],
        }


class ExamplePool:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.examples: List[Example] = []
        self._cache: Dict[str, List[float]] = {}

    def __len__(self) -> int:
        return len(self.examples)

    def add(self, example: Example) -> None:
        self.examples.append(example)

    def retrieve(self, node: str, parent_values: Mapping[str, Any], k: int) -> List[Example]:
        """Top-``k`` examples for ``node`` by cosine similarity of parent values
        (ties: earlier example first)."""
        if k <= 0:
            return []
        candidates = [e for e in self.examples if e.node == node]
        if not candidates:
            return []
        query = parent_key(parent_values)
        self._ensure_embedded([query] + [e.key for e in candidates])
        q = self._cache[query]
        scored = sorted(
            enumerate(candidates),
            key=lambda ie: (-cosine_similarity(q, self._cache[ie[1].key]), ie[0]),
        )
        return [e for _, e in scored[:k]]

    def _ensure_embedded(self, texts: List[str]) -> None:
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            for text, vec in zip(missing, self.embedder.embed(missing)):
                self._cache[text] = vec

    def to_list(self) -> List[Dict[str, Any]]:
        return [asdict(e) for e in self.examples]
