"""SOM belief graph: a causal DAG of the opponent's action.

Ported from ``CROMAgent._initialize_graph / _update_graph / _prune_graph``.
Node kinds:

* observation nodes: fixed inputs (never counted or pruned, no in-edges)
* intermediate nodes: latent factors discovered from LLM reflections; each
  has a confirmation count (new = 1, each re-discovery +1)
* the ``action`` node: the opponent's next action (sink)

LLM work (matching a new name to an existing node, describing a new node) is
injected as callables, so this module is deterministic and unit-testable.

Fixes relative to the SOM code (behaviour otherwise unchanged):

1. A child matched to an existing node is renamed in the chain, so the next
   edge starts from the matched node. SOM kept the raw name, silently adding
   an uncounted node that later crashed ``_prune_graph`` with a KeyError.
2. ``action`` is never matched or counted (SOM could raise KeyError on
   ``node_counts['action']``).
3. Chains must start at an observation variable; SOM did not check, so an
   unknown start name became an uncounted orphan node.
4. An exact name match skips the LLM matcher (same outcome, fewer calls).
5. Edge confirmation counts are kept as well as node counts, for
   serialising "causal links" into the decision prompt (Objective 3).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import networkx as nx

from .observations import ACTION_NODE

Matcher = Callable[[str, Dict[str, str]], Optional[str]]
Describer = Callable[[str, List[str]], str]
Edge = Tuple[str, str]


def normalize_node_name(name: str) -> str:
    """'Estimated Card-Strength' -> 'estimated_card_strength'."""
    text = name.strip().strip("'\"`").lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")


@dataclass
class UpdateStats:
    """What one merge did. ``new_node_fraction`` is the change signal planned
    for Objective 3 Phase A (fraction of updates creating rather than
    confirming nodes)."""

    new_nodes: List[str] = field(default_factory=list)
    confirmed_nodes: List[str] = field(default_factory=list)
    new_edges: List[Edge] = field(default_factory=list)
    confirmed_edges: List[Edge] = field(default_factory=list)
    rejected_chains: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def new_node_fraction(self) -> Optional[float]:
        total = len(self.new_nodes) + len(self.confirmed_nodes)
        return len(self.new_nodes) / total if total else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "new_nodes": list(self.new_nodes),
            "confirmed_nodes": list(self.confirmed_nodes),
            "new_edges": [list(e) for e in self.new_edges],
            "confirmed_edges": [list(e) for e in self.confirmed_edges],
            "rejected_chains": list(self.rejected_chains),
            "new_node_fraction": self.new_node_fraction,
        }


class _Rejected(Exception):
    pass


class BeliefGraph:
    def __init__(
        self,
        observation_vars: Sequence[str],
        descriptions: Mapping[str, str],
        initial_edges: Iterable[Edge] = (),
        K: Optional[int] = 2,
        max_chain_length: int = 3,
    ) -> None:
        if K is not None and K < 0:
            raise ValueError("K must be >= 0 or None")
        if max_chain_length < 2:
            raise ValueError("max_chain_length must be >= 2")
        if ACTION_NODE in observation_vars:
            raise ValueError(f"'{ACTION_NODE}' cannot be an observation variable")
        self._obs: Tuple[str, ...] = tuple(observation_vars)
        self.K = K
        self.max_chain_length = max_chain_length
        self.graph = nx.DiGraph()
        self.graph.add_node(ACTION_NODE)
        self.graph.add_nodes_from(self._obs)
        self.descriptions: Dict[str, str] = {n: descriptions.get(n, n) for n in self.graph.nodes}
        self.node_counts: Dict[str, int] = {}
        self.edge_counts: Dict[Edge, int] = {}
        for parent, child in initial_edges:
            if parent not in self._obs or child != ACTION_NODE:
                raise ValueError(f"Initial edge must be observation -> action, got {(parent, child)}")
            self.graph.add_edge(parent, child)
            self.edge_counts[(parent, child)] = 0  # prior link, no evidence yet

    # ------------------------------------------------------------------ queries
    @property
    def observation_vars(self) -> Tuple[str, ...]:
        return self._obs

    @property
    def intermediate_nodes(self) -> List[str]:
        """Intermediate nodes in insertion (discovery) order."""
        return [n for n in self.graph.nodes if n != ACTION_NODE and n not in self._obs]

    def parents(self, node: str) -> List[str]:
        return list(self.graph.predecessors(node))

    def inference_order(self) -> List[str]:
        """Non-observation ancestors of ``action`` in topological order, ending
        with ``action``. (SOM inferred every non-observation node, including
        ones not connected to the action.)"""
        needed = nx.ancestors(self.graph, ACTION_NODE) | {ACTION_NODE}
        return [n for n in nx.topological_sort(self.graph) if n in needed and n not in self._obs]

    # ------------------------------------------------------------------ updates
    def merge_chains(
        self,
        chains: Sequence[Any],
        matcher: Matcher,
        describer: Describer,
    ) -> UpdateStats:
        """Merge LLM-extracted causal chains ``[obs, (intermediate,) action]``."""
        stats = UpdateStats()
        for raw in chains:
            try:
                path = self._resolve_chain(raw, matcher, describer, stats)
            except _Rejected as exc:
                stats.rejected_chains.append({"chain": raw, "reason": str(exc)})
                continue
            for parent, child in zip(path, path[1:]):
                self._add_edge(parent, child, stats)
        return stats

    def _resolve_chain(
        self, raw: Any, matcher: Matcher, describer: Describer, stats: UpdateStats
    ) -> List[str]:
        if not isinstance(raw, (list, tuple)) or not all(isinstance(x, str) for x in raw):
            raise _Rejected("chain is not a list of strings")
        names = [n for n in (normalize_node_name(x) for x in raw) if n]
        if not 2 <= len(names) <= self.max_chain_length:
            raise _Rejected(f"chain length {len(names)} not in [2, {self.max_chain_length}]")
        names[-1] = ACTION_NODE  # SOM: the chain always ends at the action

        start = self._resolve_observation(names[0], matcher)
        if start is None:
            raise _Rejected(f"start node {names[0]!r} is not an observation variable")

        path = [start]
        for name in names[1:-1]:
            node = self._resolve_intermediate(name, matcher, describer, names, stats)
            if node == ACTION_NODE:
                continue
            if node in self._obs:
                path = [node]  # obs -> obs is not a causal link here; restart from it
                continue
            path.append(node)
        path.append(ACTION_NODE)
        return path

    def _resolve_observation(self, name: str, matcher: Matcher) -> Optional[str]:
        if name in self._obs:
            return name
        match = matcher(name, {n: self.descriptions[n] for n in self._obs})
        return match if match in self._obs else None

    def _resolve_intermediate(
        self, name: str, matcher: Matcher, describer: Describer, chain: List[str], stats: UpdateStats
    ) -> str:
        if name == ACTION_NODE or name in self._obs:
            return name
        if name not in self.node_counts:
            candidates = {
                n: self.descriptions[n] for n in list(self._obs) + self.intermediate_nodes
            }
            match = matcher(name, candidates)
            if match in self._obs:
                return match
            if match in self.node_counts:
                name = match
        if name in self.node_counts:
            self.node_counts[name] += 1
            stats.confirmed_nodes.append(name)
            return name
        self.graph.add_node(name)
        self.descriptions[name] = describer(name, chain) or f"Intermediate: {name}"
        self.node_counts[name] = 1
        stats.new_nodes.append(name)
        return name

    def _add_edge(self, parent: str, child: str, stats: UpdateStats) -> None:
        edge = (parent, child)
        if self.graph.has_edge(parent, child):
            self.edge_counts[edge] = self.edge_counts.get(edge, 0) + 1
            stats.confirmed_edges.append(edge)
            return
        self.graph.add_edge(parent, child)
        if not nx.is_directed_acyclic_graph(self.graph):
            self.graph.remove_edge(parent, child)
            stats.rejected_chains.append({"chain": list(edge), "reason": "edge would create a cycle"})
            return
        self.edge_counts[edge] = 1
        stats.new_edges.append(edge)

    def prune(self) -> List[str]:
        """Keep the top-K intermediate nodes by count (ties: earlier discovery
        wins, as SOM's stable sort over insertion order). Returns pruned names."""
        if self.K is None:
            return []
        inter = self.intermediate_nodes
        ranked = sorted(inter, key=lambda n: -self.node_counts[n])
        keep = set(ranked[: self.K])
        pruned = [n for n in inter if n not in keep]
        for node in pruned:
            for edge in list(self.graph.in_edges(node)) + list(self.graph.out_edges(node)):
                self.edge_counts.pop(edge, None)
            self.graph.remove_node(node)
            del self.node_counts[node]
            del self.descriptions[node]
        return pruned

    # ------------------------------------------------------------ serialisation
    def snapshot(self) -> Dict[str, Any]:
        """JSON-serialisable view (belief-graph snapshots, Objective 2)."""

        def kind(n: str) -> str:
            if n == ACTION_NODE:
                return "action"
            return "observation" if n in self._obs else "intermediate"

        return {
            "nodes": [
                {
                    "name": n,
                    "kind": kind(n),
                    "count": self.node_counts.get(n),
                    "description": self.descriptions.get(n, ""),
                }
                for n in self.graph.nodes
            ],
            "edges": [
                {"parent": p, "child": c, "count": self.edge_counts.get((p, c), 0)}
                for p, c in self.graph.edges
            ],
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "observation_vars": list(self._obs),
            "K": self.K,
            "max_chain_length": self.max_chain_length,
            "snapshot": self.snapshot(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BeliefGraph":
        snap = data["snapshot"]
        descriptions = {n["name"]: n["description"] for n in snap["nodes"]}
        g = cls(data["observation_vars"], descriptions, (), data["K"], data["max_chain_length"])
        for n in snap["nodes"]:
            if n["kind"] == "intermediate":
                g.graph.add_node(n["name"])
                g.node_counts[n["name"]] = n["count"]
                g.descriptions[n["name"]] = n["description"]
        for e in snap["edges"]:
            g.graph.add_edge(e["parent"], e["child"])
            g.edge_counts[(e["parent"], e["child"])] = e["count"]
        return g

    def to_prompt_text(self) -> str:
        """Structured text block: factors with counts and causal links."""
        lines = ["Causal factors behind the opponent's action (count = times confirmed by evidence):"]
        inter = sorted(self.intermediate_nodes, key=lambda n: -self.node_counts[n])
        if inter:
            for n in inter:
                lines.append(f"- {n} (confirmed {self.node_counts[n]}x): {self.descriptions[n]}")
        else:
            lines.append("- (no latent factors discovered yet)")
        lines.append("Causal links:")
        for p, c in self.graph.edges:
            count = self.edge_counts.get((p, c), 0)
            lines.append(f"- {p} -> {c} ({f'seen {count}x' if count else 'prior'})")
        return "\n".join(lines)
