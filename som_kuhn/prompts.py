"""Prompts.

* ``KUHN_RULES`` and the decision template are taken verbatim from MAGE
  (``agent_system/environments/kuhnpoker/prompt.py``, KUHN_POKER_PLAY_PROMPT).
  The proposal requires every training-free agent to share one decision
  prompt, with only the memory block varying, so baselines B0-B3 should call
  :func:`build_decision_prompt` with their own ``memory_block``.
* The SOM prompts follow ``CROMAgent`` (infer node value, reflect, extract
  causal chains, match node, describe node) with the number-game content
  replaced by Kuhn Poker content. SOM's ``step_and_task`` strings are kept as
  the ``Task:`` line of each prompt.
"""
from __future__ import annotations

import json
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence

from .kuhn import ACTION_NAMES, BET, PASS

# --------------------------------------------------------------------- MAGE
KUHN_RULES = """# Game Rules
- Kuhn Poker is a two-player card game. The deck includes only three
cards: King (K) > Queen (Q) > Jack (J).
- At the start of each game, both player_0 and player_1 place 1 chip
into the pot as a blind ante.
- Each player is dealt a private card, and the third card is set aside
unseen.
- The two players take turns acting, starting with player 0. A player
can choose to:
    - PASS: place no additional chips into the pot.
    - BET: place 1 additional chip into the pot.
- If a player chooses to <PASS> after the other player’s <BET>, the
betting player wins the pot.If both players choose to <PASS> or both players choose to <BET>, the
player with the higher card wins the pot."""

DECISION_PROMPT = """
You are an expert Kuhn Poker agent.

{rules}

# Player Information
- In each of your turns, the game state shows your private card and the betting history. You need to choose an action based on your card and the current
game state.
- You are playing as Player {agent_player_id}, opponent is Player {opponent_player_id}.

# Your Goal
Your goal is to maximize your total chips over the long run by making strategic decisions based on your private card and the betting history.

# Observation
The current state of the game is:
{observation}
{memory_block}
Now it's your turn to make a move.
- Your should first reason step-by-step about the current situation.
- Then choose ONE action: PASS or BET. Respond with the action name inside <action> </action> tag like <action>PASS</action> or <action>BET</action>.
"""


# Follow-up turn sent after a decision response without a usable action tag
# (typically step-by-step reasoning cut off at max_tokens by a small model).
# The model's partial reasoning stays in the conversation, so the MAGE prompt
# itself is unchanged and the reasoning is not thrown away.
FORCE_ACTION_PROMPT = (
    "Stop reasoning now. Based on your reasoning above, reply with ONLY your final action: "
    "<action>PASS</action> or <action>BET</action>"
)


def build_decision_prompt(agent_player: int, observation: str, memory_block: str = "") -> str:
    memory = f"\n{memory_block.strip()}\n" if memory_block.strip() else ""
    return DECISION_PROMPT.format(
        rules=KUHN_RULES,
        agent_player_id=agent_player,
        opponent_player_id=1 - agent_player,
        observation=observation,
        memory_block=memory,
    ).strip()


def parse_action(text: str) -> Optional[int]:
    """MAGE's ``kuhn_poker_projection`` (play phase): first ``<action>...</action>``
    tag, PASS -> 0, BET -> 1, else invalid (``None``). Thinking blocks are
    stripped first and the tag content is upper-cased (MAGE was case-sensitive)."""
    from .llm import strip_thinking

    text = strip_thinking(text)
    start = text.find("<action>")
    end = text.find("</action>", start + 1) if start != -1 else -1
    if start == -1 or end == -1:
        return None
    word = text[start + len("<action>") : end].strip().upper()
    return {"PASS": PASS, "BET": BET}.get(word)


# ---------------------------------------------------------------------- SOM
TASK_INFER = "Infer node value"
TASK_REFLECT = "Reflect on interaction"
TASK_EXTRACT = "Extract causal chains from reflection"
TASK_MATCH = "Match or add node"
TASK_DESCRIBE = "Generate node description"

SOM_SYSTEM_PROMPT = f"""You are a game expert who models the behaviour of an opponent in Kuhn Poker.

{KUHN_RULES}

You see the game from the agent's side. The opponent's private card is hidden, and it is only revealed if the hand ends in a showdown (nobody folds)."""


def som_messages(task: str, inquiry: str) -> List[Dict[str, str]]:
    """One system + one user message (SOM stacked several system messages,
    which Qwen chat templates do not support)."""
    return [
        {"role": "system", "content": SOM_SYSTEM_PROMPT},
        {"role": "user", "content": f"Task: {task}\n\n{inquiry.strip()}"},
    ]


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


def node_inference_inquiry(
    node: str,
    description: str,
    parent_values: Mapping[str, Any],
    examples: Sequence[Mapping[str, Any]],
    private_info: Mapping[str, Any],
    decision_context: Optional[str],
) -> str:
    private = ""
    if private_info:
        private = (
            f"Consider your private information: {_dumps(private_info)}. Use it to inform "
            "reasoning (the opponent cannot hold your card), but the opponent cannot see it."
        )
    if decision_context:
        value_rule = (
            f"{decision_context}\nThe value must be exactly \"PASS\" or \"BET\"."
        )
    else:
        value_rule = "The value is a short phrase describing this factor for the opponent's upcoming decision."
    return f"""
Your task is to infer the value of the node '{node}' (description: {description})
based on its parent nodes and their values: {_dumps(parent_values)}.
{private}
Use the following similar examples for guidance: {_dumps(list(examples))}.
Reason step-by-step about how the parents influence this node, then output the inferred value.
{value_rule}
Output ONLY a JSON object: {{"value": "inferred_value", "reasoning": "your step-by-step text"}}
"""


def action_decision_context(opponent_player: int, facing: bool) -> str:
    if facing:
        meaning = "it is facing a bet, so BET means call and PASS means fold"
    else:
        meaning = "it is not facing a bet, so BET means bet and PASS means check"
    return f"The opponent (Player {opponent_player}) is about to act; {meaning}."


def reflection_inquiry(
    node_descriptions: Mapping[str, str],
    graph_links: str,
    hand_summary: str,
    decisions: Sequence[Mapping[str, Any]],
    recent_hands: Sequence[str],
) -> str:
    recent = "\n".join(f"- {h}" for h in recent_hands) or "- (none)"
    decision_lines = "\n".join(
        f"{i}. Observation values when the opponent acted: {_dumps(d['observation'])}\n"
        f"   Predicted opponent action: {d['predicted']}. Actual opponent action: {d['actual']}."
        for i, d in enumerate(decisions, 1)
    )
    return f"""
Your task is to reflect on the opponent's actions in the hand that just finished.
Node Descriptions: {_dumps(dict(node_descriptions))} (use these to understand the meaning of each variable).
Current causal belief about the opponent:
{graph_links}

Hand summary: {hand_summary}
Opponent decisions in this hand:
{decision_lines}

Earlier hands (most recent last):
{recent}

Analyze these actions to see if they reveal any new strategies or beliefs of the opponent.
Focus on how the observation variables influence its action (e.g. which cards it bets, calls or folds with, and how it reacts to the betting).
Hypothesize causal links in natural language, using general node names like 'opponent_bet_rate_by_card' -> 'estimated_opponent_card_strength' -> 'action'.
Be concise: at most 200 words, no restating of the rules or the hand summary.
"""


def extraction_inquiry(
    reflection_text: str,
    observation_vars: Sequence[str],
    existing_intermediate: Sequence[str],
    max_chains: int,
) -> str:
    existing = list(existing_intermediate) or "none yet"
    return f"""
Your task is to parse the following reflection text and extract causal chains that explain the opponent's action.
A causal chain is a sequence starting from an observation variable, optionally through ONE intermediate node, and ending with 'action'.

Guidelines:
- Start with known observation variables: {list(observation_vars)}. Use simplified terms from text for nodes.
- Existing intermediate nodes: {existing}. Reuse an existing name when the concept is the same.
- Chains must be 2 or 3 nodes: [obs, 'action'] or [obs, intermediate, 'action']. Keep simple; no sub-decomposition or extra reflection.
- Extract at most {max_chains} chains; prioritize most prominent in text.
- Limit to at most 1 unique intermediate node across all chains.
- If no clear chains fit, output {{"chains": []}}.

Example 1: Text "betting_history influences action" -> {{"chains": [["betting_history", "action"]]}}
Example 2: Text "opponent_bet_rate_by_card -> estimated_opponent_card_strength -> action; opponent_fold_rate -> action" -> {{"chains": [["opponent_bet_rate_by_card", "estimated_opponent_card_strength", "action"], ["opponent_fold_rate", "action"]]}}

Now, parse this reflection text: {reflection_text}

Output ONLY a JSON object like {{"chains": [["betting_history", "action"]]}}. No extra text or code blocks.
"""


def match_inquiry(
    new_node: str, candidates: Mapping[str, str], observation_vars: Collection[str] = ()
) -> str:
    """Prompt for deciding whether ``new_node`` names an existing node.

    Candidates are shown in two labelled groups, because the two kinds need
    different rules: an observation variable is a measured quantity, and a node
    *inferred from* it is a different (hidden) node. The original SOM prompt
    listed everything together, and the 4B model merged the hidden factor
    'estimated_opponent_card_strength' into the observation
    'opponent_card_at_showdown' (smoke run, 2026-12-23)."""
    observations = {n: d for n, d in candidates.items() if n in observation_vars}
    hidden = {n: d for n, d in candidates.items() if n not in observation_vars}
    return f"""
Your task is to decide whether the new node '{new_node}' names exactly the same concept as one of the existing nodes below.

Existing nodes are of two kinds:
1. Observation variables: quantities measured directly from the game record. {_dumps(observations) if observations else "(none)"}
2. Hidden factors: unobserved properties of the opponent that were inferred earlier. {_dumps(hidden) if hidden else "(none)"}

Rules:
- Match an observation variable ONLY if the new node is a rewording of that same measured quantity.
  Example: 'opponent_fold_frequency' matches 'opponent_fold_rate'.
- Something estimated or inferred FROM an observation is a hidden factor, NOT the observation itself.
  Example: 'likely_opponent_hand' is inferred from revealed cards and bet rates, so it does NOT match 'opponent_card_at_showdown' or 'opponent_bet_rate_by_card'.
- Match a hidden factor if both describe the same unobserved property, even with different wording.
  Example: 'bluff_tendency' matches 'bluffing_frequency'; 'fear_of_losing_chips' does NOT match 'bluffing_frequency'.
- If no existing node is the same concept, or you are unsure, output null.

Output ONLY the JSON object: {{"match": "exact_existing_node_name"}} or {{"match": null}}. Use double quotes, no extra text.
"""


# Two-step matching (2026-12-30). The 4B model's errors with the single prompt
# suggested it mixes two judgements; these prompts ask them one at a time:
# step 1 decides the KIND of the new node, step 2 matches only within that kind.
TASK_KIND = "Classify node kind"
KIND_MEASURED, KIND_HIDDEN = "measured", "hidden"


def kind_inquiry(new_node: str, observations: Mapping[str, str]) -> str:
    """Step 1: is ``new_node`` a measured quantity or a hidden property?"""
    return f"""
Your task is to decide what kind of thing the node '{new_node}' is, in a model of a Kuhn Poker opponent.

- "measured": a quantity read or counted directly from the game record, such as the betting so far, cards revealed at showdown, the agent's own card or chip results, or how often the opponent did something. The quantities this system measures are: {_dumps(dict(observations))}
- "hidden": an unobserved property of the opponent that can only be inferred, such as a tendency, a trait, a strategy, or an estimate of something it does not reveal.

Something estimated or inferred FROM measured data is "hidden", even if its name mentions cards or rates.
Examples: 'number_of_hands_played' -> measured; 'opponent_confidence' -> hidden; 'guessed_opponent_card' -> hidden.

Output ONLY the JSON object: {{"kind": "measured"}} or {{"kind": "hidden"}}. Use double quotes, no extra text.
"""


def observation_match_inquiry(new_node: str, observations: Mapping[str, str]) -> str:
    """Step 2 for a measured node: strict, same measurement only."""
    return f"""
Your task is to decide whether the measured quantity '{new_node}' is exactly the same measurement as one of these observation variables:
{_dumps(dict(observations))}

- It must measure the same thing, possibly worded differently. Example: 'opponent_fold_frequency' is the same as 'opponent_fold_rate'.
- A related but different measurement is not the same. Example: 'number_of_showdowns' is not 'opponent_card_at_showdown'.
- If none is the same measurement, output null.

Output ONLY the JSON object: {{"match": "exact_variable_name"}} or {{"match": null}}. Use double quotes, no extra text.
"""


def hidden_match_inquiry(new_node: str, hidden: Mapping[str, str]) -> str:
    """Step 2 for a hidden node: same property in any wording."""
    return f"""
Your task is to decide whether the hidden property '{new_node}' of the opponent is the same concept as one of these existing hidden factors:
{_dumps(dict(hidden))}

- Different words for the same property ARE the same concept. Use the descriptions, not just the names.
  Example: 'bluff_tendency' is the same as 'bluffing_frequency'.
- A different behaviour, trait or estimate is NOT the same concept, even if related.
  Example: 'fear_of_losing_chips' is not 'bluffing_frequency'.
- If none is the same concept, output null.

Output ONLY the JSON object: {{"match": "exact_factor_name"}} or {{"match": null}}. Use double quotes, no extra text.
"""


def description_inquiry(new_node: str, chain: Sequence[str]) -> str:
    return (
        f"For new node '{new_node}' in causal chain {list(chain)} explaining the opponent's action, "
        'generate a concise description. Output ONLY JSON: {"description": "text"}'
    )


def format_som_memory(
    predictions: Optional[Mapping[int, str]],
    graph_text: Optional[str] = None,
) -> str:
    """Decision-prompt memory block for the SOM agent.

    ``predictions`` maps each agent action that hands the turn to the opponent
    to the predicted opponent response (SOM's "expert predictions"); ``None``
    omits the prediction section. ``graph_text`` is the serialised belief graph."""
    lines = ["# Opponent Model"]
    if predictions is not None:
        lines.append("A game expert who models this opponent from past hands predicts:")
        if predictions:
            for action in sorted(predictions):
                lines.append(
                    f"- If you {ACTION_NAMES[action]}, the opponent is predicted to {predictions[action]}."
                )
        else:
            lines.append("- Your action ends the hand, so there is no opponent response to predict.")
    if graph_text:
        if len(lines) > 1:
            lines.append("")
        lines.append(graph_text)
    return "\n".join(lines)
