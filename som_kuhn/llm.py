"""LLM and embedding backends plus JSON-output helpers.

Replaces SOM's ``response.py`` (multi-provider async OpenAI wrapper keyed by
``api_key.py``). The proposal serves Qwen3 locally, so the default backend is
any OpenAI-compatible endpoint (vLLM, SGLang, Ollama, LM Studio). Everything
the agent needs is behind two small protocols so tests can inject fakes.
"""
from __future__ import annotations

import json
import logging
import math
import re
import time
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence

logger = logging.getLogger(__name__)

Message = Dict[str, str]


class LLMClient(Protocol):
    def complete(self, messages: List[Message]) -> str:
        """Return the assistant text for a chat ``messages`` list."""


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        """Return one vector per input text."""


@dataclass
class LLMUsage:
    calls: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: int = 0  # responses cut off at max_tokens (finish_reason == "length")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def __add__(self, other: "LLMUsage") -> "LLMUsage":
        """Combine usage of several clients (e.g. the main and matcher clients)."""
        return LLMUsage(
            self.calls + other.calls,
            self.failures + other.failures,
            self.prompt_tokens + other.prompt_tokens,
            self.completion_tokens + other.completion_tokens,
            self.truncated + other.truncated,
        )


class OpenAICompatibleClient:
    """Chat-completions client for an OpenAI-compatible server.

    ``enable_thinking=False`` sends Qwen3's ``chat_template_kwargs`` switch for
    non-thinking mode (as planned in the proposal); servers that do not know
    the field ignore it. Token usage is accumulated in :attr:`usage`.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 800,
        enable_thinking: bool = False,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        client: Any = None,
    ) -> None:
        if client is None:
            import openai  # optional dependency, only needed for real runs

            client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self._client = client
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.usage = LLMUsage()

    def complete(self, messages: List[Message]) -> str:
        kwargs: Dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )
        if not self.enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.chat.completions.create(**kwargs)
                self.usage.calls += 1
                usage = getattr(resp, "usage", None)
                if usage is not None:
                    self.usage.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
                    self.usage.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
                choice = resp.choices[0]
                if getattr(choice, "finish_reason", None) == "length":
                    # Usually a thinking model reasoning until max_tokens (e.g.
                    # Ollama ignores chat_template_kwargs), leaving no answer.
                    self.usage.truncated += 1
                return choice.message.content or ""
            except Exception as exc:  # network / server errors
                last_error = exc
                self.usage.failures += 1
                logger.warning("LLM call failed (%d/%d): %s", attempt, self.max_retries, exc)
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts") from last_error


class OpenAICompatibleEmbedder:
    """Embeddings from an OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        client: Any = None,
    ) -> None:
        if client is None:
            import openai

            client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self._client = client
        self.model = model

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        resp = self._client.embeddings.create(model=self.model, input=list(texts))
        return [list(d.embedding) for d in resp.data]


class HashingEmbedder:
    """Deterministic bag-of-tokens embedding (feature hashing, L2-normalised).

    Offline fallback when no embedding model is served, and the embedder used
    in tests. It captures lexical overlap only; use a real embedding model for
    the main experiments.
    """

    _TOKEN = re.compile(r"[a-z0-9]+")

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = self._TOKEN.findall(text.lower())
        features = tokens + [f"{a}|{b}" for a, b in zip(tokens, tokens[1:])]
        for feat in features:
            h = zlib.crc32(feat.encode("utf-8"))
            vec[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vectors must have the same length")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove Qwen3-style ``<think>...</think>`` blocks (also an unopened
    trailing ``</think>``, as some servers drop the opening tag)."""
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def extract_json_object(text: str) -> Dict[str, Any]:
    """Port of SOM's ``CROMAgent.extract_json_from_text``.

    Strips code fences (and thinking blocks), converts single-quoted JSON
    when no double quotes are present, then tries the whole text and finally
    the first balanced ``{...}`` block. Only dicts are accepted.
    """
    text = strip_thinking(text)
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```", "", text).strip()
    if "'" in text and '"' not in text:
        text = text.replace("'", '"')

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in response")
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(text[start : i + 1])
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON object: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise ValueError("Extracted JSON is not an object")
                return parsed
    raise ValueError("Unbalanced JSON object in response")


def complete_json(
    llm: LLMClient,
    messages: List[Message],
    retries: int = 2,
    required_keys: Sequence[str] = (),
) -> Optional[Dict[str, Any]]:
    """SOM's ``call_and_extract_with_retry``: call + parse up to ``retries``
    times. Returns ``None`` (SOM returned ``{}``) when every attempt fails so
    callers can count parse failures."""
    for attempt in range(1, max(1, retries) + 1):
        try:
            obj = extract_json_object(llm.complete(messages))
            missing = [k for k in required_keys if k not in obj]
            if missing:
                raise ValueError(f"Missing keys {missing}")
            return obj
        except Exception as exc:
            logger.info("JSON completion attempt %d failed: %s", attempt, exc)
    return None
