from types import SimpleNamespace

import pytest

from som_kuhn.llm import (
    HashingEmbedder,
    OpenAICompatibleClient,
    complete_json,
    cosine_similarity,
    extract_json_object,
    strip_thinking,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"value": "BET"}', {"value": "BET"}),
        ('```json\n{"value": "PASS"}\n```', {"value": "PASS"}),
        ("{'value': 'BET', 'reasoning': 'x'}", {"value": "BET", "reasoning": "x"}),  # SOM single quotes
        ('Sure! Here it is: {"chains": [["a", "action"]]} Hope it helps.', {"chains": [["a", "action"]]}),
        ('prefix {"a": {"b": 1}} suffix {"c": 2}', {"a": {"b": 1}}),
        ('{"reasoning": "a } inside { a string", "value": "BET"}', {"reasoning": "a } inside { a string", "value": "BET"}),
        ('<think>{"value": "PASS"}</think>{"value": "BET"}', {"value": "BET"}),
        ('{"match": null}', {"match": None}),
    ],
)
def test_extract_json_object(text, expected):
    assert extract_json_object(text) == expected


@pytest.mark.parametrize("text", ["no json here", '["a", "b"]', '{"a": 1', "{not json}"])
def test_extract_json_object_rejects(text):
    with pytest.raises(ValueError):
        extract_json_object(text)


def test_strip_thinking():
    assert strip_thinking("<think>hmm</think>\nanswer") == "answer"
    assert strip_thinking("dangling reasoning</think> answer") == "answer"
    assert strip_thinking("plain") == "plain"


class _SeqLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def test_complete_json_retries_then_succeeds():
    llm = _SeqLLM(["garbage", '{"value": "BET"}'])
    assert complete_json(llm, [], retries=2) == {"value": "BET"}
    assert llm.calls == 2


def test_complete_json_returns_none_after_failures_and_checks_keys():
    llm = _SeqLLM(['{"other": 1}', RuntimeError("server down")])
    assert complete_json(llm, [], retries=2, required_keys=("value",)) is None
    assert llm.calls == 2


def test_hashing_embedder_is_deterministic_normalised_and_lexical():
    emb = HashingEmbedder(dim=128)
    a, b, c = emb.embed(
        [
            "opponent bets with King when not facing a bet",
            "opponent bets with King when facing a bet",
            "completely unrelated words here",
        ]
    )
    assert a == HashingEmbedder(dim=128).embed(["opponent bets with King when not facing a bet"])[0]
    assert sum(x * x for x in a) == pytest.approx(1.0)
    assert cosine_similarity(a, b) > cosine_similarity(a, c)
    assert HashingEmbedder(dim=8).embed([""])[0] == [0.0] * 8


def test_cosine_similarity():
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cosine_similarity([0, 0], [1, 1]) == 0.0
    with pytest.raises(ValueError):
        cosine_similarity([1], [1, 2])


class _FakeCompletions:
    def __init__(self, failures=0):
        self.failures = failures
        self.kwargs = []

    def create(self, **kwargs):
        self.kwargs.append(kwargs)
        if self.failures:
            self.failures -= 1
            raise ConnectionError("boom")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="<action>BET</action>"))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def _client(failures=0, **kw):
    completions = _FakeCompletions(failures)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return OpenAICompatibleClient("qwen3-8b", client=fake, retry_delay=0.0, **kw), completions


def test_openai_client_disables_qwen_thinking_and_tracks_usage():
    client, completions = _client()
    msgs = [{"role": "user", "content": "hi"}]
    assert client.complete(msgs) == "<action>BET</action>"
    client.complete(msgs)
    sent = completions.kwargs[0]
    assert sent["model"] == "qwen3-8b" and sent["messages"] == msgs
    assert sent["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert (client.usage.calls, client.usage.prompt_tokens, client.usage.completion_tokens) == (2, 20, 10)
    assert client.usage.total_tokens == 30


def test_openai_client_thinking_mode_sends_no_override():
    client, completions = _client(enable_thinking=True)
    client.complete([{"role": "user", "content": "hi"}])
    assert "extra_body" not in completions.kwargs[0]


def test_openai_client_counts_truncated_responses():
    """A thinking model that hits max_tokens returns empty content with
    finish_reason "length" (the Ollama smoke-run failure); count it."""
    responses = iter([
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None), finish_reason="length")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=800),
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2),
        ),
    ])
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: next(responses))))
    client = OpenAICompatibleClient("qwen3:4b", client=fake, retry_delay=0.0)
    assert client.complete([]) == ""
    assert client.complete([]) == "ok"
    assert (client.usage.calls, client.usage.truncated) == (2, 1)


def test_openai_client_retries_then_raises():
    client, _ = _client(failures=1, max_retries=2)
    assert client.complete([]) == "<action>BET</action>"
    assert client.usage.failures == 1
    client, _ = _client(failures=5, max_retries=2)
    with pytest.raises(RuntimeError):
        client.complete([])


def test_usage_of_several_clients_adds_up():
    from som_kuhn.llm import LLMUsage

    total = LLMUsage(1, 0, 10, 5, 1) + LLMUsage(2, 1, 20, 3, 0)
    assert (total.calls, total.failures, total.prompt_tokens, total.completion_tokens, total.truncated) == (3, 1, 30, 8, 1)
    assert total.total_tokens == 38
