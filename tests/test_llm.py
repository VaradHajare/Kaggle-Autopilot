"""LLM client: JSON parsing, retry-once, fallback, token accounting."""

from __future__ import annotations

import pytest

from agent.errors import LLMAuthError, LLMQuotaError
from agent.llm import LLMClient, classify_llm_error
from tests.conftest import ApiStatusError, FakeAnthropic, FakeAnthropicRaising


def test_call_json_parses_and_counts_tokens():
    client = LLMClient(api_key="t", client=FakeAnthropic('{"a": 1}'))
    res = client.call_json(system="s", user="u", run_state_json="{}", default={})
    assert res.data == {"a": 1}
    assert res.fell_back is False
    assert res.tokens_in == 10 and res.tokens_out == 5
    assert client.total_tokens_in == 10


def test_call_json_falls_back_on_bad_json():
    client = LLMClient(api_key="t", client=FakeAnthropic("not json at all"))
    res = client.call_json(system="s", user="u", run_state_json="{}", default={"fallback": True})
    assert res.fell_back is True
    assert res.data == {"fallback": True}
    # Two attempts were made -> tokens counted twice.
    assert res.tokens_out == 10


def test_check_credentials_ok():
    client = LLMClient(api_key="t", client=FakeAnthropic("ok"))
    assert client.check_credentials() is True


# ----------------------------------------------------- error classification
def test_classify_auth_by_status_code():
    err = classify_llm_error(
        ApiStatusError("nope", 401), provider="anthropic", key_env="ANTHROPIC_API_KEY"
    )
    assert isinstance(err, LLMAuthError)
    assert "ANTHROPIC_API_KEY" in (err.remediation or "")


def test_classify_quota_by_status_code():
    err = classify_llm_error(
        ApiStatusError("nope", 429), provider="gemini", key_env="GEMINI_API_KEY"
    )
    assert isinstance(err, LLMQuotaError)


def test_classify_auth_and_quota_by_phrase():
    auth = classify_llm_error(
        Exception("invalid x-api-key"), provider="anthropic", key_env="K"
    )
    quota = classify_llm_error(
        Exception("429 RESOURCE_EXHAUSTED quota"), provider="gemini", key_env="K"
    )
    assert isinstance(auth, LLMAuthError)
    assert isinstance(quota, LLMQuotaError)


def test_classify_unknown_returns_none():
    assert classify_llm_error(Exception("weird"), provider="x", key_env="Y") is None


# ----------------------------------------------------- in-call error handling
def test_call_json_auth_error_is_fatal_and_not_retried():
    sleeps: list = []
    fake = FakeAnthropicRaising(ApiStatusError("invalid x-api-key", 401))
    client = LLMClient(api_key="t", client=fake, sleep=sleeps.append)
    with pytest.raises(LLMAuthError):
        client.call_json(system="s", user="u", run_state_json="{}", default={})
    assert len(fake.calls) == 1  # auth failures are not retried
    assert sleeps == []


def test_call_json_quota_error_retries_then_raises_fatal():
    sleeps: list = []
    fake = FakeAnthropicRaising(ApiStatusError("429 RESOURCE_EXHAUSTED", 429))
    client = LLMClient(api_key="t", client=fake, sleep=sleeps.append)
    with pytest.raises(LLMQuotaError):
        client.call_json(system="s", user="u", run_state_json="{}", default={})
    assert len(fake.calls) == 3  # 3 attempts with backoff
    assert len(sleeps) == 2


# ----------------------------------------------------- structured output
class _RecordingMessages:
    def __init__(self, content):
        self.content = content
        self.calls: list = []

    def create(self, **kwargs):
        from types import SimpleNamespace
        self.calls.append(kwargs)
        return SimpleNamespace(content=self.content,
                               usage=SimpleNamespace(input_tokens=1, output_tokens=1))


def test_anthropic_schema_uses_forced_tool_and_reads_tool_input():
    from types import SimpleNamespace

    from agent.llm import EnsembleChoice
    msgs = _RecordingMessages([SimpleNamespace(type="tool_use",
                                               input={"method": "stacking"})])
    client = LLMClient(api_key="t", client=SimpleNamespace(messages=msgs))
    res = client.call_json(system="s", user="u", run_state_json="{}", default={},
                           schema=EnsembleChoice)
    assert res.data["method"] == "stacking" and not res.fell_back
    call = msgs.calls[0]
    assert call["tool_choice"] == {"type": "tool", "name": "respond"}
    assert call["tools"][0]["input_schema"]["properties"]["method"]


def test_schema_validation_failure_falls_back():
    from agent.llm import EnsembleChoice
    client = LLMClient(api_key="t", client=FakeAnthropic('{"method": "blend-everything"}'))
    res = client.call_json(system="s", user="u", run_state_json="{}",
                           default={"method": "weighted_average"}, schema=EnsembleChoice)
    assert res.fell_back is True
    assert res.data == {"method": "weighted_average"}


def test_schema_accepts_bare_list_for_single_list_field():
    from agent.llm import ModelPlan
    client = LLMClient(api_key="t", client=FakeAnthropic(
        '[{"model": "LGBMClassifier", "priority": 1}]'))
    res = client.call_json(system="s", user="u", run_state_json="{}", default=[],
                           schema=ModelPlan)
    assert res.data["models"][0]["model"] == "LGBMClassifier"


def test_schema_rejected_by_provider_retries_without_it():
    from types import SimpleNamespace

    from agent.llm import EnsembleChoice

    class Picky:
        def __init__(self):
            self.calls: list = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            if "tools" in kwargs:
                raise ValueError("400 invalid input_schema")
            return SimpleNamespace(content=[SimpleNamespace(text='{"method": "none"}')],
                                   usage=SimpleNamespace(input_tokens=1, output_tokens=1))

    msgs = Picky()
    client = LLMClient(api_key="t", client=SimpleNamespace(messages=msgs), sleep=lambda s: None)
    res = client.call_json(system="s", user="u", run_state_json="{}", default={},
                           schema=EnsembleChoice)
    assert res.data["method"] == "none"
    assert "tools" in msgs.calls[0] and "tools" not in msgs.calls[1]


def test_heuristic_llm_returns_defaults_without_key():
    from agent.llm import HeuristicLLM
    llm = HeuristicLLM()
    assert llm.requires_api_key is False and llm.check_credentials()
    res = llm.call_json(system="s", user="u", run_state_json="{}", default={"x": 1})
    assert res.data == {"x": 1} and res.fell_back
    assert llm.total_tokens_in == 0
