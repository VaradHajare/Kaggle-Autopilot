"""LLM clients — provider-agnostic.

Every call: passes RunState context as JSON in the system prompt, enforces
JSON-only output, retries once on parse or validation failure, then falls back
to a caller-supplied default. Token usage is accumulated and reported.

Structured output: when the caller passes a Pydantic `schema`, the provider is
asked for output matching its JSON schema natively (Gemini
`response_json_schema`, Anthropic forced tool use) and the reply is validated
against the model before it is returned. If a provider rejects the schema
itself, the call is retried once without it (prompt-level JSON enforcement).

Providers:
  - GeminiLLM     (Google AI Studio; default)
  - LLMClient     (Anthropic; set llm_provider to "anthropic")
  - HeuristicLLM  (no model: every decision is the caller's deterministic
                   default; the "heuristics only" ablation, `--no-llm`)

All share BaseLLM.call_json; only `_raw_call` / `check_credentials` differ.
The underlying SDK client is injectable so tests run without a key.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any, Literal, get_origin

from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from agent.errors import AgentFatalError, LLMAuthError, LLMQuotaError
from agent.memory import FEOperation, ModelCandidate
from agent.retry import with_retries


# ----------------------------------------------------------------- response schemas
class FEPlan(BaseModel):
    """Phase 3 feature-engineering plan."""

    operations: list[FEOperation] = Field(default_factory=list)


class ModelPlan(BaseModel):
    """Phase 4 ranked model list."""

    models: list[ModelCandidate] = Field(default_factory=list)


class EnsembleChoice(BaseModel):
    """Phase 6 blending decision."""

    method: Literal["weighted_average", "rank_average", "stacking", "none"] | None = None
    rationale: str = ""


def _validate(schema: type[BaseModel], data: Any) -> Any:
    """Validate `data` against `schema`, returning plain JSON-able data.

    A bare list is accepted for a schema with a single list field (models often
    return `[...]` instead of `{"operations": [...]}`) and wrapped into it.
    Raises ValidationError when the reply does not fit.
    """
    if isinstance(data, list):
        list_fields = [
            name for name, f in schema.model_fields.items() if get_origin(f.annotation) is list
        ]
        if len(schema.model_fields) == 1 and len(list_fields) == 1:
            data = {list_fields[0]: data}
    return schema.model_validate(data).model_dump(mode="json")

JSON_SUFFIX = (
    "You must respond ONLY with valid JSON. No preamble, no markdown fences, "
    'no explanation. If you cannot produce valid JSON, respond with '
    '{"error": "<reason>"}.'
)

_AUTH_MARKERS = (
    "authentication", "invalid x-api-key", "invalid api key",
    "api key not valid", "unauthorized", "permission_denied", "permission denied",
)
_QUOTA_MARKERS = (
    "resource_exhausted", "rate limit", "ratelimit",
    "quota", "too many requests",
)


def classify_llm_error(
    exc: Exception, *, provider: str, key_env: str
) -> AgentFatalError | None:
    """Map a provider SDK exception to a fatal AgentError, or None if unrecognized.

    Classification prefers the exception's HTTP status code (401 -> auth,
    429 -> quota) and falls back to well-known phrase markers in the message so
    it works across the Gemini and Anthropic SDKs without importing their
    private error types.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    text = str(exc).lower()

    is_auth = status == 401 or any(m in text for m in _AUTH_MARKERS)
    is_quota = status == 429 or any(m in text for m in _QUOTA_MARKERS)

    if is_auth:
        return LLMAuthError(
            f"{provider} API authentication failed.",
            remediation=f"Verify {key_env} in .env is a valid, active key.",
        )
    if is_quota:
        return LLMQuotaError(
            f"{provider} API quota or rate limit exhausted.",
            remediation=(
                f"Wait for the {provider} quota to reset, raise the tier, or set "
                "LLM_PROVIDER to the other backend in .env."
            ),
        )
    return None


class LLMResult:
    """Parsed JSON plus token accounting for one call."""

    def __init__(self, data: Any, tokens_in: int, tokens_out: int, *, fell_back: bool):
        self.data = data
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.fell_back = fell_back


def _strip_fences(text: str) -> str:
    """Drop a leading ```json / ``` fence and trailing ``` if present."""
    t = text.strip()
    if t.startswith("```"):
        nl = t.find("\n")
        t = t[nl + 1 :] if nl != -1 else t[3:]
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


class BaseLLM:
    """Shared JSON-call orchestration. Subclasses implement `_raw_call`."""

    # False for HeuristicLLM: bootstrap skips the LLM credential checks.
    requires_api_key = True

    def __init__(
        self,
        *,
        model: str,
        max_tokens: int,
        provider: str = "llm",
        key_env: str = "LLM_API_KEY",
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.provider = provider
        self.key_env = key_env
        self._sleep = sleep
        self.total_tokens_in = 0
        self.total_tokens_out = 0

    def _guarded_raw_call(
        self, *, system: str, user: str, max_tokens: int,
        json_schema: dict | None = None,
    ) -> tuple[str, int, int]:
        """`_raw_call` with provider-error classification and bounded retry.

        Auth failures raise immediately (no point retrying a bad key); quota /
        rate / transient failures retry with backoff, then surface as a
        classified fatal error. Both are subclasses of AgentFatalError, so the
        CLI prints remediation and exits 1 instead of dumping a traceback.
        """
        schema_box = {"schema": json_schema}

        def attempt() -> tuple[str, int, int]:
            try:
                return self._raw_call(system=system, user=user, max_tokens=max_tokens,
                                      json_schema=schema_box["schema"])
            except (LLMAuthError, LLMQuotaError):
                raise
            except Exception as exc:  # noqa: BLE001
                fatal = classify_llm_error(
                    exc, provider=self.provider, key_env=self.key_env
                )
                if fatal is not None:
                    raise fatal from exc
                if schema_box["schema"] is not None:
                    # The provider may reject the schema itself (unsupported
                    # keyword, older model): drop native structured output and
                    # rely on prompt-level JSON plus local validation.
                    logger.warning("{} rejected the response schema ({}); retrying "
                                   "without it.", self.provider, exc)
                    schema_box["schema"] = None
                raise

        return with_retries(
            attempt,
            sleep=self._sleep,
            label=f"{self.provider} LLM call",
            retry_on=lambda exc: not isinstance(exc, LLMAuthError),
        )

    def call_json(
        self,
        *,
        system: str,
        user: str,
        run_state_json: str,
        default: Any,
        max_tokens: int | None = None,
        schema: type[BaseModel] | None = None,
    ) -> LLMResult:
        """Make a JSON-enforced call. With `schema`, request native structured
        output and validate the reply against it. Retry once with a stricter
        nudge on parse/validation failure, then fall back to `default` and log."""
        full_system = f"{system}\n\nRUN_STATE:\n{run_state_json}\n\n{JSON_SUFFIX}"
        attempts = [user, f"{user}\n\nReturn STRICTLY valid JSON only."]
        json_schema = schema.model_json_schema() if schema is not None else None
        last_text = ""
        t_in = t_out = 0
        for i, prompt in enumerate(attempts):
            text, ti, to = self._guarded_raw_call(
                system=full_system, user=prompt, max_tokens=max_tokens or self.max_tokens,
                json_schema=json_schema,
            )
            t_in += ti
            t_out += to
            last_text = text
            try:
                data = json.loads(_strip_fences(text))
                if schema is not None:
                    data = _validate(schema, data)
                return LLMResult(data, t_in, t_out, fell_back=False)
            except (json.JSONDecodeError, TypeError, ValidationError):
                if i == 0:
                    logger.warning("LLM returned invalid JSON; retrying with stricter prompt.")
        logger.error("LLM JSON parse failed twice; using fallback default. Last: {}",
                     last_text[:200])
        return LLMResult(default, t_in, t_out, fell_back=True)

    def _raw_call(
        self, *, system: str, user: str, max_tokens: int, json_schema: dict | None = None,
    ) -> tuple[str, int, int]:
        raise NotImplementedError

    def check_credentials(self) -> bool:
        raise NotImplementedError


# ----------------------------------------------------------------- heuristics only
class HeuristicLLM(BaseLLM):
    """No model at all: every call returns the caller's deterministic default.

    Running the pipeline with this client (`agent run --no-llm`) is the
    "heuristics only" column of the README's ablation: the difference against a
    normal run is the measured contribution of the LLM decisions."""

    requires_api_key = False

    def __init__(self) -> None:
        super().__init__(model="heuristic", max_tokens=0, provider="heuristic",
                         key_env="")

    def call_json(self, *, system: str, user: str, run_state_json: str, default: Any,
                  max_tokens: int | None = None,
                  schema: type[BaseModel] | None = None) -> LLMResult:
        return LLMResult(default, 0, 0, fell_back=True)

    def check_credentials(self) -> bool:
        return True


# ----------------------------------------------------------------- Gemini
class GeminiLLM(BaseLLM):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = "gemini-2.5-flash",
        max_tokens: int = 8192,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            model=model, max_tokens=max_tokens,
            provider="gemini", key_env="GEMINI_API_KEY", sleep=sleep,
        )
        self._client = client
        self._api_key = api_key

    @property
    def client(self) -> Any:
        if self._client is None:
            from google import genai  # noqa: PLC0415

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def check_credentials(self) -> bool:
        try:
            self._raw_call(system="Reply with a JSON object.", user="ok", max_tokens=16)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("Gemini credential check failed: {}", exc)
            return False

    def _raw_call(
        self, *, system: str, user: str, max_tokens: int, json_schema: dict | None = None,
    ) -> tuple[str, int, int]:
        config: dict[str, Any] = {
            "system_instruction": system,
            "max_output_tokens": max_tokens,
            "response_mime_type": "application/json",
            "temperature": 0,
        }
        if json_schema is not None:
            config["response_json_schema"] = json_schema
        resp = self.client.models.generate_content(
            model=self.model, contents=user, config=config
        )
        text = getattr(resp, "text", "") or ""
        usage = getattr(resp, "usage_metadata", None)
        ti = int(getattr(usage, "prompt_token_count", 0) or 0)
        to = int(getattr(usage, "candidates_token_count", 0) or 0)
        self.total_tokens_in += ti
        self.total_tokens_out += to
        return text, ti, to


# ----------------------------------------------------------------- Anthropic
class LLMClient(BaseLLM):
    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 8192,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(
            model=model, max_tokens=max_tokens,
            provider="anthropic", key_env="ANTHROPIC_API_KEY", sleep=sleep,
        )
        self._client = client
        self._api_key = api_key

    @property
    def client(self) -> Any:
        if self._client is None:
            import anthropic  # noqa: PLC0415

            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    def check_credentials(self) -> bool:
        try:
            self._raw_call(system="Reply with the single character: ok",
                           user="ok", max_tokens=8)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.error("Anthropic credential check failed: {}", exc)
            return False

    def _raw_call(
        self, *, system: str, user: str, max_tokens: int, json_schema: dict | None = None,
    ) -> tuple[str, int, int]:
        kwargs: dict[str, Any] = {}
        if json_schema is not None:
            # Forced tool use: the reply is the tool input, already JSON that
            # matches the schema.
            kwargs["tools"] = [{
                "name": "respond",
                "description": "Return the answer in the required structure.",
                "input_schema": json_schema,
            }]
            kwargs["tool_choice"] = {"type": "tool", "name": "respond"}
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            **kwargs,
        )
        blocks = list(getattr(resp, "content", []) or [])
        tool_inputs = [getattr(b, "input", None) for b in blocks
                       if getattr(b, "type", None) == "tool_use"]
        if tool_inputs and tool_inputs[0] is not None:
            text = json.dumps(tool_inputs[0])
        else:
            text = "".join(getattr(block, "text", "") for block in blocks)
        usage = getattr(resp, "usage", None)
        ti = int(getattr(usage, "input_tokens", 0) or 0)
        to = int(getattr(usage, "output_tokens", 0) or 0)
        self.total_tokens_in += ti
        self.total_tokens_out += to
        return text, ti, to


# ----------------------------------------------------------------- factory
def build_llm(settings: Any) -> BaseLLM:
    """Construct the LLM client for the configured provider."""
    if settings.llm_provider == "gemini":
        return GeminiLLM(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            max_tokens=settings.agent_max_tokens,
        )
    return LLMClient(
        api_key=settings.anthropic_api_key,
        model=settings.agent_model,
        max_tokens=settings.agent_max_tokens,
    )
