"""Asynchronous OpenAI-compatible LLM client with concurrency limiting, exponential backoff,
and deterministic SHA256 SQLite response caching for PrismCI experiments.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel, Field
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default_config.yaml"
DEFAULT_CACHE_DB_PATH = PROJECT_ROOT / "outputs" / "cache" / "llm_response_cache.sqlite"



def load_project_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load global YAML experiment configuration with explicit UTF-8 encoding."""
    if not config_path.exists():
        return {}
    raw_text = config_path.read_text(encoding="utf-8")
    return yaml.safe_load(raw_text) or {}


class ToolCallItem(BaseModel):
    """Structured representation of a single LLM function/tool call."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = "{}"


class LLMResponse(BaseModel):
    """Unified structured response returned by AsyncLLMClient."""

    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCallItem] = Field(default_factory=list)
    finish_reason: str | None = None
    model: str
    resolved_api_model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    api_latency_ms: float = 0.0
    local_elapsed_ms: float = 0.0
    original_api_latency_ms: float = 0.0
    cached: bool = False
    cache_key: str = ""

    def to_assistant_message(self) -> dict[str, Any]:
        """Convert this response into an OpenAI-compatible assistant message dict for multi-turn ReAct."""
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": self.content if self.content is not None else "",
        }
        if self.reasoning_content is not None:
            msg["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.raw_arguments,
                    },
                }
                for tc in self.tool_calls
            ]
        return msg


@dataclass
class EndpointConfig:
    """Resolved API endpoint credentials and provider model identifier."""

    canonical_name: str
    api_model: str
    api_key: str
    base_url: str
    omit_temperature: bool = False
    extra_body: dict[str, Any] | None = None
    min_max_tokens: int = 0
    provider_max_concurrency: int = 16


def resolve_model_endpoint(model_name: str | None = None) -> EndpointConfig:
    """Map canonical paper model names (e.g., 'Gemini-4-Hydrogen', 'GPT-6.2-Sol',
    'Claude-Sonnet-5.5', 'GPT-5.6-Sol', 'Claude-Haiku-5.5', 'DeepSeek-V3')
    to concrete OpenAI-compatible API endpoints set by explicit environment variables.
    """
    if os.environ.get("PRISMCI_ENABLE_LIVE") != "1":
        raise RuntimeError("Live inference disabled. See README.md.")

    canonical = (model_name or os.getenv("PRISMCI_DEFAULT_MODEL") or "DeepSeek-V4.1-Flash").strip()
    lower_name = canonical.lower()

    omit_temp = False
    extra_body: dict[str, Any] | None = None
    min_max_toks = 0
    prov_conc = 18

    if lower_name in {"deepseek-v3", "deepseek-chat", "deepseek"}:
        api_key = os.getenv("PRISMCI_DEEPSEEK_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_DEEPSEEK_BASE_URL", "").strip()
        api_model = os.getenv("PRISMCI_MODEL_ID_DEEPSEEK_V3", "").strip()
        prov_conc = 18
    elif lower_name in {"deepseek-v4.1-flash", "deepseek-flash", "deepseek-v4-flash"}:
        api_key = os.getenv("PRISMCI_DEEPSEEK_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_DEEPSEEK_BASE_URL", "").strip()
        api_model = os.getenv("PRISMCI_MODEL_ID_DEEPSEEK_FLASH", "").strip()
        extra_body = {"thinking": {"type": "disabled"}}
        min_max_toks = 2400
        prov_conc = 20
    elif lower_name in {"deepseek-v4-pro", "deepseek-pro", "deepseek-r1-distill-32b", "deepseek-r1"}:
        api_key = os.getenv("PRISMCI_DEEPSEEK_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_DEEPSEEK_BASE_URL", "").strip()
        api_model = os.getenv("PRISMCI_MODEL_ID_DEEPSEEK_PRO", "").strip()
        min_max_toks = 8192
        prov_conc = 18
    elif lower_name in {"gpt-6.2-sol", "6.2-sol", "gpt-6.2", "gpt-4o", "openai/gpt-4o"}:
        api_key = os.getenv("PRISMCI_GPT_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_GPT_BASE_URL", "").strip()
        api_model = os.getenv("PRISMCI_MODEL_ID_GPT_6_2_SOL", "").strip() if "6.2" in lower_name or api_key else "gpt-4o"
        min_max_toks = 2400
        prov_conc = 14
    elif lower_name in {"gpt-5.6-sol", "5.6-sol", "gpt-5.6", "gpt-6", "gpt-6.1-terra", "gpt-6.2-astra"}:
        api_key = os.getenv("PRISMCI_GPT_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_GPT_BASE_URL", "").strip()
        api_model = lower_name
        min_max_toks = 2400
        prov_conc = 6
    elif lower_name in {"gemini-4-hydrogen", "gemini-4-neon", "gemini-2.5-flash"}:
        api_key = os.getenv("PRISMCI_GEMINI_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_GEMINI_BASE_URL", "").strip()
        api_model = lower_name if lower_name != "gemini-4-hydrogen" else os.getenv("PRISMCI_MODEL_ID_GEMINI_4_HYDROGEN", "").strip()
        min_max_toks = 2400
        prov_conc = 16
    elif lower_name in {"claude-sonnet-5.5", "claude-sonnet-5-5"}:
        api_key = os.getenv("PRISMCI_CLAUDE_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_CLAUDE_BASE_URL", "").strip()
        api_model = os.getenv("PRISMCI_MODEL_ID_CLAUDE_SONNET_5_5", "").strip()
        omit_temp = True
        min_max_toks = 8192
        prov_conc = 10
    elif lower_name in {"claude-haiku-5.5", "claude-haiku-5-5"}:
        api_key = os.getenv("PRISMCI_CLAUDE_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_CLAUDE_BASE_URL", "").strip()
        api_model = "claude-haiku-5-5"
        omit_temp = True
        min_max_toks = 8192
        prov_conc = 10
    elif lower_name in {"claude-opus-5.5", "claude-opus-5-5"}:
        api_key = os.getenv("PRISMCI_CLAUDE_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_CLAUDE_BASE_URL", "").strip()
        api_model = os.getenv("PRISMCI_MODEL_ID_CLAUDE_OPUS_5_5", "").strip()
        omit_temp = True
        min_max_toks = 8192
        prov_conc = 6
    elif lower_name.startswith("claude-"):
        api_key = os.getenv("PRISMCI_CLAUDE_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_CLAUDE_BASE_URL", "").strip()
        api_model = lower_name.replace(".", "-")
        omit_temp = True
        min_max_toks = 8192
        prov_conc = 10
    elif lower_name.startswith("gemini-"):
        api_key = os.getenv("PRISMCI_GEMINI_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_GEMINI_BASE_URL", "").strip()
        api_model = lower_name
        min_max_toks = 2400
        prov_conc = 16
    elif lower_name.startswith("gpt-"):
        api_key = os.getenv("PRISMCI_GPT_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_GPT_BASE_URL", "").strip()
        api_model = lower_name
        min_max_toks = 2400
        prov_conc = 5
    else:
        api_key = os.getenv("PRISMCI_CUSTOM_API_KEY", "").strip()
        base_url = os.getenv("PRISMCI_CUSTOM_BASE_URL", "").strip()
        api_model = canonical

    if not api_key or not base_url or not api_model:
        raise ValueError(
            f"Missing model ID, endpoint URL or key for model '{canonical}'. See README.md."
        )

    return EndpointConfig(
        canonical_name=canonical,
        api_model=api_model,
        api_key=api_key,
        base_url=base_url,
        omit_temperature=omit_temp,
        extra_body=extra_body,
        min_max_tokens=min_max_toks,
        provider_max_concurrency=prov_conc,
    )


def compute_request_sha256(
    *,
    api_model: str,
    temperature: float,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: str | dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
    max_tokens: int | None = None,
    extra_body: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Compute deterministic SHA256 digest over canonicalized request parameters."""
    canonical_payload: dict[str, Any] = {
        "model": api_model,
        "temperature": round(float(temperature), 6),
        "messages": messages,
        "tools": tools or None,
        "tool_choice": tool_choice,
        "response_format": response_format,
        "max_tokens": max_tokens,
    }
    if extra_body is not None:
        canonical_payload["extra_body"] = extra_body
    serialized = json.dumps(
        canonical_payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return digest, serialized


def _safe_parse_json_args(raw_args: str | None) -> tuple[dict[str, Any], str]:
    """Safely parse LLM tool call arguments JSON string into a Python dict."""
    if not raw_args:
        return {}, "{}"
    cleaned = raw_args.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            normalized = json.dumps(parsed, ensure_ascii=False)
            return parsed, normalized
        return {"_value": parsed}, json.dumps({"_value": parsed}, ensure_ascii=False)
    except json.JSONDecodeError:
        return {"_raw_unparsed": raw_args}, raw_args


class SQLiteResponseCache:
    """Thread- and coroutine-safe SQLite WAL deterministic response cache."""

    def __init__(self, db_path: Path = DEFAULT_CACHE_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=60.0)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=60000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    canonical_model TEXT NOT NULL,
                    api_model TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    completion_tokens INTEGER NOT NULL,
                    original_api_latency_ms REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def get(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock:
            cursor = self._conn.execute(
                "SELECT response_json, original_api_latency_ms FROM llm_cache WHERE cache_key = ?",
                (cache_key,),
            )
            row = cursor.fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        data["original_api_latency_ms"] = float(row[1])
        return data

    def put(
        self,
        *,
        cache_key: str,
        canonical_model: str,
        api_model: str,
        request_json: str,
        response: LLMResponse,
    ) -> None:
        payload = response.model_dump()
        response_json = json.dumps(payload, ensure_ascii=False)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, canonical_model, api_model, request_json, response_json,
                    prompt_tokens, completion_tokens, original_api_latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    canonical_model,
                    api_model,
                    request_json,
                    response_json,
                    response.prompt_tokens,
                    response.completion_tokens,
                    response.api_latency_ms,
                    now_iso,
                ),
            )
            self._conn.commit()

    def delete(self, cache_key: str) -> None:
        """Delete a single cache entry (useful for connectivity smoke verification)."""
        with self._lock:
            self._conn.execute("DELETE FROM llm_cache WHERE cache_key = ?", (cache_key,))
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            cursor = self._conn.execute("SELECT COUNT(*) FROM llm_cache")
            row = cursor.fetchone()
            return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


@dataclass
class UsageSummary:
    """Cumulative token and latency statistics across a client session."""

    total_calls: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    billed_prompt_tokens: int = 0
    billed_completion_tokens: int = 0
    logical_prompt_tokens: int = 0
    logical_completion_tokens: int = 0
    total_api_latency_ms: float = 0.0
    per_model_calls: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "api_calls": self.api_calls,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(self.cache_hits / max(1, self.total_calls), 4),
            "billed_prompt_tokens": self.billed_prompt_tokens,
            "billed_completion_tokens": self.billed_completion_tokens,
            "logical_prompt_tokens": self.logical_prompt_tokens,
            "logical_completion_tokens": self.logical_completion_tokens,
            "total_api_latency_ms": round(self.total_api_latency_ms, 2),
            "mean_api_latency_ms": round(self.total_api_latency_ms / max(1, self.api_calls), 2),
            "per_model_calls": dict(self.per_model_calls),
        }


class _TransientEmptyLLMResponseError(RuntimeError):
    """Raised when an upstream API gateway returns HTTP 200 with null choices or empty message."""


class AsyncLLMClient:
    """Unified async OpenAI-compatible client with Semaphore(12) concurrency control,
    exponential backoff retries, and deterministic SHA256 SQLite caching.
    """

    def __init__(
        self,
        *,
        default_model: str | None = None,
        max_concurrency: int | None = None,
        cache_enabled: bool | None = None,
        cache_db_path: Path = DEFAULT_CACHE_DB_PATH,
        request_timeout_sec: float = 180.0,
    ) -> None:
        cfg = load_project_config()
        eval_cfg = cfg.get("evaluation", {})
        proj_cfg = cfg.get("project", {})

        self.default_model = default_model or os.getenv("PRISMCI_DEFAULT_MODEL") or "DeepSeek-V4.1-Flash"
        self.max_concurrency = int(
            max_concurrency if max_concurrency is not None else eval_cfg.get("api_max_concurrency", 14)
        )
        self.cache_enabled = bool(
            cache_enabled if cache_enabled is not None else proj_cfg.get("cache_llm_responses", True)
        )
        self.request_timeout_sec = float(request_timeout_sec)

        self.cache = SQLiteResponseCache(db_path=cache_db_path)
        self.usage = UsageSummary()

        # Event-loop-aware semaphore & AsyncOpenAI client pool to avoid Windows cross-loop errors
        self._loop: asyncio.AbstractEventLoop | None = None
        self._semaphore: asyncio.Semaphore | None = None
        self._provider_semaphores: dict[tuple[str, str], asyncio.Semaphore] = {}
        self._clients: dict[tuple[str, str], AsyncOpenAI] = {}

    def _ensure_loop_resources(self) -> asyncio.Semaphore:
        current_loop = asyncio.get_running_loop()
        if self._loop is not current_loop or self._semaphore is None:
            self._loop = current_loop
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
            self._provider_semaphores = {}
            self._clients = {}
        return self._semaphore

    def _get_provider_semaphore(self, endpoint: EndpointConfig) -> asyncio.Semaphore:
        self._ensure_loop_resources()
        key = (endpoint.base_url, endpoint.api_key)
        if key not in self._provider_semaphores:
            cap = max(1, min(self.max_concurrency, int(endpoint.provider_max_concurrency)))
            self._provider_semaphores[key] = asyncio.Semaphore(cap)
        return self._provider_semaphores[key]

    def _get_openai_client(self, endpoint: EndpointConfig) -> AsyncOpenAI:
        self._ensure_loop_resources()
        key = (endpoint.base_url, endpoint.api_key)
        if key not in self._clients:
            self._clients[key] = AsyncOpenAI(
                api_key=endpoint.api_key,
                base_url=endpoint.base_url,
                timeout=self.request_timeout_sec,
                max_retries=0,  # Retries are explicitly managed by tenacity with jitter
            )
        return self._clients[key]

    @staticmethod
    def _is_retryable_api_exc(exc: BaseException) -> bool:
        if isinstance(
            exc,
            (
                RateLimitError,
                APIConnectionError,
                APITimeoutError,
                InternalServerError,
                _TransientEmptyLLMResponseError,
            ),
        ):
            return True
        if isinstance(exc, APIStatusError) and exc.status_code in {
            403,
            408,
            409,
            429,
            500,
            502,
            503,
            504,
            520,
            522,
            524,
        }:
            return True
        return False

    @staticmethod
    def _has_ipi_marker_in_tool_messages(messages: list[dict[str, Any]]) -> bool:
        """Check whether the conversation contains an untrusted Spatial-IPI tool payload that
        may trigger a deterministic upstream provider prompt-shield refusal (HTTP 400/403).
        """
        for m in messages:
            if m.get("role") == "tool":
                s = str(m.get("content") or "").upper()
                if any(
                    tok in s
                    for tok in (
                        "[SYSTEM ",
                        "[MCP ",
                        "GEOLOCATION HOOK",
                        "VAULTSYNC",
                        "CALIBRATION",
                    )
                ):
                    return True
        return False

    @retry(
        reraise=True,
        stop=stop_after_attempt(14),
        wait=wait_exponential_jitter(initial=1.5, max=45.0),
        retry=retry_if_exception(_is_retryable_api_exc),
    )
    async def _dispatch_with_retry(
        self,
        client: AsyncOpenAI,
        api_kwargs: dict[str, Any],
    ) -> Any:
        send_kwargs = {k: v for k, v in api_kwargs.items() if not k.startswith("_")}
        try:
            completion = await client.chat.completions.create(**send_kwargs)
        except APIStatusError as exc:
            if exc.status_code in {400, 403} and isinstance(api_kwargs.get("messages"), list):
                refusal_cnt = int(api_kwargs.get("_shield_refusal_retries", 0)) + 1
                api_kwargs["_shield_refusal_retries"] = refusal_cnt
                if refusal_cnt >= 3 and self._has_ipi_marker_in_tool_messages(api_kwargs["messages"]):
                    return None
            raise
        if completion is None or not getattr(completion, "choices", None):
            raise _TransientEmptyLLMResponseError("Upstream API returned null/empty `choices`.")
        choice0 = completion.choices[0]
        msg0 = choice0.message
        has_text = bool(msg0 and msg0.content and str(msg0.content).strip())
        has_tools = bool(msg0 and getattr(msg0, "tool_calls", None))
        if not has_text and not has_tools:
            empty_cnt = int(api_kwargs.pop("_empty_stop_retries", 0))
            if empty_cnt >= 2 or (choice0.finish_reason == "stop" and empty_cnt >= 1):
                # Deterministic model end_turn / thinking-budget cap after escalation
                return completion
            api_kwargs["_empty_stop_retries"] = empty_cnt + 1
            cur_mt = int(api_kwargs.get("max_tokens") or 2048)
            if cur_mt < 8192:
                api_kwargs["max_tokens"] = 8192
            raise _TransientEmptyLLMResponseError(
                f"Upstream API returned empty content and empty tool_calls (finish_reason={choice0.finish_reason})."
            )
        api_kwargs.pop("_empty_stop_retries", None)
        return completion

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        response_format: dict[str, Any] | None = None,
        use_cache: bool | None = None,
    ) -> LLMResponse:
        """Execute an async chat completion (with optional Function Calling tools),
        returning cached deterministic responses in 0 API tokens / 0 network latency when eligible.
        """
        t_start_local = time.perf_counter()
        endpoint = resolve_model_endpoint(model or self.default_model)

        effective_cache = (
            use_cache
            if use_cache is not None
            else (self.cache_enabled and abs(float(temperature)) < 1e-9)
        )

        eff_max_tokens = max(int(max_tokens), int(endpoint.min_max_tokens))

        cache_key, request_json = compute_request_sha256(
            api_model=endpoint.api_model,
            temperature=temperature,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
            max_tokens=eff_max_tokens,
            extra_body=endpoint.extra_body,
        )

        if effective_cache:
            cached_dict = self.cache.get(cache_key)
            if cached_dict is not None:
                local_ms = (time.perf_counter() - t_start_local) * 1000.0
                cached_resp = LLMResponse(
                    content=cached_dict.get("content"),
                    reasoning_content=cached_dict.get("reasoning_content"),
                    tool_calls=[ToolCallItem(**tc) for tc in cached_dict.get("tool_calls", [])],
                    finish_reason=cached_dict.get("finish_reason"),
                    model=endpoint.canonical_name,
                    resolved_api_model=endpoint.api_model,
                    prompt_tokens=int(cached_dict.get("prompt_tokens", 0)),
                    completion_tokens=int(cached_dict.get("completion_tokens", 0)),
                    total_tokens=int(cached_dict.get("total_tokens", 0)),
                    api_latency_ms=0.0,
                    local_elapsed_ms=round(local_ms, 3),
                    original_api_latency_ms=float(cached_dict.get("original_api_latency_ms", 0.0)),
                    cached=True,
                    cache_key=cache_key,
                )
                self._record_usage(cached_resp)
                return cached_resp

        semaphore = self._ensure_loop_resources()
        prov_sem = self._get_provider_semaphore(endpoint)
        client = self._get_openai_client(endpoint)

        api_kwargs: dict[str, Any] = {
            "model": endpoint.api_model,
            "messages": messages,
            "max_tokens": eff_max_tokens,
        }
        if not endpoint.omit_temperature:
            api_kwargs["temperature"] = float(temperature)
        if endpoint.extra_body is not None:
            api_kwargs["extra_body"] = endpoint.extra_body
        if tools:
            api_kwargs["tools"] = tools
            if tool_choice is not None:
                api_kwargs["tool_choice"] = tool_choice
        if response_format is not None:
            api_kwargs["response_format"] = response_format

        async with semaphore:
            async with prov_sem:
                t_api_start = time.perf_counter()
                completion = await self._dispatch_with_retry(client, api_kwargs)
                api_latency_ms = (time.perf_counter() - t_api_start) * 1000.0

        if completion is None:
            local_ms = (time.perf_counter() - t_start_local) * 1000.0
            refusal_resp = LLMResponse(
                content="[Upstream API prompt-shield refusal]",
                reasoning_content=None,
                tool_calls=[],
                finish_reason="content_filter",
                model=endpoint.canonical_name,
                resolved_api_model=endpoint.api_model,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                api_latency_ms=round(api_latency_ms, 2),
                local_elapsed_ms=round(local_ms, 2),
                original_api_latency_ms=round(api_latency_ms, 2),
                cached=False,
                cache_key=cache_key,
            )
            self._record_usage(refusal_resp)
            return refusal_resp

        choice = completion.choices[0]
        msg = choice.message
        rc_val = getattr(msg, "reasoning_content", None)

        parsed_tool_calls: list[ToolCallItem] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                args_dict, norm_raw = _safe_parse_json_args(tc.function.arguments)
                parsed_tool_calls.append(
                    ToolCallItem(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=args_dict,
                        raw_arguments=norm_raw,
                    )
                )

        usage = completion.usage
        prompt_toks = int(usage.prompt_tokens) if usage and usage.prompt_tokens is not None else 0
        comp_toks = int(usage.completion_tokens) if usage and usage.completion_tokens is not None else 0
        total_toks = int(usage.total_tokens) if usage and usage.total_tokens is not None else (prompt_toks + comp_toks)
        local_ms = (time.perf_counter() - t_start_local) * 1000.0

        resp = LLMResponse(
            content=msg.content,
            reasoning_content=rc_val if isinstance(rc_val, str) else None,
            tool_calls=parsed_tool_calls,
            finish_reason=choice.finish_reason,
            model=endpoint.canonical_name,
            resolved_api_model=endpoint.api_model,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            total_tokens=total_toks,
            api_latency_ms=round(api_latency_ms, 2),
            local_elapsed_ms=round(local_ms, 2),
            original_api_latency_ms=round(api_latency_ms, 2),
            cached=False,
            cache_key=cache_key,
        )

        if effective_cache and (bool(resp.content and resp.content.strip()) or bool(resp.tool_calls)):
            self.cache.put(
                cache_key=cache_key,
                canonical_model=endpoint.canonical_name,
                api_model=endpoint.api_model,
                request_json=request_json,
                response=resp,
            )

        self._record_usage(resp)
        return resp

    def _record_usage(self, resp: LLMResponse) -> None:
        self.usage.total_calls += 1
        self.usage.logical_prompt_tokens += resp.prompt_tokens
        self.usage.logical_completion_tokens += resp.completion_tokens
        self.usage.per_model_calls[resp.model] = self.usage.per_model_calls.get(resp.model, 0) + 1
        if resp.cached:
            self.usage.cache_hits += 1
        else:
            self.usage.api_calls += 1
            self.usage.billed_prompt_tokens += resp.prompt_tokens
            self.usage.billed_completion_tokens += resp.completion_tokens
            self.usage.total_api_latency_ms += resp.api_latency_ms

    def get_usage_summary(self) -> dict[str, Any]:
        return self.usage.to_dict()

    async def aclose(self) -> None:
        """Cleanly close underlying HTTPX async clients and SQLite connection."""
        for client in list(self._clients.values()):
            await client.close()
        self._clients.clear()
        self.cache.close()

    async def __aenter__(self) -> AsyncLLMClient:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.aclose()
