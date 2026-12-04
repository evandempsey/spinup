"""Streaming-safe request/response telemetry & SQLite logging for OpenAI and Anthropic."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from model_hosting.db import Database

MAX_STORED_BODY_CHARS = 64_000


def _truncate_json(obj: Any) -> str:
    try:
        raw = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    except Exception:
        raw = str(obj)
    if len(raw) > MAX_STORED_BODY_CHARS:
        return raw[:MAX_STORED_BODY_CHARS] + "... [truncated]"
    return raw


@dataclass
class StreamMetrics:
    started_at: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    tool_calls_count: int = 0
    text_parts: list[str] = field(default_factory=list)
    thinking_parts: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str | None = None
    error: str | None = None

    def mark_first_token(self) -> None:
        if self.first_token_at is None:
            self.first_token_at = time.perf_counter()

    def observe_openai_chunk(self, payload: dict[str, Any]) -> None:
        usage = payload.get("usage")
        if isinstance(usage, dict):
            self.prompt_tokens = int(usage.get("prompt_tokens") or self.prompt_tokens)
            self.completion_tokens = int(usage.get("completion_tokens") or self.completion_tokens)
            details = usage.get("prompt_tokens_details")
            if isinstance(details, dict) and details.get("cached_tokens"):
                self.cached_tokens = int(details["cached_tokens"])
            elif usage.get("cached_tokens"):
                self.cached_tokens = int(usage["cached_tokens"])

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            return
        choice = choices[0]
        delta = choice.get("delta") or {}
        if choice.get("finish_reason"):
            self.stop_reason = str(choice["finish_reason"])

        content = delta.get("content")
        if content:
            self.mark_first_token()
            self.text_parts.append(str(content))

        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            self.mark_first_token()
            self.thinking_parts.append(str(reasoning))

        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            self.mark_first_token()
            for tc in tcs:
                idx = int(tc.get("index", 0))
                while len(self.tool_calls) <= idx:
                    self.tool_calls.append({"id": "", "name": "", "arguments": ""})
                entry = self.tool_calls[idx]
                if tc.get("id"):
                    entry["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["name"] = fn["name"]
                if fn.get("arguments"):
                    entry["arguments"] += fn["arguments"]
            self.tool_calls_count = len(self.tool_calls)

        # Legacy /v1/completions chunk
        text = choice.get("text")
        if text:
            self.mark_first_token()
            self.text_parts.append(str(text))

    def observe_anthropic_event(self, payload: dict[str, Any]) -> None:
        etype = payload.get("type")
        if etype == "message_start":
            msg = payload.get("message") or {}
            usage = msg.get("usage") or {}
            self.prompt_tokens = int(usage.get("input_tokens") or self.prompt_tokens)
            self.cached_tokens = int(usage.get("cache_read_input_tokens") or self.cached_tokens)
        elif etype == "content_block_start":
            block = payload.get("content_block") or {}
            if block.get("type") == "tool_use":
                self.mark_first_token()
                self.tool_calls.append(
                    {
                        "id": block.get("id", ""),
                        "name": block.get("name", ""),
                        "arguments": "",
                    }
                )
                self.tool_calls_count = len(self.tool_calls)
        elif etype == "content_block_delta":
            delta = payload.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta" and delta.get("text"):
                self.mark_first_token()
                self.text_parts.append(str(delta["text"]))
            elif dtype == "thinking_delta" and delta.get("thinking"):
                self.mark_first_token()
                self.thinking_parts.append(str(delta["thinking"]))
            elif dtype == "input_json_delta" and delta.get("partial_json"):
                self.mark_first_token()
                if self.tool_calls:
                    self.tool_calls[-1]["arguments"] += str(delta["partial_json"])
        elif etype == "message_delta":
            delta = payload.get("delta") or {}
            if delta.get("stop_reason"):
                self.stop_reason = str(delta["stop_reason"])
            usage = payload.get("usage") or {}
            if usage.get("output_tokens") is not None:
                self.completion_tokens = int(usage["output_tokens"])
            if usage.get("input_tokens") is not None:
                self.prompt_tokens = int(usage["input_tokens"])
        elif etype == "error":
            err = payload.get("error") or {}
            self.error = str(err.get("message") or payload)

    def observe_responses_event(self, payload: dict[str, Any]) -> None:
        """Observe OpenAI Responses API (/v1/responses) SSE events."""
        etype = payload.get("type")
        if etype == "response.output_text.delta" and payload.get("delta"):
            self.mark_first_token()
            self.text_parts.append(str(payload["delta"]))
        elif etype in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        ) and payload.get("delta"):
            self.mark_first_token()
            self.thinking_parts.append(str(payload["delta"]))
        elif etype == "response.output_item.added":
            item = payload.get("item") or {}
            if item.get("type") == "function_call":
                self.mark_first_token()
                self.tool_calls.append(
                    {
                        "id": str(item.get("call_id") or item.get("id") or ""),
                        "name": str(item.get("name") or ""),
                        "arguments": "",
                    }
                )
                self.tool_calls_count = len(self.tool_calls)
        elif etype == "response.function_call_arguments.delta" and payload.get("delta"):
            self.mark_first_token()
            if self.tool_calls:
                self.tool_calls[-1]["arguments"] += str(payload["delta"])
        elif etype in ("response.completed", "response.incomplete", "response.failed"):
            resp = payload.get("response") or {}
            if resp.get("status"):
                self.stop_reason = str(resp["status"])
            usage = resp.get("usage") or {}
            if isinstance(usage, dict):
                self.prompt_tokens = int(usage.get("input_tokens") or self.prompt_tokens)
                self.completion_tokens = int(usage.get("output_tokens") or self.completion_tokens)
                in_details = usage.get("input_tokens_details") or {}
                if isinstance(in_details, dict) and in_details.get("cached_tokens"):
                    self.cached_tokens = int(in_details["cached_tokens"])
            if etype == "response.failed":
                err = resp.get("error") or {}
                self.error = str(err.get("message") or err or "Response failed")
        elif etype == "error":
            self.error = str(payload.get("message") or payload)

    def build_summary_response(self) -> dict[str, Any]:
        return {
            "text": "".join(self.text_parts),
            "thinking": "".join(self.thinking_parts) if self.thinking_parts else None,
            "tool_calls": self.tool_calls if self.tool_calls else None,
            "stop_reason": self.stop_reason,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": self.cached_tokens,
            },
        }


def extract_non_stream_metrics(protocol: str, body: dict[str, Any]) -> dict[str, Any]:
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    tool_calls_count = 0

    usage = body.get("usage") or {}
    if protocol == "anthropic":
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        cached_tokens = int(usage.get("cache_read_input_tokens") or 0)
        content = body.get("content") or []
        if isinstance(content, list):
            tool_calls_count = sum(
                1 for b in content if isinstance(b, dict) and b.get("type") == "tool_use"
            )
    elif protocol == "openai_responses":
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        in_details = usage.get("input_tokens_details") or {}
        if isinstance(in_details, dict):
            cached_tokens = int(in_details.get("cached_tokens") or 0)
        output = body.get("output") or []
        if isinstance(output, list):
            tool_calls_count = sum(
                1
                for item in output
                if isinstance(item, dict) and item.get("type") == "function_call"
            )
    else:
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        if isinstance(details, dict):
            cached_tokens = int(details.get("cached_tokens") or 0)
        choices = body.get("choices") or []
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") or {}
            tcs = msg.get("tool_calls") or []
            if isinstance(tcs, list):
                tool_calls_count = len(tcs)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "tool_calls_count": tool_calls_count,
    }


async def record_request_log(
    db: Database,
    *,
    instance_id: str | None,
    recipe_id: str | None,
    protocol: str,
    endpoint: str,
    requested_model: str,
    resolved_model: str,
    stream: bool,
    status_code: int,
    started_at: float,
    finished_at: float | None = None,
    first_token_at: float | None = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    tool_calls_count: int = 0,
    error: str | None = None,
    request_body: Any = None,
    response_body: Any = None,
) -> str:
    end_at = finished_at if finished_at is not None else time.perf_counter()
    latency_ms = round((end_at - started_at) * 1000.0, 2)
    ttft_ms = (
        round((first_token_at - started_at) * 1000.0, 2) if first_token_at is not None else None
    )

    tokens_per_sec: float | None = None
    if completion_tokens > 0:
        total_sec = end_at - started_at
        decode_sec = (
            (end_at - first_token_at)
            if first_token_at is not None and (end_at - first_token_at) >= 0.05
            else total_sec
        )
        # Guard against buffered tool-call flushes where all tokens arrive in one final chunk
        if decode_sec > 0 and (completion_tokens / decode_sec) > 2000.0 and total_sec > decode_sec:
            decode_sec = total_sec
        if decode_sec > 0:
            tokens_per_sec = round(completion_tokens / decode_sec, 2)

    log_id = uuid.uuid4().hex[:16]
    await db.insert_request_log(
        {
            "id": log_id,
            "created_at": time.time(),
            "instance_id": instance_id,
            "recipe_id": recipe_id,
            "protocol": protocol,
            "endpoint": endpoint,
            "requested_model": requested_model,
            "resolved_model": resolved_model,
            "stream": 1 if stream else 0,
            "status_code": status_code,
            "ttft_ms": ttft_ms,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "tokens_per_sec": tokens_per_sec,
            "tool_calls_count": tool_calls_count,
            "error": error,
            "request_body": _truncate_json(request_body) if request_body is not None else None,
            "response_body": _truncate_json(response_body) if response_body is not None else None,
        }
    )
    return log_id
