"""Bidirectional Anthropic Messages <-> OpenAI Chat Completions translator (sync & streaming).

Used automatically as a fallback when a remote backend does not natively expose /v1/messages.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any


def _extract_system_text(system: Any) -> str | None:
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for item in system:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n\n".join(p for p in parts if p)
    return str(system)


def _format_tool_result_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False)


def anthropic_to_openai_request(body: dict[str, Any], target_model: str) -> dict[str, Any]:
    """Convert an Anthropic /v1/messages request into an OpenAI /v1/chat/completions request."""
    messages: list[dict[str, Any]] = []

    system_text = _extract_system_text(body.get("system"))
    if system_text:
        messages.append({"role": "system", "content": system_text})

    for msg in body.get("messages") or []:
        role = msg.get("role", "user")
        content = msg.get("content")

        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            messages.append({"role": role, "content": str(content or "")})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(block.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name", "")),
                                "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                            },
                        }
                    )
            out_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else None,
            }
            if tool_calls:
                out_msg["tool_calls"] = tool_calls
            messages.append(out_msg)
        else:
            # User turn may contain tool_result blocks + text/image blocks
            user_parts: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_result":
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(block.get("tool_use_id", "")),
                            "content": _format_tool_result_content(block.get("content")),
                        }
                    )
                elif btype == "text":
                    user_parts.append({"type": "text", "text": str(block.get("text", ""))})
                elif btype == "image":
                    source = block.get("source") or {}
                    if source.get("type") == "base64":
                        media = source.get("media_type", "image/png")
                        data = source.get("data", "")
                        user_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{media};base64,{data}"},
                            }
                        )
                    elif source.get("type") == "url":
                        user_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": str(source.get("url", ""))},
                            }
                        )
            if user_parts:
                if all(p["type"] == "text" for p in user_parts):
                    messages.append(
                        {"role": "user", "content": "\n".join(p["text"] for p in user_parts)}
                    )
                else:
                    messages.append({"role": "user", "content": user_parts})

    openai_req: dict[str, Any] = {
        "model": target_model,
        "messages": messages,
    }

    if body.get("max_tokens") is not None:
        openai_req["max_tokens"] = int(body["max_tokens"])
    if body.get("temperature") is not None:
        openai_req["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        openai_req["top_p"] = body["top_p"]
    if body.get("stop_sequences"):
        openai_req["stop"] = body["stop_sequences"]

    if body.get("stream"):
        openai_req["stream"] = True
        openai_req["stream_options"] = {"include_usage": True}

    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        openai_req["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                },
            }
            for t in tools
            if isinstance(t, dict)
        ]

    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        tc_type = tc.get("type")
        if tc_type == "auto":
            openai_req["tool_choice"] = "auto"
        elif tc_type == "any":
            openai_req["tool_choice"] = "required"
        elif tc_type == "none":
            openai_req["tool_choice"] = "none"
        elif tc_type == "tool" and tc.get("name"):
            openai_req["tool_choice"] = {
                "type": "function",
                "function": {"name": tc["name"]},
            }

    return openai_req


def _map_finish_reason(finish_reason: str | None) -> str:
    mapping = {
        "stop": "end_turn",
        "length": "max_tokens",
        "tool_calls": "tool_use",
        "function_call": "tool_use",
        "content_filter": "end_turn",
    }
    return mapping.get(finish_reason or "stop", "end_turn")


def openai_to_anthropic_response(resp: dict[str, Any], requested_model: str) -> dict[str, Any]:
    """Convert a non-streaming OpenAI chat completion response to Anthropic Message format."""
    choices = resp.get("choices") or [{}]
    choice = choices[0]
    msg = choice.get("message") or {}

    content_blocks: list[dict[str, Any]] = []

    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        content_blocks.append({"type": "thinking", "thinking": str(reasoning)})

    text = msg.get("content")
    if text:
        content_blocks.append({"type": "text", "text": str(text)})

    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            parsed_input = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed_input = {"raw": raw_args}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                "name": str(fn.get("name", "")),
                "input": parsed_input,
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    usage = resp.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    anthropic_usage: dict[str, Any] = {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
    }
    if isinstance(details, dict) and details.get("cached_tokens"):
        anthropic_usage["cache_read_input_tokens"] = int(details["cached_tokens"])

    return {
        "id": f"msg_{resp.get('id') or uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": _map_finish_reason(choice.get("finish_reason")),
        "stop_sequence": None,
        "usage": anthropic_usage,
    }


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


async def stream_openai_to_anthropic_sse(
    openai_chunks: AsyncIterator[dict[str, Any]],
    requested_model: str,
) -> AsyncIterator[bytes]:
    """Translate an async stream of OpenAI chunk dicts into Anthropic SSE byte frames."""
    msg_id = f"msg_{uuid.uuid4().hex[:16]}"
    yield _sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": requested_model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )

    next_block_index = 0
    thinking_index: int | None = None
    text_index: int | None = None
    tool_index_map: dict[int, int] = {}
    open_blocks: set[int] = set()

    stop_reason = "end_turn"
    input_tokens = 0
    output_tokens = 0

    def close_block(idx: int) -> bytes | None:
        if idx in open_blocks:
            open_blocks.remove(idx)
            return _sse("content_block_stop", {"type": "content_block_stop", "index": idx})
        return None

    async for chunk in openai_chunks:
        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                input_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                output_tokens = int(usage["completion_tokens"])

        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            stop_reason = _map_finish_reason(choice["finish_reason"])
        delta = choice.get("delta") or {}

        # Thinking/reasoning tokens
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if reasoning:
            if thinking_index is None:
                thinking_index = next_block_index
                next_block_index += 1
                open_blocks.add(thinking_index)
                yield _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": thinking_index,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": thinking_index,
                    "delta": {"type": "thinking_delta", "thinking": str(reasoning)},
                },
            )

        # Text content tokens
        content = delta.get("content")
        if content:
            if thinking_index is not None:
                ev = close_block(thinking_index)
                if ev:
                    yield ev
            if text_index is None:
                text_index = next_block_index
                next_block_index += 1
                open_blocks.add(text_index)
                yield _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": text_index,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": text_index,
                    "delta": {"type": "text_delta", "text": str(content)},
                },
            )

        # Tool calls
        for tc in delta.get("tool_calls") or []:
            tc_idx = int(tc.get("index", 0))
            if tc_idx not in tool_index_map:
                if thinking_index is not None:
                    ev = close_block(thinking_index)
                    if ev:
                        yield ev
                if text_index is not None:
                    ev = close_block(text_index)
                    if ev:
                        yield ev
                block_idx = next_block_index
                next_block_index += 1
                tool_index_map[tc_idx] = block_idx
                open_blocks.add(block_idx)
                fn = tc.get("function") or {}
                yield _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": block_idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                            "name": str(fn.get("name", "")),
                            "input": {},
                        },
                    },
                )
            block_idx = tool_index_map[tc_idx]
            fn = tc.get("function") or {}
            if fn.get("arguments"):
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": block_idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": str(fn["arguments"]),
                        },
                    },
                )

    for idx in sorted(list(open_blocks)):
        ev = close_block(idx)
        if ev:
            yield ev

    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})


def estimate_anthropic_input_tokens(body: dict[str, Any]) -> int:
    """Lightweight fallback estimator (~4 chars/token) when backend lacks /v1/messages/count_tokens."""
    serialized = json.dumps(
        {
            "system": body.get("system"),
            "messages": body.get("messages"),
            "tools": body.get("tools"),
        },
        ensure_ascii=False,
    )
    return max(1, len(serialized) // 4)
