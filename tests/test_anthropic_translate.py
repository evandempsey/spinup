import json

import pytest

from model_hosting.proxy.anthropic_translate import (
    anthropic_to_openai_request,
    openai_to_anthropic_response,
    stream_openai_to_anthropic_sse,
)


def test_anthropic_to_openai_request_with_tools():
    req = {
        "model": "claude-sonnet-4-5",
        "system": [{"type": "text", "text": "You are a coding assistant."}],
        "max_tokens": 1024,
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
        "tool_choice": {"type": "auto"},
        "messages": [
            {"role": "user", "content": "Read main.py"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Checking main.py"},
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "read_file",
                        "input": {"path": "main.py"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": "print('hello')",
                    }
                ],
            },
        ],
    }
    out = anthropic_to_openai_request(req, target_model="qwen4-35b-a3b")
    assert out["model"] == "qwen4-35b-a3b"
    assert out["messages"][0] == {"role": "system", "content": "You are a coding assistant."}
    assert out["messages"][2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert out["messages"][3]["role"] == "tool"
    assert out["messages"][3]["tool_call_id"] == "toolu_1"
    assert out["tools"][0]["function"]["name"] == "read_file"
    assert out["tool_choice"] == "auto"


def test_openai_to_anthropic_response_with_thinking_and_tools():
    openai_resp = {
        "id": "chatcmpl-123",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Let me inspect the file first.",
                    "content": "I will read main.py.",
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
                        }
                    ],
                },
            }
        ],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 35,
            "prompt_tokens_details": {"cached_tokens": 80},
        },
    }
    out = openai_to_anthropic_response(openai_resp, requested_model="claude-sonnet-4-5")
    assert out["type"] == "message"
    assert out["stop_reason"] == "tool_use"
    assert out["content"][0] == {"type": "thinking", "thinking": "Let me inspect the file first."}
    assert out["content"][1] == {"type": "text", "text": "I will read main.py."}
    assert out["content"][2]["type"] == "tool_use"
    assert out["content"][2]["input"] == {"path": "main.py"}
    assert out["usage"]["input_tokens"] == 120
    assert out["usage"]["output_tokens"] == 35
    assert out["usage"]["cache_read_input_tokens"] == 80


@pytest.mark.asyncio
async def test_stream_openai_to_anthropic_sse():
    async def fake_chunks():
        yield {"choices": [{"delta": {"reasoning_content": "hmm "}, "finish_reason": None}]}
        yield {"choices": [{"delta": {"content": "Hello"}, "finish_reason": None}]}
        yield {"choices": [{"delta": {"content": " world"}, "finish_reason": None}]}
        yield {
            "choices": [{"delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }

    events = []
    async for raw in stream_openai_to_anthropic_sse(fake_chunks(), requested_model="qwen4-35b-a3b"):
        text = raw.decode("utf-8")
        lines = [ln for ln in text.strip().splitlines() if ln]
        ev_name = lines[0].split("event: ")[1]
        data = json.loads(lines[1].split("data: ")[1])
        events.append((ev_name, data))

    names = [e[0] for e in events]
    assert names[0] == "message_start"
    assert "content_block_start" in names
    assert "content_block_delta" in names
    assert names[-2] == "message_delta"
    assert names[-1] == "message_stop"

    delta_event = events[-2][1]
    assert delta_event["delta"]["stop_reason"] == "end_turn"
    assert delta_event["usage"] == {"input_tokens": 10, "output_tokens": 5}
