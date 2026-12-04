import time
from pathlib import Path

import httpx
import pytest
import respx

from model_hosting.config import Settings
from model_hosting.db import _compute_token_pricing, _instance_window_spend
from model_hosting.engine_metrics import (
    parse_engine_prometheus_metrics,
    parse_vllm_prometheus_metrics,
)
from model_hosting.proxy.telemetry import StreamMetrics, record_request_log
from model_hosting.recipes import Recipe, RecipeRegistry, build_serve_command
from model_hosting.server import create_app
from tests.test_proxy_and_lifecycle import FakeProvider

SAMPLE_VLLM_PROMETHEUS = """
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="qwen4-35b-a3b"} 0.145
# HELP vllm:prefix_cache_queries_total Number of prefix cache queries, in terms of number of queried tokens.
# TYPE vllm:prefix_cache_queries_total counter
vllm:prefix_cache_queries_total{engine="0",model_name="qwen4-35b-a3b"} 9.032384e+06
# HELP vllm:prefix_cache_hits_total Number of prefix cache hits, in terms of number of cached tokens.
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{engine="0",model_name="qwen4-35b-a3b"} 8.83456e+06
# HELP vllm:cache_config_info Information of the LLMEngine CacheConfig
# TYPE vllm:cache_config_info gauge
vllm:cache_config_info{block_size="2176",cache_dtype="nvfp4",enable_prefix_caching="True",kv_cache_size_tokens="6548043"} 1.0
# HELP vllm:spec_decode_num_drafts_total Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts_total counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="qwen4-35b-a3b"} 54446.0
# HELP vllm:spec_decode_num_accepted_tokens_total Number of accepted tokens.
# TYPE vllm:spec_decode_num_accepted_tokens_total counter
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="qwen4-35b-a3b"} 87197.0
vllm:num_requests_running{engine="0",model_name="qwen4-35b-a3b"} 2.0
vllm:kv_cache_usage_perc{engine="1",model_name="qwen4-35b-a3b"} NaN
""".strip()


def test_parse_vllm_prometheus_metrics():
    snap = parse_vllm_prometheus_metrics(SAMPLE_VLLM_PROMETHEUS)
    assert snap.prefix_cache_queries == 9_032_384
    assert snap.prefix_cache_hits == 8_834_560
    assert snap.prefix_cache_hit_rate_pct == 97.81
    assert snap.kv_cache_usage_pct == 14.5
    assert snap.kv_cache_size_tokens == 6_548_043
    assert snap.kv_cache_dtype == "nvfp4"
    assert snap.kv_cache_block_size == 2176
    assert snap.spec_decode_drafts == 54_446
    assert snap.spec_decode_accepted == 87_197
    assert snap.spec_decode_accept_rate == 1.6
    assert snap.requests_running == 2


SAMPLE_SGLANG_PROMETHEUS = """
# HELP sglang:cache_hit_rate The cache hit rate
# TYPE sglang:cache_hit_rate gauge
sglang:cache_hit_rate{model_name="qwen3-coder-30b-a3b"} 0.874
# HELP sglang:token_usage The token usage
# TYPE sglang:token_usage gauge
sglang:token_usage{model_name="qwen3-coder-30b-a3b"} 0.312
# HELP sglang:spec_accept_length The average acceptance length of speculative decoding
# TYPE sglang:spec_accept_length gauge
sglang:spec_accept_length{model_name="qwen3-coder-30b-a3b"} 2.45
# HELP sglang:num_running_reqs The number of running requests
# TYPE sglang:num_running_reqs gauge
sglang:num_running_reqs{model_name="qwen3-coder-30b-a3b"} 3
""".strip()


def test_parse_sglang_prometheus_metrics_and_serve_command():
    snap = parse_engine_prometheus_metrics(SAMPLE_SGLANG_PROMETHEUS)
    assert snap.prefix_cache_hit_rate_pct == 87.4
    assert snap.kv_cache_usage_pct == 31.2
    assert snap.spec_decode_accept_rate == 2.45
    assert snap.requests_running == 3

    # Verify starter SGLang recipes load cleanly and auto-enable --enable-metrics
    reg = RecipeRegistry(Path(__file__).resolve().parent.parent / "recipes")
    sglang_recipe = reg.get("qwen3-coder-30b-a3b-sglang")
    assert sglang_recipe is not None
    assert sglang_recipe.engine == "sglang"
    cmd = build_serve_command(sglang_recipe, api_key="test-key")
    assert "sglang.launch_server" in cmd
    assert "--enable-metrics" in cmd
    assert "--api-key test-key" in cmd


def test_input_output_token_pricing_allocation():
    # Real live scenario: $1.224/hr GPU with 82.5s active compute (10.05s prefill, 72.5s decode)
    # over 1 hour ($1.224 total spend), 4.10M input (99.6% cached) & 13,826 output tokens.
    dph = 1.224
    spend = 1.224
    prompt = 4_099_705
    completion = 13_826
    prefill_ms = 10_046.9
    decode_ms = 72_495.16
    prefill_cost = (prefill_ms / 3_600_000.0) * dph
    decode_cost = (decode_ms / 3_600_000.0) * dph
    active_cost = prefill_cost + decode_cost

    p = _compute_token_pricing(
        spend,
        prompt,
        completion,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        prefill_cost_usd=prefill_cost,
        decode_cost_usd=decode_cost,
        active_compute_cost_usd=active_cost,
    )
    assert p["usd_per_1m_tokens"] == round(spend / ((prompt + completion) / 1e6), 4)
    # Active compute rate stays physically grounded (~$0.0008/1M in, ~$1.78/1M out) even when idle
    assert p["usd_per_1m_input"] is not None and p["usd_per_1m_input"] < 0.01
    assert p["usd_per_1m_output"] is not None and 1.5 <= p["usd_per_1m_output"] <= 2.1
    # All-in rate (including idle GPU rent) conserves total spend exactly
    assert p["all_in_usd_per_1m_input"] is not None
    assert p["all_in_usd_per_1m_output"] is not None
    reconstructed = (prompt / 1e6) * p["all_in_usd_per_1m_input"] + (completion / 1e6) * p[
        "all_in_usd_per_1m_output"
    ]
    assert abs(reconstructed - spend) < 0.01
    assert p["gpu_utilization_pct"] == 2.3
    assert p["input_time_pct"] == 12.2
    assert p["output_time_pct"] == 87.8

    # Without compute timing data, blended still works and input/output stay None
    no_timing = _compute_token_pricing(spend, prompt, completion)
    assert no_timing["usd_per_1m_tokens"] == round(spend / ((prompt + completion) / 1e6), 4)
    assert no_timing["usd_per_1m_input"] is None
    assert no_timing["usd_per_1m_output"] is None


def test_window_clipped_spend():
    now = 1_750_000_000.0
    # 1 GPU running continuously for ~2.027h at $1.224/hr -> $2.481 lifetime
    active_inst = {
        "status": "ready",
        "dph_total": 1.224,
        "accrued_cost_usd": 2.481,
        "created_at": now - (2.027 * 3600),
        "last_billed_at": now,
        "stopped_at": None,
        "destroyed_at": None,
    }
    spend_1h, ov_1h = _instance_window_spend(active_inst, now - 3600, now, hours=1)
    assert ov_1h is True
    assert abs(spend_1h - 1.224) < 0.002

    spend_24h, ov_24h = _instance_window_spend(active_inst, now - 86400, now, hours=24)
    assert ov_24h is True
    assert abs(spend_24h - 2.481) < 0.002

    spend_all, ov_all = _instance_window_spend(active_inst, 0.0, now, hours=0)
    assert ov_all is True
    assert abs(spend_all - 2.481) < 0.002

    # Stopped instance that ended 2 hours ago should NOT contribute to Last 1 hour
    old_stopped = {
        "status": "stopped",
        "dph_total": 1.5,
        "accrued_cost_usd": 3.0,
        "created_at": now - (4 * 3600),
        "stopped_at": now - (2 * 3600),
        "destroyed_at": None,
        "last_billed_at": now - (2 * 3600),
    }
    spend_old_1h, ov_old_1h = _instance_window_spend(old_stopped, now - 3600, now, hours=1)
    assert ov_old_1h is False
    assert spend_old_1h == 0.0


def test_stream_metrics_cached_tokens_formats():
    sm1 = StreamMetrics()
    sm1.observe_openai_chunk(
        {
            "usage": {
                "prompt_tokens": 12000,
                "completion_tokens": 200,
                "prompt_tokens_details": {"cached_tokens": 10800},
            }
        }
    )
    assert sm1.cached_tokens == 10800

    sm2 = StreamMetrics()
    sm2.observe_openai_chunk(
        {"usage": {"prompt_tokens": 8000, "completion_tokens": 100, "cached_tokens": 6400}}
    )
    assert sm2.cached_tokens == 6400


@pytest.mark.asyncio
async def test_buffered_tool_call_tok_s_outlier_guard(tmp_path: Path):
    from model_hosting.db import Database

    db = Database(tmp_path / "telemetry.db")
    await db.connect()
    try:
        now = time.perf_counter()
        # Simulate a buffered 386-token tool call where first_token_at is only 12ms before finish
        # while total request latency was 2.6 seconds.
        log_id = await record_request_log(
            db,
            instance_id="vast-1",
            recipe_id="qwen4",
            protocol="openai",
            endpoint="/v1/chat/completions",
            requested_model="qwen4-35b-a3b",
            resolved_model="qwen4-35b-a3b",
            stream=True,
            status_code=200,
            started_at=now - 2.6,
            first_token_at=now - 0.012,
            prompt_tokens=160_000,
            completion_tokens=386,
            cached_tokens=155_000,
            tool_calls_count=1,
        )
        row = await db.get_request_log(log_id)
        assert row is not None
        assert row["tokens_per_sec"] is not None
        # Should fall back to total_sec (~148 tok/s), never 31,000+ tok/s
        assert 100.0 <= row["tokens_per_sec"] <= 200.0
        assert row["cached_tokens"] == 155_000
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_engine_cache_delta_and_metrics_api(tmp_path: Path):
    recipes_dir = tmp_path / "recipes"
    recipes_dir.mkdir()
    reg = RecipeRegistry(recipes_dir)
    reg.save_recipe(
        Recipe(
            id="qwen4-test",
            name="Qwen4 Test",
            model_id="Qwen/Qwen4-35B-A3B-FP8",
            served_model_name="qwen4-35b-a3b",
            image="vllm/vllm-openai:qwen4",
        )
    )

    settings = Settings(
        VAST_API_KEY="fake-key",
        MH_DATA_DIR=tmp_path / "data",
        MH_RECIPES_DIR=recipes_dir,
        MH_NOTIFICATIONS_ENABLED=False,
    )
    app = create_app(settings=settings, provider=FakeProvider(), start_monitor=False)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            launched = await client.post(
                "/api/instances/launch",
                json={"recipe_id": "qwen4-test", "connection_mode": "direct"},
            )
            assert launched.status_code == 200
            inst_id = launched.json()["instance"]["id"]
            await app.state.db.update_instance(
                inst_id,
                status="ready",
                startup_stage="ready",
                direct_url="http://fake-vllm.local:8000",
            )

            with respx.mock() as mock:
                # 1. Warm-server first scrape: huge historical hits shouldn't be attributed to 1 request
                mock.get("http://fake-vllm.local:8000/metrics").mock(
                    side_effect=[
                        httpx.Response(200, text=SAMPLE_VLLM_PROMETHEUS),
                        httpx.Response(
                            200,
                            text=SAMPLE_VLLM_PROMETHEUS.replace("8.83456e+06", "8934560").replace(
                                "9.032384e+06", "9140000"
                            ),
                        ),
                    ]
                )
                first_cached = await app.state.manager.capture_request_cached_tokens(
                    inst_id, prompt_tokens=10_000
                )
                assert first_cached == 0

                # 2. Second request: +100,000 hits on a 105,000-token prompt -> returns 100,000
                second_cached = await app.state.manager.capture_request_cached_tokens(
                    inst_id, prompt_tokens=105_000
                )
                assert second_cached == 100_000

            # Log one request with those cached tokens so /api/metrics aggregates both engine + request stats
            now = time.perf_counter()
            await record_request_log(
                app.state.db,
                instance_id=inst_id,
                recipe_id="qwen4-test",
                protocol="openai",
                endpoint="/v1/chat/completions",
                requested_model="qwen4-35b-a3b",
                resolved_model="qwen4-35b-a3b",
                stream=True,
                status_code=200,
                started_at=now - 2.0,
                first_token_at=now - 1.5,
                prompt_tokens=105_000,
                completion_tokens=150,
                cached_tokens=second_cached,
            )

            # Check instance enrichment includes prefix_cache_hit_rate_pct and KV/MTP fields
            inst_resp = await client.get("/api/instances")
            assert inst_resp.status_code == 200
            inst_data = next(i for i in inst_resp.json()["instances"] if i["id"] == inst_id)
            assert inst_data["prefix_cache_hits"] == 8_934_560
            assert inst_data["prefix_cache_queries"] == 9_140_000
            assert inst_data["prefix_cache_hit_rate_pct"] == 97.8
            assert inst_data["kv_cache_size_tokens"] == 6_548_043
            assert inst_data["spec_decode_accept_rate"] == 1.6

            # Check /api/metrics returns cache summary + breakdown cache_hit_rate_pct
            metrics_resp = await client.get(
                "/api/metrics", params={"hours": 24, "group_by": "server"}
            )
            assert metrics_resp.status_code == 200
            m = metrics_resp.json()
            assert m["cache"]["request_cached_tokens"] == 100_000
            assert m["cache"]["request_hit_rate_pct"] == 95.2
            assert m["cache"]["engine_hits"] == 8_934_560
            assert m["cache"]["engine_hit_rate_pct"] == 97.8
            assert m["cache"]["effective_hit_rate_pct"] == 95.2
            assert m["cache"]["tokens_saved"] == 100_000
            assert m["cache"]["avg_spec_decode_accept_rate"] == 1.6
            assert m["cache"]["active_kv_cache_usage_pct"] == 14.5
            srv_row = next(r for r in m["breakdown"] if r["key"] == inst_id)
            assert srv_row["cache_hit_rate_pct"] == 95.2
            assert "host_id" in srv_row
            assert m["spend"]["input_time_pct"] is not None
            assert m["spend"]["output_time_pct"] is not None
            assert len(m["timeseries"]) >= 1
            assert m["timeseries"][-1]["cache_hit_rate_pct"] == 95.2


@pytest.mark.asyncio
async def test_streaming_log_persisted_when_client_closes_immediately(tmp_path: Path):
    """Ensure SSE requests are logged even when client disconnects right on [DONE]
    and /metrics capture runs slowly or fails."""
    import asyncio

    recipes_dir = tmp_path / "recipes"
    recipes_dir.mkdir()
    reg = RecipeRegistry(recipes_dir)
    reg.save_recipe(
        Recipe(
            id="qwen4-stream",
            name="Qwen4 Stream",
            model_id="Qwen/Qwen4-35B-A3B-FP8",
            served_model_name="qwen4-35b-a3b",
            image="vllm/vllm-openai:qwen4",
        )
    )
    settings = Settings(
        VAST_API_KEY="fake-key",
        MH_DATA_DIR=tmp_path / "data",
        MH_RECIPES_DIR=recipes_dir,
        MH_NOTIFICATIONS_ENABLED=False,
    )
    app = create_app(settings=settings, provider=FakeProvider(), start_monitor=False)

    sse_body = (
        'data: {"id":"cmpl-1","choices":[{"index":0,"delta":{"content":"Hi"}}]}\n\n'
        'data: {"id":"cmpl-1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":500,"completion_tokens":12}}\n\n'
        "data: [DONE]\n\n"
    )

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        launched = await client.post(
            "/api/instances/launch",
            json={"recipe_id": "qwen4-stream", "connection_mode": "direct"},
        )
        inst_id = launched.json()["instance"]["id"]
        await app.state.db.update_instance(
            inst_id,
            status="ready",
            startup_stage="ready",
            direct_url="http://fake-vllm.local:8000",
        )

        with respx.mock(assert_all_called=False) as mock:
            mock.post("http://fake-vllm.local:8000/v1/chat/completions").mock(
                return_value=httpx.Response(
                    200,
                    content=sse_body.encode("utf-8"),
                    headers={"content-type": "text/event-stream"},
                )
            )
            # Simulate /metrics failing/unreachable — must NOT prevent request logging!
            mock.get("http://fake-vllm.local:8000/metrics").mock(
                return_value=httpx.Response(503, text="unavailable")
            )

            # Close stream right after seeing [DONE] like OpenAI SDK / coding agents do
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                json={
                    "model": "qwen4-35b-a3b",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line == "data: [DONE]":
                        break

            # Let detached finalizer complete
            await asyncio.sleep(0.05)
            if app.state.manager._detached_tasks:
                await asyncio.gather(*list(app.state.manager._detached_tasks))

            logs = await client.get("/api/requests")
            assert logs.status_code == 200
            reqs = logs.json()["requests"]
            assert len(reqs) == 1
            assert reqs[0]["prompt_tokens"] == 500
            assert reqs[0]["completion_tokens"] == 12
