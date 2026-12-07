"""Tests for the extensible 3-tier recipe verifier, DB persistence, and API routes."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
import respx

from model_hosting.config import Settings
from model_hosting.db import Database
from model_hosting.recipes import HardwareRequirements, Recipe, RecipeRegistry
from model_hosting.verifier import (
    CheckResult,
    PreflightContext,
    detect_fatal_log_issue,
    parse_docker_image_ref,
    run_live_verification,
    run_preflight,
)


def _sample_recipe(**overrides) -> Recipe:
    base = {
        "id": "demo-model",
        "name": "Demo Model",
        "description": "Demo model for verifier testing.",
        "tags": ["coding"],
        "model_id": "demo-org/Demo-Model-NVFP4",
        "served_model_name": "demo-model",
        "engine": "vllm",
        "image": "vllm/vllm-openai:nightly",
        "port": 8000,
        "anthropic_native": True,
        "context_length": 131072,
        "max_output_tokens": 16384,
        "vision": False,
        "args": ["--trust-remote-code", "--max-model-len", "auto"],
        "hardware": HardwareRequirements(
            num_gpus=1,
            min_vram_gb=48,
            min_compute_capability=10.0,
            min_host_ram_gb=32,
            min_disk_gb=90,
        ),
    }
    base.update(overrides)
    return Recipe.model_validate(base)


def test_parse_docker_image_ref():
    assert parse_docker_image_ref("vllm/vllm-openai:nightly") == (
        "registry-1.docker.io",
        "vllm/vllm-openai",
        "nightly",
    )
    assert parse_docker_image_ref("python:3.12") == (
        "registry-1.docker.io",
        "library/python",
        "3.12",
    )
    assert parse_docker_image_ref("ghcr.io/my-org/custom-vllm:v1") == (
        "ghcr.io",
        "my-org/custom-vllm",
        "v1",
    )


def test_detect_fatal_log_issue_matches_known_failures_and_ignores_benign():
    oom = detect_fatal_log_issue(
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 666 MiB"
    )
    assert oom is not None and oom[0] == "cuda_oom"

    fi = detect_fatal_log_issue(
        "RuntimeError: flashinfer-cubin version (0.7.6) does not match flashinfer version (0.6.16)."
    )
    assert fi is not None and fi[0] == "flashinfer_version_mismatch"

    kern = detect_fatal_log_issue("CUDA error: no kernel image is available for execution")
    assert kern is not None and kern[0] == "no_kernel_image"

    mamba = detect_fatal_log_issue(
        "ValueError: max_num_seqs (256) exceeds available Mamba cache blocks (110)"
    )
    assert mamba is not None and mamba[0] == "mamba_cache_slots"

    nccl = detect_fatal_log_issue(
        "NCCL error in: /pytorch/torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp"
    )
    assert nccl is not None and nccl[0] == "nccl_error"

    # Benign Raon prewarm message must NOT trigger false abort
    assert (
        detect_fatal_log_issue("[raon-kda] FUSED_FLOW prewarm skipped: No module named 'fla'")
        is None
    )


@pytest.mark.asyncio
async def test_preflight_happy_path_and_extensibility():
    recipe = _sample_recipe()
    settings = Settings.model_construct(vast_api_key="", runpod_api_key="", hf_token="")

    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://huggingface.co/api/models/demo-org/Demo-Model-NVFP4").mock(
            return_value=httpx.Response(
                200,
                json={
                    "gated": False,
                    "siblings": [
                        {"rfilename": "model-00001.safetensors", "size": 12 * 1024**3},
                        {"rfilename": "model-00002.safetensors", "size": 10 * 1024**3},
                    ],
                },
            )
        )
        mock.get("https://huggingface.co/demo-org/Demo-Model-NVFP4/resolve/main/config.json").mock(
            return_value=httpx.Response(
                200,
                json={"architectures": ["DemoForCausalLM"], "max_position_embeddings": 262144},
            )
        )
        mock.get("https://auth.docker.io/token").mock(
            return_value=httpx.Response(200, json={"token": "tok123"})
        )
        mock.get("https://registry-1.docker.io/v2/vllm/vllm-openai/manifests/nightly").mock(
            return_value=httpx.Response(
                200,
                json={
                    "manifests": [
                        {"platform": {"os": "linux", "architecture": "amd64"}},
                        {"platform": {"os": "linux", "architecture": "arm64"}},
                    ]
                },
            )
        )

        report = await run_preflight(recipe, settings, check_offers=False)
        assert report.passed is True
        assert report.failures == 0
        assert report.warnings == 0
        by_name = {c.name: c for c in report.checks}
        assert by_name["bash_syntax"].status == "pass"
        assert by_name["hf_weights"].status == "pass"
        assert by_name["hf_weights"].metrics["weights_gb"] == 22.0
        assert by_name["hf_config"].status == "pass"
        assert by_name["docker_image"].status == "pass"
        assert by_name["cloud_offers"].status == "skip"

    # Custom check extensibility
    async def custom_check(ctx: PreflightContext) -> CheckResult:
        return CheckResult(
            name="custom_tp_check",
            label="Custom TP Check",
            status="pass",
            detail=f"Checked {ctx.recipe.id}",
        )

    custom_report = await run_preflight(
        recipe, settings, checks=[("custom_tp_check", custom_check)]
    )
    assert custom_report.passed is True
    assert len(custom_report.checks) == 1
    assert custom_report.checks[0].name == "custom_tp_check"


@pytest.mark.asyncio
async def test_preflight_catches_placeholder_repo_oom_and_bad_docker_tag():
    settings = Settings.model_construct(vast_api_key="", runpod_api_key="", hf_token="")

    # 1. Empty placeholder repo (0.0 GB) + missing Docker tag + unguarded multi-command custom start
    bad_recipe = _sample_recipe(
        engine="custom",
        start_command="pip install foo && vllm serve bar",
        image="vllm/vllm-openai:does-not-exist",
    )
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://huggingface.co/api/models/demo-org/Demo-Model-NVFP4").mock(
            return_value=httpx.Response(200, json={"gated": False, "siblings": []})
        )
        mock.get("https://huggingface.co/demo-org/Demo-Model-NVFP4/resolve/main/config.json").mock(
            return_value=httpx.Response(404)
        )
        mock.get("https://auth.docker.io/token").mock(
            return_value=httpx.Response(200, json={"token": "tok123"})
        )
        mock.get("https://registry-1.docker.io/v2/vllm/vllm-openai/manifests/does-not-exist").mock(
            return_value=httpx.Response(404)
        )

        report = await run_preflight(bad_recipe, settings, check_offers=False)
        assert report.passed is False
        by_name = {c.name: c for c in report.checks}
        assert by_name["bash_syntax"].status == "fail"
        assert by_name["hf_weights"].status == "fail"
        assert "0.0 GB" in by_name["hf_weights"].detail
        assert by_name["docker_image"].status == "fail"

    # 2. Weights exceed VRAM budget (46 GB on 48 GB card -> >= 92%)
    tight_recipe = _sample_recipe()
    with respx.mock(assert_all_called=False) as mock:
        mock.get("https://huggingface.co/api/models/demo-org/Demo-Model-NVFP4").mock(
            return_value=httpx.Response(
                200,
                json={
                    "gated": False,
                    "siblings": [{"rfilename": "model.safetensors", "size": 46 * 1024**3}],
                },
            )
        )
        report2 = await run_preflight(
            tight_recipe, settings, check_offers=False, only={"hf_weights"}
        )
        assert report2.passed is False
        assert report2.checks[0].status == "fail"
        assert "OOM" in report2.checks[0].detail


@pytest.mark.asyncio
async def test_live_verification_6_checks_and_db_persistence(tmp_path: Path):
    instance = {
        "id": "vast-12345",
        "recipe_id": "inkling-2-mini",
        "served_model_name": "inkling-2-mini",
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "gpu_name": "RTX PRO 4500",
        "anthropic_native": False,
        "api_key": "mh_secret",
    }

    sse_stream = (
        'data: {"choices":[{"delta":{"reasoning_content":"17*23 = 391"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"391"}}],"usage":{"completion_tokens":12}}\n\n'
        "data: [DONE]\n\n"
    )
    prometheus_sample = (
        "sglang:spec_accept_length 1.85\nsglang:token_usage 0.12\nsglang:cache_hit_rate 0.50\n"
    )

    with respx.mock(assert_all_called=False) as mock:
        mock.get("http://127.0.0.1:41880/v1/models").mock(
            return_value=httpx.Response(
                200,
                json={"data": [{"id": "inkling-2-mini", "max_model_len": 262144}]},
            )
        )

        def _chat_handler(request: httpx.Request) -> httpx.Response:
            body = request.read().decode("utf-8")
            if '"stream": true' in body or '"stream":true' in body:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    content=sse_stream.encode("utf-8"),
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city": "Dublin"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )

        mock.post("http://127.0.0.1:41880/v1/chat/completions").mock(side_effect=_chat_handler)
        mock.post("http://127.0.0.1:41880/v1/messages").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "type": "message",
                    "content": [{"type": "text", "text": "PONG"}],
                },
            )
        )
        mock.get("http://127.0.0.1:18000/metrics").mock(
            return_value=httpx.Response(200, text=prometheus_sample)
        )

        report = await run_live_verification(
            instance,
            proxy_base_url="http://127.0.0.1:41880",
            backend_base_url="http://127.0.0.1:18000",
        )
        assert report.passed is True
        assert report.passed_count == 6
        assert report.total_count == 6
        assert report.actual_context_length == 262144
        assert report.spec_decode_accept_rate == 1.85

    # Verify DB persistence & latest lookup
    db = Database(tmp_path / "test.db")
    await db.connect()
    try:
        saved = await db.save_recipe_verification(report.model_dump())
        assert saved["recipe_id"] == "inkling-2-mini"
        latest = await db.get_latest_recipe_verifications()
        assert "inkling-2-mini" in latest
        assert latest["inkling-2-mini"]["passed"] is True
        assert latest["inkling-2-mini"]["actual_context_length"] == 262144
        assert len(latest["inkling-2-mini"]["checks"]) == 6
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_live_verification_catches_leaked_think_tags():
    instance = {
        "id": "vast-999",
        "recipe_id": "broken-parser",
        "served_model_name": "broken-model",
        "gpu_name": "RTX 5090",
        "anthropic_native": True,
        "api_key": "",
    }
    sse_leaked = (
        'data: {"choices":[{"delta":{"content":"<think>let me calculate</think>391"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://127.0.0.1:41880/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_leaked.encode("utf-8"),
            )
        )
        report = await run_live_verification(
            instance,
            proxy_base_url="http://127.0.0.1:41880",
            only={"streaming_chat", "reasoning_parser"},
        )
        assert report.passed is False
        by_name = {c.name: c for c in report.checks}
        assert by_name["reasoning_parser"].status == "fail"
        assert by_name["reasoning_parser"].metrics["leaked_think_tag"] is True


def test_builtin_recipes_pass_offline_bash_syntax_check():
    reg = RecipeRegistry(Path(__file__).resolve().parents[1] / "recipes")
    settings = Settings.model_construct(vast_api_key="", runpod_api_key="", hf_token="")
    import asyncio

    async def _run() -> None:
        for rec in reg.list_recipes():
            rep = await run_preflight(
                rec, settings, check_offers=False, only={"bash_syntax", "multi_gpu_topology"}
            )
            assert rep.passed is True, f"{rec.id} failed offline checks: {rep.checks}"

    asyncio.run(_run())


@pytest.mark.asyncio
async def test_multi_gpu_topology_catches_missing_or_mismatched_tp():
    settings = Settings.model_construct(vast_api_key="", runpod_api_key="", hf_token="")

    missing_tp = _sample_recipe(
        hardware=HardwareRequirements(num_gpus=4, min_vram_gb=90),
        args=["--trust-remote-code"],
    )
    rep1 = await run_preflight(
        missing_tp, settings, check_offers=False, only={"multi_gpu_topology"}
    )
    assert rep1.passed is False
    assert "no --tensor-parallel-size" in rep1.checks[0].detail

    wrong_tp = _sample_recipe(
        hardware=HardwareRequirements(num_gpus=4, min_vram_gb=90),
        args=["--tensor-parallel-size", "2"],
    )
    rep2 = await run_preflight(wrong_tp, settings, check_offers=False, only={"multi_gpu_topology"})
    assert rep2.passed is False
    assert "mismatch" in rep2.checks[0].detail.lower()

    good_tp = _sample_recipe(
        hardware=HardwareRequirements(num_gpus=4, min_vram_gb=90),
        args=["--tp-size", "4"],
    )
    rep3 = await run_preflight(good_tp, settings, check_offers=False, only={"multi_gpu_topology"})
    assert rep3.passed is True
    assert rep3.checks[0].metrics["tp"] == 4
