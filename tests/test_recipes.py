import subprocess
from pathlib import Path

from model_hosting.recipes import RecipeRegistry, build_onstart_script, build_serve_command


def test_builtin_single_gpu_recipes_load():
    reg = RecipeRegistry(Path(__file__).resolve().parents[1] / "recipes")
    recipes = reg.list_recipes()
    ids = {r.id for r in recipes}

    # Deprecated / redundant starter recipes stay removed
    for removed in (
        "glm-4.5-air-fp8",
        "glm-4.5-air-sglang",
        "qwen3-coder-30b-a3b-fp8",
        "qwen3-coder-30b-a3b-sglang",
        "inkling-2-mini-sglang",
        "inkling-2-mini-unbound",
        "qwen4-35b-a3b-fp8-48gb",
        "qwen4-35b-a3b-rtx6000",
        "qwen3.8-27b-bf16",
        "qwen3.8-27b-abliterated-bf16",
    ):
        assert removed not in ids

    # Stock single-GPU recipes (1 curated recipe per model)
    expected_stock = {
        "qwen4-35b-a3b-fp8",
        "inkling-2-mini",
        "qwen3.8-27b-fp8",
        "raon-1-mini-nvfp4",
        "minicpm5-15b-a2.5b",
    }
    assert expected_stock.issubset(ids)

    # Abliterated / uncensored single-GPU recipes carry explicit UI tags
    expected_uncensored = {
        "qwen4-35b-a3b-uncensored-nvfp4",
        "inkling-2-mini-uncensored",
        "qwen3.8-27b-abliterated-nvfp4",
    }
    assert expected_uncensored.issubset(ids)
    for rid in expected_uncensored:
        rec = reg.get(rid)
        assert rec is not None
        lower_tags = {t.lower() for t in rec.tags}
        assert "uncensored" in lower_tags
        assert "abliterated" in lower_tags
        assert rec.hardware.num_gpus == 1

    qwen4 = reg.get("qwen4-35b-a3b-fp8")
    assert qwen4 is not None
    assert qwen4.model_id == "Qwen/Qwen4-35B-A3B-FP8"
    assert qwen4.image == "vllm/vllm-openai:qwen4"
    assert qwen4.context_length == 1048576
    assert qwen4.vision is True
    assert qwen4.hardware.min_vram_gb >= 72
    assert qwen4.hardware.min_host_ram_gb >= 64
    assert "RTX PRO 6000" in qwen4.hardware.preferred_gpus


def test_builtin_multi_gpu_flagship_recipes_load():
    reg = RecipeRegistry(Path(__file__).resolve().parents[1] / "recipes")
    expected_multi = {
        "step-3.7-flash-nvfp4": 2,
        "minimax-m3.1-flash": 4,
        "step-5-preview-nvfp4": 4,
    }
    for rid, expected_gpus in expected_multi.items():
        rec = reg.get(rid)
        assert rec is not None, f"Missing multi-GPU recipe {rid}"
        assert rec.hardware.num_gpus == expected_gpus
        assert "multi-gpu" in {t.lower() for t in rec.tags}
        assert rec.anthropic_native is True

    step5 = reg.get("step-5-preview-nvfp4")
    assert step5 is not None
    assert set(step5.hardware.allowed_gpus) >= {"H200", "B300"}
    assert "B200" not in step5.hardware.allowed_gpus

    minimax = reg.get("minimax-m3.1-flash")
    assert minimax is not None
    assert minimax.engine == "custom"
    cmd = build_serve_command(minimax, api_key="mh_secret")
    assert "--tensor-parallel-size 4" in cmd
    assert "sparse_attention_config" in cmd


def test_build_serve_and_onstart_script():
    reg = RecipeRegistry(Path(__file__).resolve().parents[1] / "recipes")
    recipe = reg.get("qwen4-35b-a3b-fp8")
    assert recipe is not None

    cmd = build_serve_command(recipe, api_key="mh_secret")
    assert "vllm serve Qwen/Qwen4-35B-A3B-FP8" in cmd
    assert "--served-model-name qwen4-35b-a3b" in cmd
    assert "--api-key mh_secret" in cmd
    assert "--tool-call-parser qwen4" in cmd
    assert "--reasoning-parser qwen4" in cmd

    script = build_onstart_script(recipe, api_key="mh_secret", hf_token="hf_test123")
    assert "export HF_HOME=/workspace/hf-cache" in script
    assert "export VLLM_USE_RUST_FRONTEND=1" in script
    assert "export HF_TOKEN=hf_test123" in script
    assert "/var/log/model-server.log" in script


def test_all_builtin_recipes_generate_valid_bash_scripts():
    reg = RecipeRegistry(Path(__file__).resolve().parents[1] / "recipes")
    for recipe in reg.list_recipes():
        script = build_onstart_script(recipe, api_key="mh_test_key", hf_token="hf_test")
        res = subprocess.run(
            ["bash", "-n"],
            input=script,
            text=True,
            capture_output=True,
            check=False,
        )
        assert res.returncode == 0, f"bash -n failed for {recipe.id}: {res.stderr}"


def test_extract_max_model_len_from_v1_models():
    from model_hosting.manager import InstanceManager

    vllm_payload = {
        "object": "list",
        "data": [
            {"id": "other-model", "max_model_len": 32768},
            {"id": "inkling-2-mini", "max_model_len": 180032},
        ],
    }
    assert InstanceManager._extract_max_model_len(vllm_payload, "inkling-2-mini") == 180032
    assert InstanceManager._extract_max_model_len(vllm_payload, "unknown") == 32768
    assert InstanceManager._extract_max_model_len({"data": []}, "x") is None


def test_offer_region_matching():
    from model_hosting.manager import InstanceManager

    assert InstanceManager._offer_matches_region("France, FR", "eu") is True
    assert InstanceManager._offer_matches_region("Texas, US", "eu") is False
    assert InstanceManager._offer_matches_region("Texas, US", "na") is True
    assert InstanceManager._offer_matches_region("Texas, US", "us") is True
    assert InstanceManager._offer_matches_region("Tokyo, JP", "apac") is True
    assert InstanceManager._offer_matches_region("Beijing, CN", "all") is True
    assert InstanceManager._offer_matches_region("France, FR", "france") is True
