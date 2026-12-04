from pathlib import Path

from model_hosting.recipes import RecipeRegistry, build_onstart_script, build_serve_command


def test_builtin_qwen4_recipes_load():
    reg = RecipeRegistry(Path(__file__).resolve().parents[1] / "recipes")
    recipes = reg.list_recipes()
    ids = {r.id for r in recipes}
    assert "qwen4-35b-a3b-rtx6000" in ids
    assert "qwen4-35b-a3b-fp8" in ids
    assert "qwen4-35b-a3b-fp8-48gb" in ids

    rtx = reg.get("qwen4-35b-a3b-rtx6000")
    assert rtx is not None
    assert rtx.model_id == "Qwen/Qwen4-35B-A3B-FP8"
    assert rtx.image == "vllm/vllm-openai:qwen4"
    assert rtx.context_length == 1048576
    assert rtx.vision is True
    assert rtx.hardware.min_vram_gb >= 90
    assert rtx.hardware.min_compute_capability >= 10.0
    assert "RTX PRO 6000" in rtx.hardware.allowed_gpus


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
