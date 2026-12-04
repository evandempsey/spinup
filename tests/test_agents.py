from model_hosting.agents import build_agent_launch


def test_build_claude_launch():
    spec = build_agent_launch(
        agent="claude",
        base_url="http://127.0.0.1:41880",
        model="qwen4-35b-a3b",
        context_length=1048576,
        binary_override="/usr/local/bin/claude",
    )
    assert spec.agent == "claude"
    assert spec.protocol == "anthropic"
    assert spec.env_overrides["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:41880"
    assert spec.env_overrides["ANTHROPIC_MODEL"] == "qwen4-35b-a3b"
    assert spec.env_overrides["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert spec.argv == ["/usr/local/bin/claude", "--model", "qwen4-35b-a3b"]


def test_build_codex_launch():
    spec = build_agent_launch(
        agent="codex",
        base_url="http://127.0.0.1:41880",
        model="qwen4-35b-a3b",
        context_length=1048576,
        cwd="/tmp/repo",
        binary_override="/usr/local/bin/codex",
    )
    assert spec.agent == "codex"
    assert spec.protocol == "openai_responses"
    assert spec.env_overrides["OPENAI_BASE_URL"] == "http://127.0.0.1:41880/v1"
    joined = " ".join(spec.argv)
    assert 'model_providers.model-hosting.wire_api="responses"' in joined
    assert 'model_providers.model-hosting.base_url="http://127.0.0.1:41880/v1"' in joined
    assert "model_context_window=1048576" in joined
    assert "-C /tmp/repo" in joined


def test_build_kolega_launch_tui_and_ask():
    spec = build_agent_launch(
        agent="kolega-code",
        base_url="http://127.0.0.1:41880",
        model="qwen4-35b-a3b",
        context_length=1048576,
        max_output_tokens=65536,
        vision=True,
        cwd="/tmp/repo",
        binary_override="/usr/local/bin/kolega-code",
    )
    assert spec.agent == "kolega-code"
    assert spec.argv[:2] == ["/usr/local/bin/kolega-code", "tui"]
    assert "--provider" in spec.argv
    assert "--fast-provider" in spec.argv
    assert "custom:cli" in spec.argv
    assert "--endpoint-url" in spec.argv
    assert "http://127.0.0.1:41880/v1" in spec.argv
    assert "--endpoint-context" in spec.argv
    assert "1048576" in spec.argv
    assert "--endpoint-vision" in spec.argv
    assert spec.argv[-1] == "/tmp/repo"

    ask_spec = build_agent_launch(
        agent="kc",
        base_url="http://127.0.0.1:41880",
        model="qwen4-35b-a3b",
        style="anthropic",
        extra_args=["ask", "summarize", "readme"],
        binary_override="/usr/local/bin/kolega-code",
    )
    assert ask_spec.argv[:2] == ["/usr/local/bin/kolega-code", "ask"]
    assert "http://127.0.0.1:41880" in ask_spec.argv
    assert "anthropic" in ask_spec.argv
    assert ask_spec.argv[-2:] == ["summarize", "readme"]


def test_build_opencode_pi_and_omp_launches():
    import json

    oc = build_agent_launch(
        agent="opencode",
        base_url="http://127.0.0.1:41880",
        model="qwen4-35b-a3b",
        context_length=1048576,
        max_output_tokens=65536,
        binary_override="/opt/homebrew/bin/opencode",
    )
    assert oc.agent == "opencode"
    cfg = json.loads(oc.env_overrides["OPENCODE_CONFIG_CONTENT"])
    assert cfg["model"] == "model-hosting/qwen4-35b-a3b"
    assert cfg["provider"]["model-hosting"]["options"]["baseURL"] == "http://127.0.0.1:41880/v1"
    assert (
        cfg["provider"]["model-hosting"]["models"]["qwen4-35b-a3b"]["limit"]["context"] == 1048576
    )

    pi = build_agent_launch(
        agent="pi",
        base_url="http://127.0.0.1:41880",
        model="qwen4-35b-a3b",
        context_length=1048576,
        binary_override="/usr/local/bin/pi",
    )
    assert pi.agent == "pi"
    assert pi.argv[:5] == [
        "/usr/local/bin/pi",
        "--provider",
        "model-hosting",
        "--model",
        "qwen4-35b-a3b",
    ]
    assert pi.config_file_update is not None
    assert pi.config_file_update[0].name == "models.json"
    assert "http://127.0.0.1:41880/v1" in pi.config_file_update[1]

    omp = build_agent_launch(
        agent="omp",
        base_url="http://127.0.0.1:41880",
        model="qwen4-35b-a3b",
        context_length=1048576,
        cwd="/tmp/repo",
        binary_override="/usr/local/bin/omp",
    )
    assert omp.agent == "omp"
    assert "--model=model-hosting/qwen4-35b-a3b" in omp.argv
    assert "--smol=model-hosting/qwen4-35b-a3b" in omp.argv
    assert "--cwd=/tmp/repo" in omp.argv
    assert omp.config_file_update is not None
    assert omp.config_file_update[0].name == "models.yml"
    assert "http://127.0.0.1:41880/v1" in omp.config_file_update[1]
