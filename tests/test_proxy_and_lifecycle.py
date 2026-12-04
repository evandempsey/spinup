import time
from pathlib import Path

import httpx
import pytest
import respx

from model_hosting.config import Settings
from model_hosting.providers.base import (
    CloudProvider,
    CreateInstanceParams,
    GPUOffer,
    RemoteInstance,
)
from model_hosting.recipes import HardwareRequirements
from model_hosting.server import create_app


class FakeProvider(CloudProvider):
    name = "vast"

    def __init__(self) -> None:
        self.destroyed: list[str] = []
        self.stopped: list[str] = []
        self.instances: dict[str, RemoteInstance] = {}

    async def search_offers(
        self,
        requirements: HardwareRequirements,
        limit: int = 15,
        blocked_host_ids: set[str] | None = None,
    ) -> list[GPUOffer]:
        return [
            GPUOffer(
                provider="vast",
                offer_id="999",
                gpu_name="H100 SXM",
                num_gpus=1,
                vram_per_gpu_gb=80.0,
                total_vram_gb=80.0,
                compute_capability=9.0,
                host_ram_gb=128.0,
                disk_space_gb=500.0,
                inet_down_mbps=1000.0,
                inet_up_mbps=1000.0,
                dph_total=1.50,
                reliability=0.995,
                verified=True,
                geolocation="US",
            )
        ]

    async def create_instance(self, params: CreateInstanceParams) -> str:
        cid = "777001"
        self.instances[cid] = RemoteInstance(
            provider="vast",
            provider_instance_id=cid,
            label=params.label,
            actual_status="running",
            gpu_name="H100 SXM",
            num_gpus=1,
            dph_total=1.50,
            disk_gb=params.disk_gb,
            public_ipaddr="127.0.0.1",
            direct_port=18000,
        )
        return cid

    async def list_instances(self) -> list[RemoteInstance]:
        return list(self.instances.values())

    async def get_instance(self, provider_instance_id: str) -> RemoteInstance | None:
        return self.instances.get(provider_instance_id)

    async def stop_instance(self, provider_instance_id: str) -> None:
        self.stopped.append(provider_instance_id)
        if provider_instance_id in self.instances:
            self.instances[provider_instance_id].actual_status = "exited"

    async def start_instance(self, provider_instance_id: str) -> None:
        if provider_instance_id in self.instances:
            self.instances[provider_instance_id].actual_status = "running"

    async def destroy_instance(self, provider_instance_id: str) -> None:
        self.destroyed.append(provider_instance_id)
        self.instances.pop(provider_instance_id, None)

    async def fetch_logs(self, provider_instance_id: str, tail: int = 200) -> str:
        return "INFO vllm ready"

    async def check_account(self) -> dict:
        return {"provider": "vast", "connected": True, "credit": 42.5, "ssh_keys_count": 1}


@pytest.mark.asyncio
async def test_end_to_end_proxy_anthropic_openai_and_idle_shutdown(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    settings = Settings(
        VAST_API_KEY="fake-key",
        MH_DATA_DIR=tmp_path / "data",
        MH_RECIPES_DIR=repo_root / "recipes",
        MH_DEFAULT_IDLE_TIMEOUT_MINUTES=15,
        MH_DEFAULT_IDLE_ACTION="destroy",
    )
    fake_provider = FakeProvider()

    mock_router = respx.MockRouter(assert_all_called=False)
    # Upstream native vLLM Anthropic + OpenAI endpoints
    mock_router.post("http://upstream-vllm:8000/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "qwen4-35b-a3b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello from Qwen4!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            },
        )
    )
    mock_router.post("http://upstream-vllm:8000/v1/responses").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "resp_1",
                "object": "response",
                "status": "completed",
                "model": "qwen4-35b-a3b",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Responses API hello!"}],
                    }
                ],
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "input_tokens_details": {"cached_tokens": 4},
                },
            },
        )
    )
    mock_router.post("http://upstream-vllm:8000/v1/messages").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "qwen4-35b-a3b",
                "content": [{"type": "text", "text": "Anthropic hello from Qwen4!"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 20, "output_tokens": 8},
            },
        )
    )
    # Non-native OpenAI-only backend for translation fallback test
    mock_router.post("http://upstream-oai-only:8000/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Translated response!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 4},
            },
        )
    )

    upstream_http = httpx.AsyncClient(transport=httpx.MockTransport(mock_router.handler))
    app = create_app(
        settings=settings,
        provider=fake_provider,
        start_monitor=False,
        http_client=upstream_http,
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 1. Dashboard serves built React HTML
            idx = await client.get("/")
            assert idx.status_code == 200
            assert "Model Hosting" in idx.text

            # 2. Recipes & live offers API
            rec = await client.get("/api/recipes")
            assert rec.status_code == 200
            assert any(r["id"] == "qwen4-35b-a3b-fp8" for r in rec.json()["recipes"])

            offers = await client.get("/api/recipes/qwen4-35b-a3b-fp8/offers")
            assert offers.status_code == 200
            assert offers.json()["offers"][0]["gpu_name"] == "H100 SXM"

            # 3. Register a ready native-Anthropic backend (simulating ready vLLM)
            reg = await client.post(
                "/api/instances/register-custom",
                json={
                    "name": "qwen4-35b-a3b-fp8",
                    "base_url": "http://upstream-vllm:8000",
                    "served_model_name": "qwen4-35b-a3b",
                    "anthropic_native": True,
                    "make_default": True,
                },
            )
            assert reg.status_code == 200

            # 4. /v1/models lists both default and qwen4-35b-a3b
            models = await client.get("/v1/models")
            model_ids = {m["id"] for m in models.json()["data"]}
            assert {"default", "qwen4-35b-a3b"}.issubset(model_ids)

            # 5. OpenAI /v1/chat/completions proxy
            oai = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "default",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert oai.status_code == 200
            assert oai.json()["choices"][0]["message"]["content"] == "Hello from Qwen4!"

            # 6. OpenAI Responses API (/v1/responses — used by Codex CLI)
            resp_api = await client.post(
                "/v1/responses",
                json={"model": "qwen4-35b-a3b", "input": "hi from codex"},
            )
            assert resp_api.status_code == 200
            assert resp_api.json()["output"][0]["content"][0]["text"] == "Responses API hello!"

            # 7. Anthropic /v1/messages native pass-through (even with Claude Code model name!)
            anth = await client.post(
                "/v1/messages",
                json={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert anth.status_code == 200
            assert anth.json()["content"][0]["text"] == "Anthropic hello from Qwen4!"

            # 7. Anthropic /v1/messages translated fallback on an OpenAI-only backend
            await client.post(
                "/api/instances/register-custom",
                json={
                    "name": "sglang-model",
                    "base_url": "http://upstream-oai-only:8000",
                    "served_model_name": "oai-only-model",
                    "anthropic_native": False,
                    "make_default": False,
                },
            )
            anth_tr = await client.post(
                "/v1/messages",
                json={
                    "model": "oai-only-model",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert anth_tr.status_code == 200
            assert anth_tr.json()["content"][0]["text"] == "Translated response!"

            # 8. Count tokens fallback works
            ct = await client.post(
                "/v1/messages/count_tokens",
                json={
                    "model": "oai-only-model",
                    "messages": [{"role": "user", "content": "hello world"}],
                },
            )
            assert ct.status_code == 200
            assert ct.json()["input_tokens"] > 0

            # 9. Requests & Metrics recorded in SQLite
            reqs = await client.get("/api/requests")
            assert len(reqs.json()["requests"]) == 4
            metrics = await client.get("/api/metrics")
            assert metrics.json()["requests"]["total"] == 4
            assert metrics.json()["requests"]["prompt_tokens"] == 57
            assert metrics.json()["requests"]["completion_tokens"] == 23

            # 10. Launch on FakeProvider + test idle auto-destroy
            launched = await client.post(
                "/api/instances/launch",
                json={
                    "recipe_id": "qwen4-35b-a3b-fp8",
                    "idle_timeout_minutes": 10,
                    "idle_action": "destroy",
                    "connection_mode": "direct",
                },
            )
            assert launched.status_code == 200
            vast_inst_id = launched.json()["instance"]["id"]

            # Simulate instance became ready and has been idle for 15 minutes
            past = time.time() - (15 * 60)
            await app.state.db.update_instance(
                vast_inst_id,
                status="ready",
                ready_at=past,
                last_request_at=past,
            )
            await app.state.manager._check_idle_timeout(vast_inst_id, time.time())
            assert "777001" in fake_provider.destroyed
            after = await app.state.db.get_instance(vast_inst_id)
            assert after is not None and after["status"] == "destroyed"

    await upstream_http.aclose()
