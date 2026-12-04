from pathlib import Path

import httpx
import pytest
import respx

from model_hosting.config import Settings
from model_hosting.providers.base import CreateInstanceParams
from model_hosting.providers.runpod import RUNPOD_BASE_URL, RunpodProvider
from model_hosting.providers.vast import strip_vast_ssh_noise
from model_hosting.recipes import HardwareRequirements, Recipe, RecipeRegistry
from model_hosting.server import create_app
from tests.test_proxy_and_lifecycle import FakeProvider


def test_strip_vast_ssh_noise():
    raw = "\n".join(
        [
            "Fri Dec  4 10:29:05 UTC 2026",
            "Warning: Permanently added 'ssh8.vast.ai' (ED25519) to the list of known hosts.",
            "Error: remote port forwarding failed for listen port 19668",
            'Connection from ::1 port 44890 on ::1 port 22 rdomain ""',
            'chroot("/run/sshd"): Operation not permitted',
            "[model-hosting] Starting recipe=qwen4-35b-a3b-rtx6000",
            "INFO vllm ready on port 8000",
        ]
    )
    cleaned = strip_vast_ssh_noise(raw)
    assert "Starting recipe=qwen4-35b-a3b-rtx6000" in cleaned
    assert "INFO vllm ready on port 8000" in cleaned
    assert "remote port forwarding failed" not in cleaned
    assert 'chroot("/run/sshd")' not in cleaned
    assert "[filtered 5 repetitive Vast SSH daemon lines]" in cleaned


@pytest.mark.asyncio
async def test_runpod_provider_offers_and_lifecycle():
    with respx.mock(base_url=RUNPOD_BASE_URL) as mock:
        mock.get("/catalog/gpu-types").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "NVIDIA RTX PRO 6000 Blackwell",
                            "displayName": "RTX PRO 6000 Blackwell",
                            "memoryInGb": 96,
                            "securePrice": 1.69,
                        },
                        {
                            "id": "NVIDIA RTX 4090",
                            "displayName": "RTX 4090",
                            "memoryInGb": 24,
                            "securePrice": 0.44,
                        },
                    ]
                },
            )
        )
        mock.post("/pods").mock(return_value=httpx.Response(200, json={"id": "pod_abc123"}))
        mock.get("/pods").mock(
            return_value=httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "pod_abc123",
                            "name": "mh:qwen4",
                            "desiredStatus": "RUNNING",
                            "gpuTypeId": "NVIDIA RTX PRO 6000 Blackwell",
                            "gpuCount": 1,
                            "costPerHr": 1.69,
                            "volumeInGb": 140,
                        }
                    ]
                },
            )
        )
        mock.post("/pods/pod_abc123/action").mock(
            return_value=httpx.Response(200, json={"status": "ok"})
        )
        mock.delete("/pods/pod_abc123").mock(return_value=httpx.Response(200, json={}))

        async with httpx.AsyncClient() as client:
            prov = RunpodProvider(api_key="rp-test", client=client)
            offers = await prov.search_offers(
                HardwareRequirements(min_vram_gb=80, min_compute_capability=10.0)
            )
            assert len(offers) == 1
            assert offers[0].offer_id == "NVIDIA RTX PRO 6000 Blackwell"
            assert offers[0].dph_total == 1.69

            pod_id = await prov.create_instance(
                CreateInstanceParams(
                    offer_id=offers[0].offer_id,
                    image="vllm/vllm-openai:qwen4",
                    disk_gb=140,
                    label="mh:qwen4",
                    onstart="echo hello",
                )
            )
            assert pod_id == "pod_abc123"
            pods = await prov.list_instances()
            assert pods[0].direct_url == "https://pod_abc123-8000.proxy.runpod.net"
            await prov.stop_instance("pod_abc123")
            await prov.start_instance("pod_abc123")
            await prov.destroy_instance("pod_abc123")


@pytest.mark.asyncio
async def test_blocked_hosts_recipe_crud_and_spend_cap(tmp_path: Path):
    recipes_dir = tmp_path / "recipes"
    recipes_dir.mkdir()
    reg = RecipeRegistry(recipes_dir)
    reg.save_recipe(
        Recipe(
            id="demo-model",
            name="Demo Model",
            model_id="org/demo",
            image="vllm/vllm-openai:latest",
        )
    )

    settings = Settings(
        VAST_API_KEY="fake-key",
        MH_DATA_DIR=tmp_path / "data",
        MH_RECIPES_DIR=recipes_dir,
        MH_NOTIFICATIONS_ENABLED=False,
    )
    fake_provider = FakeProvider()
    app = create_app(settings=settings, provider=fake_provider, start_monitor=False)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client,
    ):
        # 1. Blocked hosts CRUD
        res = await client.post(
            "/api/blocked-hosts",
            json={"provider": "vast", "host_id": "424242", "reason": "broken sshd"},
        )
        assert res.status_code == 200
        assert res.json()["blocked_hosts"][0]["host_id"] == "424242"

        un = await client.delete("/api/blocked-hosts/vast/424242")
        assert un.status_code == 200
        assert un.json()["blocked_hosts"] == []

        # 2. Recipe CRUD via API
        created = await client.post(
            "/api/recipes",
            json={
                "id": "custom-test-model",
                "name": "Custom Test Model",
                "model_id": "org/custom",
                "image": "vllm/vllm-openai:latest",
                "context_length": 131072,
            },
        )
        assert created.status_code == 200
        assert (recipes_dir / "custom-test-model.yaml").is_file()

        deleted = await client.delete("/api/recipes/custom-test-model")
        assert deleted.status_code == 200
        assert not (recipes_dir / "custom-test-model.yaml").exists()

        # 3. Spend cap guardrail auto-destroys instance when exceeded
        launched = await client.post(
            "/api/instances/launch",
            json={
                "recipe_id": "demo-model",
                "max_spend_usd": 1.0,
                "connection_mode": "direct",
            },
        )
        assert launched.status_code == 200
        inst_id = launched.json()["instance"]["id"]
        await app.state.db.update_instance(inst_id, accrued_cost_usd=1.25)
        await app.state.manager.sync_and_check_once(force_provider_sync=False)
        assert "777001" in fake_provider.destroyed
        row = await app.state.db.get_instance(inst_id)
        assert row is not None and row["status"] == "destroyed"

        # 4. SPA routes return 200 HTML so browser refreshes stay on the page
        for path in ("/instances", "/requests", "/metrics", "/recipes"):
            page = await client.get(path)
            assert page.status_code == 200
            assert "Model Hosting" in page.text

        # 5. Per-server and per-model metrics filtering & grouping
        m_srv = await client.get("/api/metrics", params={"hours": 0, "group_by": "server"})
        assert m_srv.status_code == 200
        m_data = m_srv.json()
        assert m_data["group_by"] == "server"
        assert any(r["key"] == inst_id for r in m_data["breakdown"])
        assert any(i["id"] == inst_id for i in m_data["filters"]["instances"])

        m_mod = await client.get(
            "/api/metrics",
            params={"hours": 0, "group_by": "model", "instance_id": inst_id},
        )
        assert m_mod.status_code == 200
        assert m_mod.json()["spend"]["total_usd"] >= 1.25
