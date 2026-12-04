import httpx
import pytest
import respx

from model_hosting.providers.base import CreateInstanceParams
from model_hosting.providers.vast import VAST_BASE_URL, VastProvider
from model_hosting.recipes import HardwareRequirements


@pytest.mark.asyncio
async def test_vast_search_offers_and_create():
    with respx.mock(base_url=VAST_BASE_URL) as mock:
        mock.post("/bundles/").mock(
            return_value=httpx.Response(
                200,
                json={
                    "offers": [
                        {
                            "id": 1000,
                            "gpu_name": "GB10",
                            "num_gpus": 1,
                            "gpu_ram": 131072,
                            "cpu_ram": 131072,
                            "disk_space": 500,
                            "inet_down": 1000.0,
                            "inet_up": 500.0,
                            "dph_total": 0.25,
                            "reliability2": 0.995,
                            "verified": True,
                            "compute_cap": 1210,
                            "cpu_arch": "arm64",
                            "geolocation": "US",
                        },
                        {
                            "id": 1002,
                            "gpu_name": "H100 SXM",
                            "num_gpus": 1,
                            "gpu_ram": 81920,
                            "cpu_ram": 131072,
                            "disk_space": 500,
                            "inet_down": 1200.5,
                            "inet_up": 800.0,
                            "dph_total": 1.85,
                            "reliability2": 0.995,
                            "verified": True,
                            "compute_cap": 900,
                            "geolocation": "US",
                            "direct_port_count": 4,
                        },
                        {
                            "id": 1001,
                            "gpu_name": "RTX PRO 6000",
                            "num_gpus": 1,
                            "gpu_ram": 98304,
                            "cpu_ram": 98304,
                            "disk_space": 400,
                            "inet_down": 900.0,
                            "inet_up": 500.0,
                            "dph_total": 1.35,
                            "reliability2": 0.992,
                            "verified": True,
                            "compute_cap": 1200,
                            "geolocation": "DE",
                            "direct_port_count": 2,
                        },
                    ]
                },
            )
        )
        mock.put("/asks/1001/").mock(
            return_value=httpx.Response(200, json={"success": True, "new_contract": 554321})
        )
        mock.get("/instances/").mock(
            return_value=httpx.Response(
                200,
                json={
                    "instances": [
                        {
                            "id": 554321,
                            "label": "mh:qwen4-35b-a3b-fp8",
                            "actual_status": "running",
                            "gpu_name": "RTX PRO 6000",
                            "num_gpus": 1,
                            "dph_total": 1.35,
                            "disk_space": 130,
                            "ssh_host": "ssh5.vast.ai",
                            "ssh_port": 31234,
                            "public_ipaddr": "1.2.3.4",
                            "ports": {"8000/tcp": [{"HostIp": "0.0.0.0", "HostPort": "48000"}]},
                        }
                    ]
                },
            )
        )
        mock.put("/instances/554321/").mock(
            return_value=httpx.Response(200, json={"success": True})
        )
        mock.delete("/instances/554321/").mock(
            return_value=httpx.Response(200, json={"success": True})
        )

        async with httpx.AsyncClient() as client:
            provider = VastProvider(api_key="test-key", client=client)
            offers = await provider.search_offers(
                HardwareRequirements(min_vram_gb=78, min_compute_capability=8.9, min_host_ram_gb=48)
            )
            assert len(offers) == 2
            assert offers[0].offer_id == "1001"
            assert offers[0].vram_per_gpu_gb == 96.0
            assert offers[0].compute_capability == 12.0
            assert offers[0].host_ram_gb == 96.0

            contract_id = await provider.create_instance(
                CreateInstanceParams(
                    offer_id="1001",
                    image="vllm/vllm-openai:qwen4",
                    disk_gb=130,
                    label="mh:qwen4-35b-a3b-fp8",
                    onstart="echo hi",
                )
            )
            assert contract_id == "554321"

            inst = await provider.get_instance("554321")
            assert inst is not None
            assert inst.ssh_host == "ssh5.vast.ai"
            assert inst.ssh_port == 31234
            assert inst.direct_port == 48000

            await provider.stop_instance("554321")
            await provider.start_instance("554321")
            await provider.destroy_instance("554321")


@pytest.mark.asyncio
async def test_vast_add_ssh_key():
    with respx.mock(base_url=VAST_BASE_URL) as mock:
        mock.get("/ssh/").mock(
            side_effect=[
                httpx.Response(200, json=[]),
                httpx.Response(
                    200,
                    json=[
                        {
                            "id": 1,
                            "public_key": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest user@mac",
                        }
                    ],
                ),
            ]
        )
        mock.post("/ssh/").mock(return_value=httpx.Response(200, json={"success": True}))

        async with httpx.AsyncClient() as client:
            provider = VastProvider(api_key="test-key", client=client)
            res = await provider.add_ssh_key("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAITest user@mac")
            assert res["already_present"] is False
            assert res["ssh_keys_count"] == 1
