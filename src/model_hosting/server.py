"""FastAPI application factory mounting the LLM proxy, management API, and web dashboard."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from model_hosting.api.routes import create_api_router
from model_hosting.config import Settings, get_settings
from model_hosting.db import Database
from model_hosting.manager import InstanceManager
from model_hosting.providers.base import CloudProvider
from model_hosting.providers.runpod import RunpodProvider
from model_hosting.providers.vast import VastProvider
from model_hosting.proxy.router import create_proxy_router
from model_hosting.recipes import RecipeRegistry


def _web_dist_dir() -> Path:
    candidates = [
        Path.cwd() / "web" / "dist",
        Path(__file__).resolve().parents[2] / "web" / "dist",
    ]
    for path in candidates:
        if (path / "index.html").is_file():
            return path
    return candidates[0]


def create_app(
    settings: Settings | None = None,
    provider: CloudProvider | None = None,
    providers: dict[str, CloudProvider] | None = None,
    start_monitor: bool = True,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    db = Database(cfg.db_path)
    recipes = RecipeRegistry(cfg.recipes_dir)
    primary_provider = provider or VastProvider(api_key=cfg.vast_api_key)
    provider_map: dict[str, CloudProvider] = dict(providers or {})
    provider_map.setdefault(primary_provider.name, primary_provider)
    provider_map.setdefault("runpod", RunpodProvider(api_key=cfg.runpod_api_key))
    manager = InstanceManager(
        settings=cfg,
        db=db,
        recipes=recipes,
        provider=primary_provider,
        providers=provider_map,
    )
    owns_http = http_client is None
    proxy_http = http_client or httpx.AsyncClient(
        timeout=httpx.Timeout(connect=15.0, read=600.0, write=60.0, pool=15.0)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        await db.connect()
        if start_monitor:
            await manager.start()
        try:
            yield
        finally:
            await manager.close()
            if owns_http:
                await proxy_http.aclose()
            await db.close()

    app = FastAPI(
        title="Model Hosting Proxy & Control Plane",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            f"http://{cfg.host}:{cfg.port}",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.db = db
    app.state.recipes = recipes
    app.state.manager = manager

    app.include_router(create_proxy_router(cfg, db, manager, proxy_http))
    app.include_router(create_api_router(cfg, db, recipes, manager))

    dist_dir = _web_dist_dir()
    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/", include_in_schema=False)
    @app.get("/instances", include_in_schema=False)
    @app.get("/requests", include_in_schema=False)
    @app.get("/metrics", include_in_schema=False)
    @app.get("/recipes", include_in_schema=False)
    async def serve_index() -> object:
        index = dist_dir / "index.html"
        if index.is_file():
            return FileResponse(index)
        return HTMLResponse(
            "<h1>Model Hosting Proxy is running</h1>"
            "<p>OpenAI endpoint: <code>/v1/chat/completions</code> · "
            "Anthropic endpoint: <code>/v1/messages</code> · "
            "API docs: <a href='/docs'>/docs</a></p>"
            "<p>Build the dashboard with <code>cd web && npm install && npm run build</code>.</p>"
        )

    return app


app = create_app()
