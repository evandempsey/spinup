"""FastAPI proxy router exposing OpenAI (/v1/*) and Anthropic (/v1/messages) endpoints."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Any

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from model_hosting.config import Settings
from model_hosting.db import Database
from model_hosting.proxy.anthropic_translate import (
    anthropic_to_openai_request,
    estimate_anthropic_input_tokens,
    openai_to_anthropic_response,
    stream_openai_to_anthropic_sse,
)
from model_hosting.proxy.telemetry import (
    StreamMetrics,
    extract_non_stream_metrics,
    record_request_log,
)

if TYPE_CHECKING:
    from model_hosting.manager import InstanceManager

logger = logging.getLogger(__name__)


def _check_proxy_auth(request: Request, settings: Settings) -> None:
    expected = settings.proxy_api_key.strip()
    if not expected:
        return
    auth = request.headers.get("authorization", "")
    x_api_key = request.headers.get("x-api-key", "")
    token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    if token != expected and x_api_key.strip() != expected:
        raise HTTPException(status_code=401, detail="Invalid proxy API key")


def _backend_headers(
    backend: dict[str, Any], extra: dict[str, str] | None = None
) -> dict[str, str]:
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if extra:
        headers.update(extra)
    api_key = backend.get("api_key")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["x-api-key"] = str(api_key)
    return headers


def _no_backend_error(requested_model: str, protocol: str) -> JSONResponse:
    msg = (
        f"No ready GPU instance available for model '{requested_model or 'default'}'. "
        "Launch one from the dashboard or run `mh up <recipe>`."
    )
    if protocol == "anthropic":
        return JSONResponse(
            status_code=503,
            content={"type": "error", "error": {"type": "overloaded_error", "message": msg}},
        )
    return JSONResponse(
        status_code=503,
        content={"error": {"message": msg, "type": "service_unavailable", "code": "no_backend"}},
    )


async def _iter_sse_json_events(
    response: httpx.Response,
) -> AsyncIterator[tuple[bytes, dict[str, Any] | None]]:
    """Yield raw SSE lines/chunks while parsing JSON `data:` payloads for telemetry."""
    async for line in response.aiter_lines():
        raw = (line + "\n").encode("utf-8")
        parsed: dict[str, Any] | None = None
        if line.startswith("data:"):
            data_str = line[5:].strip()
            if data_str and data_str != "[DONE]":
                try:
                    obj = json.loads(data_str)
                    if isinstance(obj, dict):
                        parsed = obj
                except json.JSONDecodeError:
                    pass
        yield raw, parsed


def create_proxy_router(
    settings: Settings,
    db: Database,
    manager: InstanceManager,
    http_client: httpx.AsyncClient,
) -> APIRouter:
    router = APIRouter(tags=["proxy"])

    async def _safe_capture_cached(instance_id: str, prompt_tokens: int) -> int:
        try:
            return await manager.capture_request_cached_tokens(instance_id, prompt_tokens)
        except Exception as exc:
            logger.debug("Cache metrics capture failed for %s: %s", instance_id, exc)
            return 0

    def _schedule_stream_finalize(
        *,
        backend: dict[str, Any],
        protocol: str,
        endpoint: str,
        requested_model: str,
        resolved_model: str,
        status_code: int,
        started_at: float,
        sm: StreamMetrics,
        request_body: Any,
    ) -> None:
        """Persist streaming request log & cache stats off the request task so client
        disconnects right after [DONE] can never cancel telemetry logging."""
        finished_at = time.perf_counter()

        async def _finalize() -> None:
            try:
                await manager.touch_activity(backend["id"])
            except Exception as exc:
                logger.debug("touch_activity failed in stream finalize: %s", exc)
            cached = sm.cached_tokens
            if status_code < 400 and cached == 0 and sm.prompt_tokens > 0:
                cached = await _safe_capture_cached(backend["id"], sm.prompt_tokens)
                sm.cached_tokens = cached
            try:
                await record_request_log(
                    db,
                    instance_id=backend["id"],
                    recipe_id=backend["recipe_id"],
                    protocol=protocol,
                    endpoint=endpoint,
                    requested_model=requested_model,
                    resolved_model=resolved_model,
                    stream=True,
                    status_code=status_code,
                    started_at=started_at,
                    finished_at=finished_at,
                    first_token_at=sm.first_token_at,
                    prompt_tokens=sm.prompt_tokens,
                    completion_tokens=sm.completion_tokens,
                    cached_tokens=cached,
                    tool_calls_count=sm.tool_calls_count,
                    error=sm.error,
                    request_body=request_body,
                    response_body=sm.build_summary_response(),
                )
            except Exception as exc:
                logger.warning("Failed to persist stream request log: %s", exc)

        manager.schedule_background(_finalize())

    @router.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:
        _check_proxy_auth(request, settings)
        instances = await manager.list_instances(include_destroyed=False)
        ready = [i for i in instances if i["status"] == "ready" and i.get("backend_url")]
        now_ts = int(time.time())
        data: list[dict[str, Any]] = []
        seen: set[str] = set()

        if ready:
            default_inst = next((i for i in ready if i.get("is_default")), ready[0])
            data.append(
                {
                    "id": "default",
                    "object": "model",
                    "created": int(default_inst["created_at"]),
                    "owned_by": f"model-hosting ({default_inst['served_model_name']})",
                }
            )
            seen.add("default")

        for inst in ready:
            mid = str(inst["served_model_name"])
            if mid not in seen:
                seen.add(mid)
                data.append(
                    {
                        "id": mid,
                        "object": "model",
                        "created": int(inst["created_at"] or now_ts),
                        "owned_by": inst["provider"],
                    }
                )
        return {"object": "list", "data": data}

    # ---- OpenAI Chat & Legacy Completions ----

    async def _proxy_openai(request: Request, endpoint: str) -> Response:
        _check_proxy_auth(request, settings)
        started_at = time.perf_counter()
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        requested_model = str(body.get("model") or "default")
        backend = await manager.resolve_backend(requested_model)
        if not backend:
            await record_request_log(
                db,
                instance_id=None,
                recipe_id=None,
                protocol="openai",
                endpoint=endpoint,
                requested_model=requested_model,
                resolved_model="",
                stream=bool(body.get("stream")),
                status_code=503,
                started_at=started_at,
                error="No ready GPU backend available",
                request_body=body,
            )
            return _no_backend_error(requested_model, "openai")

        await manager.touch_activity(backend["id"])
        resolved_model = str(backend["served_model_name"])
        upstream_url = f"{backend['backend_url']}{endpoint}"
        upstream_body = dict(body)
        upstream_body["model"] = resolved_model
        is_stream = bool(upstream_body.get("stream"))
        if is_stream and endpoint == "/v1/chat/completions":
            stream_opts = dict(upstream_body.get("stream_options") or {})
            stream_opts.setdefault("include_usage", True)
            upstream_body["stream_options"] = stream_opts

        headers = _backend_headers(backend)

        if not is_stream:
            try:
                resp = await http_client.post(
                    upstream_url, json=upstream_body, headers=headers, timeout=600.0
                )
            except Exception as exc:
                await record_request_log(
                    db,
                    instance_id=backend["id"],
                    recipe_id=backend["recipe_id"],
                    protocol="openai",
                    endpoint=endpoint,
                    requested_model=requested_model,
                    resolved_model=resolved_model,
                    stream=False,
                    status_code=502,
                    started_at=started_at,
                    error=str(exc),
                    request_body=body,
                )
                raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc

            finished_at = time.perf_counter()
            await manager.touch_activity(backend["id"])
            try:
                resp_json = resp.json()
            except ValueError:
                resp_json = {"raw": resp.text}

            metrics = (
                extract_non_stream_metrics("openai", resp_json)
                if resp.status_code < 400 and isinstance(resp_json, dict)
                else {}
            )
            cached_tok = metrics.get("cached_tokens", 0)
            prompt_tok = metrics.get("prompt_tokens", 0)
            if resp.status_code < 400 and cached_tok == 0 and prompt_tok > 0:
                cached_tok = await _safe_capture_cached(backend["id"], prompt_tok)
            await record_request_log(
                db,
                instance_id=backend["id"],
                recipe_id=backend["recipe_id"],
                protocol="openai",
                endpoint=endpoint,
                requested_model=requested_model,
                resolved_model=resolved_model,
                stream=False,
                status_code=resp.status_code,
                started_at=started_at,
                finished_at=finished_at,
                prompt_tokens=prompt_tok,
                completion_tokens=metrics.get("completion_tokens", 0),
                cached_tokens=cached_tok,
                tool_calls_count=metrics.get("tool_calls_count", 0),
                error=None if resp.status_code < 400 else resp.text[:500],
                request_body=body,
                response_body=resp_json,
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )

        # Streaming SSE pass-through with live telemetry observation
        sm = StreamMetrics(started_at=started_at)

        async def _stream_generator() -> AsyncIterator[bytes]:
            status_code = 200
            try:
                async with http_client.stream(
                    "POST", upstream_url, json=upstream_body, headers=headers, timeout=600.0
                ) as upstream_resp:
                    status_code = upstream_resp.status_code
                    if status_code >= 400:
                        err_bytes = await upstream_resp.aread()
                        sm.error = err_bytes.decode("utf-8", errors="replace")[:500]
                        yield err_bytes
                        return
                    async for raw_line, parsed in _iter_sse_json_events(upstream_resp):
                        if parsed is not None:
                            sm.observe_openai_chunk(parsed)
                        yield raw_line
            except Exception as exc:
                status_code = 502
                sm.error = str(exc)
                err_payload = {"error": {"message": str(exc), "type": "proxy_error"}}
                yield f"data: {json.dumps(err_payload)}\n\n".encode()
            finally:
                _schedule_stream_finalize(
                    backend=backend,
                    protocol="openai",
                    endpoint=endpoint,
                    requested_model=requested_model,
                    resolved_model=resolved_model,
                    status_code=status_code,
                    started_at=started_at,
                    sm=sm,
                    request_body=body,
                )

        return StreamingResponse(
            _stream_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await _proxy_openai(request, "/v1/chat/completions")

    @router.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await _proxy_openai(request, "/v1/completions")

    # ---- OpenAI Responses API (/v1/responses — used by Codex CLI & OpenAI Responses SDK) ----

    @router.post("/v1/responses")
    async def openai_responses(request: Request) -> Response:
        _check_proxy_auth(request, settings)
        started_at = time.perf_counter()
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        requested_model = str(body.get("model") or "default")
        backend = await manager.resolve_backend(requested_model)
        if not backend:
            await record_request_log(
                db,
                instance_id=None,
                recipe_id=None,
                protocol="openai_responses",
                endpoint="/v1/responses",
                requested_model=requested_model,
                resolved_model="",
                stream=bool(body.get("stream")),
                status_code=503,
                started_at=started_at,
                error="No ready GPU backend available",
                request_body=body,
            )
            return _no_backend_error(requested_model, "openai")

        await manager.touch_activity(backend["id"])
        resolved_model = str(backend["served_model_name"])
        upstream_url = f"{backend['backend_url']}/v1/responses"
        upstream_body = dict(body)
        upstream_body["model"] = resolved_model
        is_stream = bool(upstream_body.get("stream"))
        headers = _backend_headers(backend)

        if not is_stream:
            try:
                resp = await http_client.post(
                    upstream_url, json=upstream_body, headers=headers, timeout=600.0
                )
            except Exception as exc:
                await record_request_log(
                    db,
                    instance_id=backend["id"],
                    recipe_id=backend["recipe_id"],
                    protocol="openai_responses",
                    endpoint="/v1/responses",
                    requested_model=requested_model,
                    resolved_model=resolved_model,
                    stream=False,
                    status_code=502,
                    started_at=started_at,
                    error=str(exc),
                    request_body=body,
                )
                raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc

            finished_at = time.perf_counter()
            await manager.touch_activity(backend["id"])
            try:
                resp_json = resp.json()
            except ValueError:
                resp_json = {"raw": resp.text}

            metrics = (
                extract_non_stream_metrics("openai_responses", resp_json)
                if resp.status_code < 400 and isinstance(resp_json, dict)
                else {}
            )
            cached_tokens = metrics.get("cached_tokens", 0)
            prompt_tokens = metrics.get("prompt_tokens", 0)
            if resp.status_code < 400 and cached_tokens == 0 and prompt_tokens > 0:
                cached_tokens = await _safe_capture_cached(backend["id"], prompt_tokens)
            await record_request_log(
                db,
                instance_id=backend["id"],
                recipe_id=backend["recipe_id"],
                protocol="openai_responses",
                endpoint="/v1/responses",
                requested_model=requested_model,
                resolved_model=resolved_model,
                stream=False,
                status_code=resp.status_code,
                started_at=started_at,
                finished_at=finished_at,
                prompt_tokens=prompt_tokens,
                completion_tokens=metrics.get("completion_tokens", 0),
                cached_tokens=cached_tokens,
                tool_calls_count=metrics.get("tool_calls_count", 0),
                error=None if resp.status_code < 400 else resp.text[:500],
                request_body=body,
                response_body=resp_json,
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )

        sm = StreamMetrics(started_at=started_at)

        async def _responses_stream() -> AsyncIterator[bytes]:
            status_code = 200
            try:
                async with http_client.stream(
                    "POST", upstream_url, json=upstream_body, headers=headers, timeout=600.0
                ) as upstream_resp:
                    status_code = upstream_resp.status_code
                    if status_code >= 400:
                        err_bytes = await upstream_resp.aread()
                        sm.error = err_bytes.decode("utf-8", errors="replace")[:500]
                        yield err_bytes
                        return
                    async for raw_line, parsed in _iter_sse_json_events(upstream_resp):
                        if parsed is not None:
                            sm.observe_responses_event(parsed)
                        yield raw_line
            except Exception as exc:
                status_code = 502
                sm.error = str(exc)
                err_ev = {"type": "error", "message": str(exc)}
                yield f"event: error\ndata: {json.dumps(err_ev)}\n\n".encode()
            finally:
                _schedule_stream_finalize(
                    backend=backend,
                    protocol="openai_responses",
                    endpoint="/v1/responses",
                    requested_model=requested_model,
                    resolved_model=resolved_model,
                    status_code=status_code,
                    started_at=started_at,
                    sm=sm,
                    request_body=body,
                )

        return StreamingResponse(
            _responses_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.get("/v1/responses/{response_id}")
    async def get_openai_response(response_id: str, request: Request) -> Response:
        _check_proxy_auth(request, settings)
        backend = await manager.resolve_backend("default")
        if not backend:
            return _no_backend_error("default", "openai")
        resp = await http_client.get(
            f"{backend['backend_url']}/v1/responses/{response_id}",
            headers=_backend_headers(backend),
            timeout=60.0,
        )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )

    @router.post("/v1/responses/{response_id}/cancel")
    async def cancel_openai_response(response_id: str, request: Request) -> Response:
        _check_proxy_auth(request, settings)
        backend = await manager.resolve_backend("default")
        if not backend:
            return _no_backend_error("default", "openai")
        resp = await http_client.post(
            f"{backend['backend_url']}/v1/responses/{response_id}/cancel",
            headers=_backend_headers(backend),
            timeout=30.0,
        )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json"),
        )

    # ---- Anthropic Messages API (/v1/messages & /v1/messages/count_tokens) ----

    @router.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Response:
        _check_proxy_auth(request, settings)
        started_at = time.perf_counter()
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc

        requested_model = str(body.get("model") or "default")
        backend = await manager.resolve_backend(requested_model)
        if not backend:
            await record_request_log(
                db,
                instance_id=None,
                recipe_id=None,
                protocol="anthropic",
                endpoint="/v1/messages",
                requested_model=requested_model,
                resolved_model="",
                stream=bool(body.get("stream")),
                status_code=503,
                started_at=started_at,
                error="No ready GPU backend available",
                request_body=body,
            )
            return _no_backend_error(requested_model, "anthropic")

        await manager.touch_activity(backend["id"])
        resolved_model = str(backend["served_model_name"])
        is_stream = bool(body.get("stream"))
        use_native = bool(backend.get("anthropic_native"))

        extra_headers: dict[str, str] = {}
        for h in ("anthropic-version", "anthropic-beta"):
            if request.headers.get(h):
                extra_headers[h] = request.headers[h]
        extra_headers.setdefault("anthropic-version", "2023-06-01")
        headers = _backend_headers(backend, extra=extra_headers)

        # Path A: Native Anthropic /v1/messages pass-through (vLLM supports this natively!)
        if use_native:
            native_url = f"{backend['backend_url']}/v1/messages"
            native_body = dict(body)
            native_body["model"] = resolved_model

            if not is_stream:
                try:
                    resp = await http_client.post(
                        native_url, json=native_body, headers=headers, timeout=600.0
                    )
                except Exception as exc:
                    await record_request_log(
                        db,
                        instance_id=backend["id"],
                        recipe_id=backend["recipe_id"],
                        protocol="anthropic",
                        endpoint="/v1/messages",
                        requested_model=requested_model,
                        resolved_model=resolved_model,
                        stream=False,
                        status_code=502,
                        started_at=started_at,
                        error=str(exc),
                        request_body=body,
                    )
                    raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc

                # If backend doesn't actually implement /v1/messages (e.g. vLLM Rust frontend returns 501),
                # fall through to our built-in Anthropic <-> OpenAI translator and cache anthropic_native=0
                if resp.status_code in (404, 405, 501):
                    await db.update_instance(backend["id"], anthropic_native=0)
                else:
                    finished_at = time.perf_counter()
                    await manager.touch_activity(backend["id"])
                    try:
                        resp_json = resp.json()
                    except ValueError:
                        resp_json = {"raw": resp.text}
                    metrics = (
                        extract_non_stream_metrics("anthropic", resp_json)
                        if resp.status_code < 400 and isinstance(resp_json, dict)
                        else {}
                    )
                    cached_tokens = metrics.get("cached_tokens", 0)
                    prompt_tokens = metrics.get("prompt_tokens", 0)
                    if resp.status_code < 400 and cached_tokens == 0 and prompt_tokens > 0:
                        cached_tokens = await _safe_capture_cached(backend["id"], prompt_tokens)
                    await record_request_log(
                        db,
                        instance_id=backend["id"],
                        recipe_id=backend["recipe_id"],
                        protocol="anthropic",
                        endpoint="/v1/messages",
                        requested_model=requested_model,
                        resolved_model=resolved_model,
                        stream=False,
                        status_code=resp.status_code,
                        started_at=started_at,
                        finished_at=finished_at,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=metrics.get("completion_tokens", 0),
                        cached_tokens=cached_tokens,
                        tool_calls_count=metrics.get("tool_calls_count", 0),
                        error=None if resp.status_code < 400 else resp.text[:500],
                        request_body=body,
                        response_body=resp_json,
                    )
                    return Response(
                        content=resp.content,
                        status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"),
                    )
            else:
                sm = StreamMetrics(started_at=started_at)

                async def _native_anthropic_stream() -> AsyncIterator[bytes]:
                    status_code = 200
                    try:
                        async with http_client.stream(
                            "POST", native_url, json=native_body, headers=headers, timeout=600.0
                        ) as upstream_resp:
                            status_code = upstream_resp.status_code
                            if status_code in (404, 405, 501):
                                await db.update_instance(backend["id"], anthropic_native=0)
                                # Transparently fall back to OpenAI streaming translation
                                openai_url = f"{backend['backend_url']}/v1/chat/completions"
                                openai_body = anthropic_to_openai_request(
                                    body, target_model=resolved_model
                                )
                                async with http_client.stream(
                                    "POST",
                                    openai_url,
                                    json=openai_body,
                                    headers=_backend_headers(backend),
                                    timeout=600.0,
                                ) as fb_resp:
                                    status_code = fb_resp.status_code
                                    if status_code >= 400:
                                        err_text = (await fb_resp.aread()).decode(
                                            "utf-8", errors="replace"
                                        )
                                        sm.error = err_text[:500]
                                        err_ev = {
                                            "type": "error",
                                            "error": {"type": "api_error", "message": sm.error},
                                        }
                                        yield f"event: error\ndata: {json.dumps(err_ev)}\n\n".encode()
                                        return

                                    async def _fb_chunks() -> AsyncIterator[dict[str, Any]]:
                                        async for _, parsed in _iter_sse_json_events(fb_resp):
                                            if parsed is not None:
                                                sm.observe_openai_chunk(parsed)
                                                yield parsed

                                    async for frame in stream_openai_to_anthropic_sse(
                                        _fb_chunks(), requested_model=requested_model
                                    ):
                                        yield frame
                                return
                            if status_code >= 400:
                                err_bytes = await upstream_resp.aread()
                                sm.error = err_bytes.decode("utf-8", errors="replace")[:500]
                                yield err_bytes
                                return
                            async for raw_line, parsed in _iter_sse_json_events(upstream_resp):
                                if parsed is not None:
                                    sm.observe_anthropic_event(parsed)
                                yield raw_line
                    except Exception as exc:
                        status_code = 502
                        sm.error = str(exc)
                        err_ev = {
                            "type": "error",
                            "error": {"type": "api_error", "message": str(exc)},
                        }
                        yield f"event: error\ndata: {json.dumps(err_ev)}\n\n".encode()
                    finally:
                        _schedule_stream_finalize(
                            backend=backend,
                            protocol="anthropic",
                            endpoint="/v1/messages",
                            requested_model=requested_model,
                            resolved_model=resolved_model,
                            status_code=status_code,
                            started_at=started_at,
                            sm=sm,
                            request_body=body,
                        )

                return StreamingResponse(
                    _native_anthropic_stream(),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
                )

        # Path B: Translate Anthropic /v1/messages <-> OpenAI /v1/chat/completions
        openai_url = f"{backend['backend_url']}/v1/chat/completions"
        openai_body = anthropic_to_openai_request(body, target_model=resolved_model)

        if not is_stream:
            try:
                resp = await http_client.post(
                    openai_url, json=openai_body, headers=_backend_headers(backend), timeout=600.0
                )
            except Exception as exc:
                await record_request_log(
                    db,
                    instance_id=backend["id"],
                    recipe_id=backend["recipe_id"],
                    protocol="anthropic",
                    endpoint="/v1/messages",
                    requested_model=requested_model,
                    resolved_model=resolved_model,
                    stream=False,
                    status_code=502,
                    started_at=started_at,
                    error=str(exc),
                    request_body=body,
                )
                raise HTTPException(status_code=502, detail=f"Upstream error: {exc}") from exc

            await manager.touch_activity(backend["id"])
            if resp.status_code >= 400:
                await record_request_log(
                    db,
                    instance_id=backend["id"],
                    recipe_id=backend["recipe_id"],
                    protocol="anthropic",
                    endpoint="/v1/messages",
                    requested_model=requested_model,
                    resolved_model=resolved_model,
                    stream=False,
                    status_code=resp.status_code,
                    started_at=started_at,
                    error=resp.text[:500],
                    request_body=body,
                    response_body=resp.text,
                )
                return JSONResponse(
                    status_code=resp.status_code,
                    content={
                        "type": "error",
                        "error": {"type": "api_error", "message": resp.text[:500]},
                    },
                )

            finished_at = time.perf_counter()
            anthropic_resp = openai_to_anthropic_response(
                resp.json(), requested_model=requested_model
            )
            metrics = extract_non_stream_metrics("anthropic", anthropic_resp)
            cached_tokens = metrics["cached_tokens"]
            if cached_tokens == 0 and metrics["prompt_tokens"] > 0:
                cached_tokens = await _safe_capture_cached(backend["id"], metrics["prompt_tokens"])
            await record_request_log(
                db,
                instance_id=backend["id"],
                recipe_id=backend["recipe_id"],
                protocol="anthropic",
                endpoint="/v1/messages",
                requested_model=requested_model,
                resolved_model=resolved_model,
                stream=False,
                status_code=200,
                started_at=started_at,
                finished_at=finished_at,
                prompt_tokens=metrics["prompt_tokens"],
                completion_tokens=metrics["completion_tokens"],
                cached_tokens=cached_tokens,
                tool_calls_count=metrics["tool_calls_count"],
                request_body=body,
                response_body=anthropic_resp,
            )
            return JSONResponse(content=anthropic_resp)

        # Streaming translation: OpenAI SSE -> Anthropic SSE
        sm = StreamMetrics(started_at=started_at)

        async def _translated_stream() -> AsyncIterator[bytes]:
            status_code = 200
            try:
                async with http_client.stream(
                    "POST",
                    openai_url,
                    json=openai_body,
                    headers=_backend_headers(backend),
                    timeout=600.0,
                ) as upstream_resp:
                    status_code = upstream_resp.status_code
                    if status_code >= 400:
                        err_text = (await upstream_resp.aread()).decode("utf-8", errors="replace")
                        sm.error = err_text[:500]
                        err_ev = {
                            "type": "error",
                            "error": {"type": "api_error", "message": sm.error},
                        }
                        yield f"event: error\ndata: {json.dumps(err_ev)}\n\n".encode()
                        return

                    async def _chunk_iter() -> AsyncIterator[dict[str, Any]]:
                        async for _, parsed in _iter_sse_json_events(upstream_resp):
                            if parsed is not None:
                                sm.observe_openai_chunk(parsed)
                                yield parsed

                    async for frame in stream_openai_to_anthropic_sse(
                        _chunk_iter(), requested_model=requested_model
                    ):
                        yield frame
            except Exception as exc:
                status_code = 502
                sm.error = str(exc)
                err_ev = {"type": "error", "error": {"type": "api_error", "message": str(exc)}}
                yield f"event: error\ndata: {json.dumps(err_ev)}\n\n".encode()
            finally:
                _schedule_stream_finalize(
                    backend=backend,
                    protocol="anthropic",
                    endpoint="/v1/messages",
                    requested_model=requested_model,
                    resolved_model=resolved_model,
                    status_code=status_code,
                    started_at=started_at,
                    sm=sm,
                    request_body=body,
                )

        return StreamingResponse(
            _translated_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.post("/v1/messages/count_tokens")
    async def anthropic_count_tokens(request: Request) -> Response:
        _check_proxy_auth(request, settings)
        body = await request.json()
        requested_model = str(body.get("model") or "default")
        backend = await manager.resolve_backend(requested_model)
        if backend and backend.get("anthropic_native"):
            try:
                native_body = dict(body)
                native_body["model"] = backend["served_model_name"]
                resp = await http_client.post(
                    f"{backend['backend_url']}/v1/messages/count_tokens",
                    json=native_body,
                    headers=_backend_headers(backend),
                    timeout=15.0,
                )
                if resp.status_code == 200:
                    return Response(
                        content=resp.content, status_code=200, media_type="application/json"
                    )
            except Exception:
                pass
        return JSONResponse({"input_tokens": estimate_anthropic_input_tokens(body)})

    return router
