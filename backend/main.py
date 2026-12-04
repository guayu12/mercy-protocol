import os
import base64
import hashlib
import io
import wave
import re
import sys
import asyncio
import ipaddress
import json
import logging
from pathlib import Path
from urllib.parse import urlsplit

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

# Ensure backend directory is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from contextlib import AsyncExitStack, asynccontextmanager
from typing import Literal, Optional
from core.env import load_env

LOCAL_XIAOXUN = os.environ.get("MERCY_XIAOXUN_LOCAL") == "1"
if not LOCAL_XIAOXUN:
    load_env()

from core import log_bus, runtime_logs
from core import config_service
from core import xiaoxun_human_budget as model_budget
from core.config_service import (
    ActiveRequest,
    ConfigApiError,
    KeyRequest,
    ModelsRequest,
    ProfilesRequest,
)
from core.agent.graph import (
    close_graph,
    init_graph,
    process_query,
)
from core import media_store, session_store, speech_queue, usage_stats, task_pilot
from core.gemini_file_cache import cleanup_gemini_files, gemini_file_cleanup_loop
from core.personas import resolve_turn_persona, resolve_voice
from core.provider_errors import classify as classify_provider_error
from core.runtime import load_snapshot
from core.runtime_config import current_config
from core.safe_fetch import DownloadTooLarge, SafeFetchError, safe_media_fetcher
from core.speech import synthesize
from core.speakable import to_speakable

task_pilot_service: task_pilot.TaskPilot | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    with runtime_logs.running(os.environ.get("MERCY_XIAOXUN_DATA") if LOCAL_XIAOXUN else None):
        async with _services(app):
            yield


@asynccontextmanager
async def _services(app: FastAPI):
    global task_pilot_service
    if LOCAL_XIAOXUN:
        from core.xiaoxun_chat import XiaoxunChat
        directory = Path(os.environ["MERCY_XIAOXUN_DATA"]).resolve(strict=True)
        if not (directory / ".xiaoxun-demo").is_file():
            raise RuntimeError("isolated demo directory marker missing")
        companion = XiaoxunChat(directory)
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(companion.tasks.pilot.close)
            cleanup.push_async_callback(session_store.close_store)
            await session_store.init_store(str(directory / "session.db"))
            cleanup.push_async_callback(media_store.close_store)
            await media_store.init_store(str(directory / "session.db"))
            app.state.companion = companion
            task_pilot_service = companion.tasks.pilot
            try:
                yield
            finally:
                task_pilot_service = None
        return
    store_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "session.db"
    )
    await session_store.init_store(store_path)
    await media_store.init_store(store_path)
    cleanup_task = asyncio.create_task(gemini_file_cleanup_loop())
    try:
        await init_graph()
        if task_pilot.enabled():
            task_pilot_service = task_pilot.TaskPilot(
                Path(store_path).with_name("task-pilot.db")
            )
            task_pilot_service.ledger.recover()
        yield
    finally:
        if task_pilot_service is not None:
            await task_pilot_service.close()
            task_pilot_service = None
        cleanup_task.cancel()
        await asyncio.gather(cleanup_task, return_exceptions=True)
        await close_graph()
        try:
            await asyncio.wait_for(
                cleanup_gemini_files(delete_all=True),
                timeout=GEMINI_FILE_SHUTDOWN_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError:
            runtime_logs.event(logging.WARNING, "gemini.shutdown_cleanup_timeout")
        except Exception as exc:
            runtime_logs.event(logging.WARNING, "gemini.shutdown_cleanup_failed", error_type=type(exc).__name__)
        await media_store.close_store()
        await session_store.close_store()

app = FastAPI(title="Mercy Protocol — AI Judicial Interface", version="2.0.0", lifespan=lifespan)

UPLOAD_MULTIPART_OVERHEAD = 1024 * 1024
GEMINI_FILE_SHUTDOWN_TIMEOUT_SECONDS = 10
GRACEFUL_SHUTDOWN_SECONDS = 3


@app.middleware("http")
async def reject_oversized_upload_request(request: Request, call_next):
    if LOCAL_XIAOXUN and request.url.path.startswith("/api/"):
        path = request.url.path
        if request.method == "POST" and request.headers.get("origin") not in (
            None, str(request.base_url).rstrip("/"), *CORS_ORIGINS
        ):
            return JSONResponse(status_code=403, content={"detail": "unexpected_origin"})
        speech_check = request.method == "HEAD" and path.startswith("/api/speech/")
        audition = request.method in {"HEAD", "POST"} and path.startswith("/api/xiaoxun/audition/")
        if not speech_check and not audition and path not in {"/api/xiaoxun/delivery", "/api/xiaoxun/recover-delivery", "/api/xiaoxun/voice-capture", "/api/xiaoxun/transcribe", "/api/upload", "/api/chat", "/api/logs", "/api/stats", "/api/capabilities"} and not (
            request.method == "GET" and path.startswith(("/api/tasks/", "/api/session/", "/api/speech/", "/api/media/"))
        ):
            return JSONResponse(status_code=404, content={"detail": "unavailable_in_local_pilot"})
    if request.method == "POST" and request.url.path == "/api/upload":
        try:
            content_length = int(request.headers.get("content-length", "0"))
        except ValueError:
            content_length = 0
        if content_length > media_store.VIDEO_LIMIT + UPLOAD_MULTIPART_OVERHEAD:
            return JSONResponse(
                status_code=413,
                content={"detail": "Upload exceeds size limit"},
            )
    response = await call_next(request)
    if LOCAL_XIAOXUN and request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


DEFAULT_CORS_ORIGINS = [
    "http://localhost:1420",   # Vite dev server (tauri dev)
    "http://127.0.0.1:1420",
    "http://localhost:5173",   # Vite default port
    "http://127.0.0.1:5173",
    "tauri://localhost",       # Tauri on macOS / Linux
    "http://tauri.localhost",  # Tauri v2 on Windows (Surface)
    "https://tauri.localhost",
]


def _effective_cors_origins() -> list[str]:
    configured = os.environ.get("CORS_ORIGINS")
    if not configured:
        return DEFAULT_CORS_ORIGINS
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


CORS_ORIGINS = _effective_cors_origins()

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Range"],
    expose_headers=["Accept-Ranges", "Content-Range", "Content-Length", "X-Content-Type-Options"],
)


def _loopback_host(value: str | None) -> bool:
    if not value:
        return False
    value = value.strip().strip("[]")
    if value.lower() == "localhost":
        return True
    try:
        address = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_loopback


def _allowed_config_host(value: str | None) -> bool:
    if not value:
        return False
    value = value.strip().lower()
    if value.startswith("[::1]"):
        hostname, suffix = "[::1]", value[5:]
        if suffix and (
            not suffix.startswith(":")
            or not suffix[1:].isdigit()
            or not 0 <= int(suffix[1:]) <= 65535
        ):
            return False
    else:
        hostname, separator, port = value.partition(":")
        suffix = f":{port}" if separator else ""
        if separator and (not port.isdigit() or not 0 <= int(port) <= 65535):
            return False
    return hostname in {"127.0.0.1", "localhost", "[::1]"} and (
        not suffix or suffix.startswith(":")
    )


def _config_client_is_local(request: Request) -> bool:
    backend_host = os.environ.get("BACKEND_HOST", "127.0.0.1")
    client_host = request.client.host if request.client else None
    return _loopback_host(backend_host) and _loopback_host(client_host)


async def _require_local_config_request(request: Request, schema):
    if (
        not _config_client_is_local(request)
        or not _allowed_config_host(request.headers.get("host"))
        or request.headers.get("origin") not in CORS_ORIGINS
        or "*" in CORS_ORIGINS
    ):
        raise ConfigApiError(403, "forbidden", "只能在本机修改配置")
    content_type = request.headers.get("content-type", "")
    if content_type.split(";", 1)[0].strip().lower() != "application/json":
        raise ConfigApiError(415, "unsupported_media_type", "仅支持 JSON 请求")
    try:
        content_length = int(request.headers.get("content-length", "0"))
    except ValueError:
        raise ConfigApiError(400, "invalid_request", "请求格式不正确") from None
    if content_length < 0:
        raise ConfigApiError(400, "invalid_request", "请求格式不正确")
    if content_length > 65536:
        raise ConfigApiError(413, "payload_too_large", "请求内容过大")
    body = await request.body()
    if len(body) > 65536:
        raise ConfigApiError(413, "payload_too_large", "请求内容过大")
    return config_service.parse_payload(body, schema)


@app.exception_handler(ConfigApiError)
async def _config_api_error_handler(_request: Request, error: ConfigApiError):
    return JSONResponse(status_code=error.status_code, content=error.payload)

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

class ScreenState(BaseModel):
    viewing_report_id: Optional[str] = None
    stage_media_ids: list[str] = Field(default_factory=list)
    stage_current_media_id: Optional[str] = None


class Interrupted(BaseModel):
    turn_id: str
    spoken_sentence_ids: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    message: str
    model_tier: Literal["normal", "max"] = "normal"
    image_base64: Optional[str] = None  # raw base64 or full data: URL
    thread_id: str = "default_user"
    attachments: list[str] = Field(default_factory=list)
    screen_state: Optional[ScreenState] = None
    interrupted: Optional[Interrupted] = None
    avatar_action_ids: list[str] = Field(default_factory=list)
    persona_id: str | None = None
    voice_id: str | None = None
    mode: Literal["investigation", "chat"] | None = None
    task: task_pilot.TaskCommand | None = None
    local_request_id: str | None = Field(default=None, max_length=100)


def _require_allowed_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    if origin is None:
        return
    if LOCAL_XIAOXUN and origin == str(request.base_url).rstrip("/"):
        return
    if origin not in CORS_ORIGINS:
        raise HTTPException(status_code=403, detail="Origin not allowed")


@app.get("/")
async def root():
    if LOCAL_XIAOXUN:
        page = Path(os.environ["MERCY_XIAOXUN_DATA"]) / "site/index.html"
        if page.is_file():
            return FileResponse(page)
    return {"status": "ok", "message": "Mercy Protocol Backend Running"}


@app.get("/api/capabilities")
async def capabilities(thread_id: str = ""):
    if LOCAL_XIAOXUN:
        from core.xiaoxun_asr import configured
        from core.xiaoxun_step_audition import permit
        return {"step_audition": bool(permit(thread_id)), "max_tier": False, "image_input": False, "xiaoxun_local": True, "xiaoxun_asr": configured()}
    runtime = await load_snapshot()
    return current_config(runtime)["capabilities"]


def _require_local_voice(request: Request):
    if not LOCAL_XIAOXUN:
        raise HTTPException(404, "此实例未启用本机语音输入。")
    if not _config_client_is_local(request) or not _allowed_config_host(request.headers.get("host")):
        raise HTTPException(403, "只支持本机语音输入。")
    if request.headers.get("origin") not in {None, str(request.base_url).rstrip("/")}:
        raise HTTPException(403, "只接受本机同源录音。")



@app.post("/api/xiaoxun/voice-capture")
async def xiaoxun_capture(request: Request, thread_id: str, capture_id: str | None = None):
    _require_local_voice(request)
    if not thread_id or len(thread_id) > 128:
        raise HTTPException(422, "invalid_thread")
    cues = app.state.companion.voice_cues
    if capture_id is not None:
        cues.close(thread_id, capture_id)
        return {"closed": True}
    return {"capture_id": cues.open(thread_id)}


@app.post("/api/xiaoxun/transcribe")
async def xiaoxun_transcribe(request: Request, thread_id: str = "", capture_id: str | None = None):
    _require_local_voice(request)
    cues = app.state.companion.voice_cues
    if capture_id is not None and not cues.reserve_sample(thread_id, capture_id):
        raise HTTPException(409, "stale_voice_capture")
    from core.xiaoxun_asr import MAX_BYTES, configured, transcribe_local
    if not configured():
        raise HTTPException(503, "此实例未配置离线中文识别。")
    audio = bytearray()
    async for chunk in request.stream():
        if len(audio) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "语音超过 2 MiB。")
        audio.extend(chunk)
    worker = asyncio.create_task(transcribe_local(bytes(audio), request.headers.get("content-type", "")))
    disconnected = asyncio.create_task(request.receive())
    try:
        done, _ = await asyncio.wait((worker, disconnected), return_when=asyncio.FIRST_COMPLETED)
        if worker not in done:
            raise HTTPException(499, "客户端已取消转写。")
        text = worker.result()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (TimeoutError, RuntimeError) as exc:
        raise HTTPException(503, str(exc)) from exc
    finally:
        for task in (worker, disconnected):
            task.cancel()
        await asyncio.gather(worker, disconnected, return_exceptions=True)
    if capture_id is not None:
        return {"text": text, "held": cues.accept(thread_id, capture_id, text)}
    return {"text": text}


@app.get("/api/stats")
async def stats_endpoint():
    return usage_stats.snapshot()


@app.get("/api/config")
async def config_endpoint(request: Request):
    runtime = await load_snapshot()
    config = config_service.config_view(
        runtime, editable=_config_client_is_local(request)
    )
    config.pop("capabilities")
    return config


@app.post("/api/config/models")
async def config_models_endpoint(request: Request):
    payload = await _require_local_config_request(request, ModelsRequest)
    return await config_service.discover_models(payload)


@app.post("/api/config/key")
async def config_key_endpoint(request: Request):
    payload = await _require_local_config_request(request, KeyRequest)
    return await config_service.save_key(payload)


@app.post("/api/config/profiles")
async def config_profiles_endpoint(request: Request):
    payload = await _require_local_config_request(request, ProfilesRequest)
    return await config_service.save_profile_configuration(
        payload, editable=_config_client_is_local(request)
    )


@app.post("/api/config/active")
async def config_active_endpoint(request: Request):
    payload = await _require_local_config_request(request, ActiveRequest)
    return await config_service.switch_active_profile(
        payload, editable=_config_client_is_local(request)
    )


# ─── SSE Log Stream ──────────────────────────────────────────────────
@app.get("/api/logs")
async def logs_sse(request: Request):
    """
    Server-Sent Events endpoint that streams real-time backend log events
    to the frontend sidebar. Each event is a JSON-serialised log_bus payload.
    """
    queue = log_bus.subscribe()
    log_bus.emit("flow", "FLOW", "SSE client connected — log stream open")

    async def event_stream():
        try:
            yield ": connected\n\n"
            # Wait for events (no polling); send a heartbeat every 15 s to keep the connection alive
            while not await request.is_disconnected():
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=15)
                    yield f"data: {msg}\n\n"
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
        finally:
            log_bus.unsubscribe(queue)
            log_bus.emit("flow", "FLOW", "SSE client disconnected")

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)

# Explicit pilot commands reuse chat transport; ordinary chat never auto-starts tasks.
def _task_service() -> task_pilot.TaskPilot:
    if not (LOCAL_XIAOXUN or task_pilot.enabled()):
        raise HTTPException(status_code=404, detail="task_pilot_disabled")
    if task_pilot_service is None:
        raise HTTPException(status_code=503, detail="task_pilot_not_started")
    return task_pilot_service


@app.exception_handler(task_pilot.PilotError)
async def _task_error(_request: Request, error: task_pilot.PilotError):
    return JSONResponse(status_code=error.status, content={"detail": error.code})


@app.get("/api/tasks/{task_id}")
async def task_status(task_id: str, thread_id: str):
    return _task_service().ledger.present(thread_id, task_id)


@app.get("/api/tasks/{task_id}/history")
async def task_history(task_id: str, thread_id: str):
    if not LOCAL_XIAOXUN:
        raise HTTPException(404)
    return _task_service().ledger.history(thread_id, task_id)


@app.get("/api/tasks/{task_id}/focus")
async def task_focus(task_id: str, thread_id: str):
    if not LOCAL_XIAOXUN:
        raise HTTPException(404)
    return {"binding": app.state.companion.current_focus(thread_id, task_id)}


@app.get("/api/tasks/{task_id}/events")
async def task_events(task_id: str, thread_id: str, after: int = 0):
    # Audit only: stale observations are labeled and never fed to speech/history.
    return {"events": _task_service().ledger.events(thread_id, task_id, max(0, after), public=True)}


class DeliveryReceipt(BaseModel):
    thread_id: str = Field(max_length=200)
    turn_id: str = Field(max_length=100)
    output_id: str = Field(max_length=100)
    task_id: str = Field(max_length=100)
    result_hash: str = Field(max_length=64)
    revision: int = Field(ge=1, strict=True)
    control_version: int = Field(ge=1, strict=True)
    run_epoch: int = Field(ge=1, strict=True)
    receipt_key: str = Field(max_length=100)
    stage: Literal["displayed", "audio_progress", "audio_ended"]
    sentence_id: str | None = Field(default=None, max_length=100)
    audio_sha256: str | None = Field(default=None, max_length=64)
    position_ms: int | None = Field(default=None, gt=0, strict=True)


@app.post("/api/xiaoxun/delivery", status_code=204)
async def acknowledge_delivery(receipt: DeliveryReceipt, request: Request):
    if not LOCAL_XIAOXUN:
        raise HTTPException(404)
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "same_origin_required")
    companion = app.state.companion
    superseded = companion.turns.get(receipt.thread_id) != receipt.turn_id
    if superseded and receipt.stage != "displayed":
        raise HTTPException(409, "superseded_turn")
    companion.tasks.ledger.acknowledge_output(receipt.model_dump(), superseded=superseded)
    return Response(status_code=204)


class RecoveryRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=100)
    command_id: str = Field(min_length=1, max_length=100)


@app.post("/api/xiaoxun/recover-delivery")
async def recover_delivery(body: RecoveryRequest, request: Request):
    if not LOCAL_XIAOXUN:
        raise HTTPException(404)
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "same_origin_required")
    result = await app.state.companion.recover_delivery(body.thread_id, body.command_id)
    if result is None:
        return Response(status_code=202, headers={"Cache-Control": "no-store"})
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


async def local_chat_stream(request):
    companion = app.state.companion
    async for frame in companion.stream(request):
        payload = json.loads(frame.removeprefix("data: "))
        if payload["type"] == "chat.text" and "delivery" not in payload:
            history = payload.pop("_history_delivery", None)
            command = payload.pop("_command_delivery", None)
            ledger = companion.tasks.ledger
            delivery = ledger.issue_output(request.thread_id, payload["turn_id"], payload["text"],
                                           history_request=request.local_request_id if history else None,
                                           history_identity=history,
                                           command_id=request.local_request_id if command else None,
                                           command_identity=command)
            if delivery:
                payload["delivery"] = delivery
            elif history:
                # An explicit historical view can still be valid after the thread moved
                # to another task, but it must never bind to that task's delivery record.
                if not companion.result_current(request.thread_id, history, historical=True):
                    continue
            if command and not delivery and not companion.result_current(request.thread_id, command):
                continue
            if history or command or delivery:
                frame = "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
        yield frame


# ─── Chat (SSE, speech and report events) ────────────────────────────
@app.post("/api/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Streams spoken sentences, reports, status and tool events as Server-Sent Events.
    """
    if LOCAL_XIAOXUN:
        if request.persona_id != "xiaoxun" or request.mode != "chat":
            raise HTTPException(422, "this_instance_requires_xiaoxun_chat")
        if len(request.attachments) > 20 or request.image_base64 or request.task or (not request.message.strip() or len(request.message) > 8000):
            raise HTTPException(422, "local_chat_requires_text_and_registered_images")
        return StreamingResponse(local_chat_stream(request), media_type="text/event-stream", headers=SSE_HEADERS)
    if request.task is not None:
        service = _task_service()
        if request.attachments or request.image_base64 or request.interrupted or request.screen_state:
            raise HTTPException(status_code=422, detail="task_pilot_text_only")
        if not request.message.strip() or len(request.message) > 8000:
            raise HTTPException(status_code=422, detail="task_pilot_requires_bounded_source_text")
        receipt = await service.submit(request.thread_id, request.task, request.message)

        async def task_stream():
            # Control transport carries no result body, including status and command retries.
            # Result GET remains a versioned snapshot requiring a client consumption gate.
            current = service.ledger.present(request.thread_id, receipt["task_id"], include_result=False)
            event = {"type": "task.receipt", **receipt, "current": current}
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield 'data: {"type":"done","spoken_text":""}\n\n'

        return StreamingResponse(task_stream(), media_type="text/event-stream", headers=SSE_HEADERS)

    turn_options = {}
    if (
        request.persona_id is not None
        or request.voice_id is not None
        or request.mode is not None
    ):
        turn_options = {
            "turn_persona": resolve_turn_persona(request.persona_id, request.voice_id),
            "mode": request.mode,
        }
    if request.avatar_action_ids:
        turn_options["avatar_action_ids"] = tuple(request.avatar_action_ids)
    screen_state = {}
    if request.screen_state is not None:
        screen_state = request.screen_state.model_dump()
        await media_store.reconcile_stage(
            request.thread_id, screen_state.get("stage_media_ids", [])
        )
    await _register_message_links(request.thread_id, request.message)

    async def event_stream():
        scope = (model_budget.RequestCharges(request.thread_id, request.local_request_id)
                 if request.local_request_id else None)
        token = model_budget.sdk_scope.set(scope)
        try:
            async for event in process_query(
                request.message,
                request.thread_id,
                request.image_base64,
                screen_state,
                request.interrupted.model_dump() if request.interrupted else None,
                request.attachments,
                request.model_tier,
                **turn_options,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as error:
            classified = classify_provider_error(error)
            status = getattr(error, "status_code", None)
            if status is None:
                status = getattr(
                    getattr(error, "response", None), "status_code", None
                )
            if not isinstance(status, int):
                status = None
            log_bus.emit(
                "error",
                "ERROR",
                f"chat_endpoint exception: {type(error).__name__} "
                f"HTTP {status} category={classified.category}",
                {"exception_type": type(error)},
            )
            error_event = {
                "type": "error",
                "message": f"模型调用失败：{classified.message}",
            }
            if status == 503:
                error_event["reason"] = "service_overload"
            yield f"data: {json.dumps(error_event, ensure_ascii=False)}\n\n"
        finally:
            model_budget.sdk_scope.reset(token)

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers=SSE_HEADERS)


_MEDIA_LINK = re.compile(r"https?://[^\s<]+", re.IGNORECASE)
_LINK_MIMES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}


def _trim_link_url(url: str) -> str:
    pairs = {")": "(", "]": "[", ">": "<"}
    punctuation = ".,!?;:，。！？）】"
    while url:
        trailing = url[-1]
        if trailing in punctuation:
            url = url[:-1]
        elif trailing in pairs and url.count(trailing) > url.count(pairs[trailing]):
            url = url[:-1]
        elif trailing in {"'", '"'} and url.count(trailing) % 2:
            url = url[:-1]
        else:
            break
    return url


async def _register_message_links(thread_id: str, message: str) -> None:
    for match in _MEDIA_LINK.finditer(message):
        url = _trim_link_url(match.group(0))
        try:
            parsed = urlsplit(url)
            extension = Path(parsed.path).suffix.lower()
            mime = _LINK_MIMES.get(extension)
            if parsed.scheme.lower() not in {"http", "https"} or not mime:
                continue
        except ValueError:
            continue
        await media_store.register_media(
            thread_id,
            "video" if mime.startswith("video/") else "image",
            "link",
            mime,
            Path(parsed.path).name or url,
            url=url,
        )


@app.post("/api/upload")
async def upload_media(
    request: Request, thread_id: str = Form(...), file: UploadFile = File(...)
):
    _require_allowed_origin(request)
    try:
        if LOCAL_XIAOXUN:
            detected = media_store.sniff_media(await file.read(144))
            if not detected or detected[0] != "image":
                raise media_store.UnsupportedUpload("本次截图定位只支持图片。")
            await file.seek(0)
        record = await media_store.register_upload(thread_id, file)
    except media_store.UnsupportedUpload as error:
        raise HTTPException(status_code=415, detail=str(error)) from error
    except media_store.UploadTooLarge as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    finally:
        await file.close()
    return {
        "media_id": record["media_id"],
        "kind": record["kind"],
        "mime": record["mime"],
    }


def _cache_limit_bytes() -> int:
    try:
        megabytes = max(0, int(os.environ.get("MEDIA_CACHE_MAX_MB", "500")))
    except ValueError:
        megabytes = 500
    return megabytes * 1024 * 1024


def _media_file_response(
    path: Path,
    mime: str,
    *,
    filename: str | None = None,
    disposition: Literal["inline", "attachment"] = "inline",
) -> FileResponse:
    return FileResponse(
        path,
        media_type=mime,
        headers={"X-Content-Type-Options": "nosniff"},
        filename=filename,
        content_disposition_type=disposition,
    )


@app.get("/api/media/{media_id}")
async def get_media(media_id: str, request: Request):
    thread = request.query_params.get("thread_id", "") if LOCAL_XIAOXUN else None
    record = await media_store.get_media(media_id, thread_id=thread)
    if record is None or (LOCAL_XIAOXUN and (record["origin"] != "upload" or record["kind"] != "image")):
        raise HTTPException(status_code=404, detail="Media not found")
    await media_store.update_last_used(media_id)

    if record["origin"] == "upload":
        path = Path(record["path"] or "").resolve()
        if path.parent != media_store.media_directory().resolve() or not path.is_file():
            raise HTTPException(status_code=404, detail="Uploaded media not found")
        if record["kind"] == "document":
            return _media_file_response(
                path,
                "application/pdf",
                filename=record["caption"],
                disposition="attachment",
            )
        return _media_file_response(path, record["mime"])

    if not record["url"]:
        raise HTTPException(status_code=404, detail="Remote media URL not found")
    if record["kind"] == "image":
        try:
            record = await media_store.cache_remote_image(
                media_id, safe_media_fetcher, _cache_limit_bytes()
            )
        except DownloadTooLarge as error:
            raise HTTPException(status_code=413, detail=str(error)) from error
        except SafeFetchError as error:
            raise HTTPException(
                status_code=502, detail="Unable to fetch remote media"
            ) from error
        except ValueError as error:
            raise HTTPException(status_code=502, detail=str(error)) from error
        path = Path(record["path"] or "")
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Cached media not found")
        return _media_file_response(path, record["mime"])

    try:
        upstream = await safe_media_fetcher.open_stream(
            record["url"], request.headers.get("range"), media_store.VIDEO_LIMIT
        )
    except SafeFetchError as error:
        raise HTTPException(
            status_code=502, detail="Unable to fetch remote media"
        ) from error
    status_code = upstream.response.status_code
    mime = upstream.response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if status_code not in {200, 206, 416} or mime not in {"video/mp4", "video/webm"}:
        await upstream.aclose()
        raise HTTPException(status_code=502, detail="Remote media response is invalid")
    if mime != record["mime"]:
        await media_store.update_media_mime(media_id, mime)
    headers = {"X-Content-Type-Options": "nosniff"}
    for name in ("content-range", "content-length"):
        if name in upstream.response.headers:
            headers[name] = upstream.response.headers[name]
    headers["Accept-Ranges"] = upstream.response.headers.get("accept-ranges", "bytes")

    async def stream_body():
        try:
            async for chunk in upstream.aiter_bytes():
                yield chunk
        finally:
            await upstream.aclose()

    return StreamingResponse(
        stream_body(),
        status_code=status_code,
        media_type=mime,
        headers=headers,
    )


class SpeechRequest(BaseModel):
    text: str
    voice_id: str | None = None


@app.post("/api/speech")
async def speech_endpoint(req: SpeechRequest):
    """Synthesize speech and return base64 audio plus a timed viseme track for avatar lip-sync."""
    text = to_speakable(req.text)
    if not text:
        raise HTTPException(status_code=400, detail="Speech text is empty after cleaning")
    if req.voice_id is None:
        return await synthesize(text)
    return await synthesize(text, voice=resolve_voice(req.voice_id))


def bind_current_audio(companion, sentence_id, spoken, audio):
    owner = companion.audio[sentence_id]
    if owner[4] and sentence_id == owner[1] + ":answer":
        raw = base64.b64decode(audio["audio"])
        with wave.open(io.BytesIO(raw), "rb") as wav:
            duration_ms = round(1000 * wav.getnframes() / wav.getframerate())
        delivery = companion.tasks.ledger.bind_audio(owner[0], owner[1], sentence_id, spoken,
                                                     hashlib.sha256(raw).hexdigest(), duration_ms)
        if delivery:
            audio = {**audio, "delivery":delivery}
    return audio


class AuditionStreamResponse(Response):
    """Drive synthesis from the HTTP response, so backpressure and disconnect reach its one socket."""

    media_type = "application/x-ndjson"

    def __init__(self, render, *, tail_ready=False):
        super().__init__(headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        del self.headers["content-length"]
        self.render = render
        self.tail_ready = tail_ready

    async def __call__(self, scope, receive, send):
        from core.xiaoxun_step_audition import AuditionUnconfirmed, AuditionUnavailable

        started = False

        async def frame(message, more):
            nonlocal started
            if not started:
                await send({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
                started = True
            data = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
            await send({"type": "http.response.body", "body": data, "more_body": more})

        async def ongoing(message):
            try:
                await frame(message, True)
            except OSError as exc:
                raise asyncio.CancelledError from exc

        async def push(block):
            await ongoing({"type": "pcm", "audio": base64.b64encode(block).decode("ascii")})

        async def tail(byte_count):
            await ongoing({"type": "tail_ready", "pcm_bytes": byte_count})

        async def run():
            try:
                result = await self.render(push, tail) if self.tail_ready else await self.render(push)
            except AuditionUnavailable as exc:
                if started and isinstance(exc, AuditionUnconfirmed):
                    await frame({"type": "unconfirmed", "pcm_bytes": exc.pcm_bytes}, False)
                elif started:
                    await frame({"type": "error", "detail": str(exc)}, False)
                else:
                    await JSONResponse({"detail": str(exc)}, status_code=exc.status)(scope, receive, send)
            else:
                if started:
                    delivery = {"delivery": result["delivery"]} if "delivery" in result else {}
                    await frame({"type": "done", **delivery}, False)
                else:
                    # A legacy cached WAV may have a different sample rate or channel count.
                    await JSONResponse(result)(scope, receive, send)

        async with anyio.create_task_group() as group:
            async def watch_disconnect():
                while (await receive())["type"] != "http.disconnect":
                    pass
                group.cancel_scope.cancel()

            group.start_soon(watch_disconnect)
            try:
                await run()
            finally:
                group.cancel_scope.cancel()


@app.api_route("/api/xiaoxun/audition/{sentence_id}", methods=["POST", "HEAD"])
async def audition_endpoint(sentence_id: str, thread_id: str, request: Request):
    if not LOCAL_XIAOXUN:
        raise HTTPException(404, "此实例未启用试听。")
    if (not _config_client_is_local(request) or not _allowed_config_host(request.headers.get("host"))
            or request.headers.get("origin") not in ({None, str(request.base_url).rstrip("/")} if request.method == "HEAD" else {str(request.base_url).rstrip("/")})
            or request.headers.get("x-mercy-audition") != "current-sentence"):
        raise HTTPException(403, "请在本机页面点击试听。")
    from core.xiaoxun_step_audition import Audition, AuditionUnavailable, permit
    companion = app.state.companion
    entry = speech_queue.get_sentence_entry(sentence_id)
    if not entry:
        raise HTTPException(409, "这句话已经过期。")

    def current():
        owner = companion.audio.get(sentence_id)
        return bool(owner and owner[0] == thread_id and companion.audio_current(sentence_id))

    if request.method == "HEAD":
        if not permit(thread_id) or not current():
            raise HTTPException(409, "这句话已经过期。")
        return Response(status_code=204, headers={"Cache-Control":"no-store"})
    long_form = len(entry.text) > 120 or len(entry.text.encode()) > 360
    if long_form and request.headers.get("x-mercy-long-audition") != "current-portion":
        raise HTTPException(403, "请在当前页面同意朗读这部分长文。")
    if not hasattr(app.state, "step_audition"):
        app.state.step_audition = Audition()
    if any(value.strip().lower() == "application/x-ndjson"
                         for value in request.headers.get("accept", "").split(",")):
        async def stream(on_pcm, on_tail_ready=None):
            audio = await app.state.step_audition.render(thread_id, sentence_id, entry.text, current,
                                                         on_pcm=on_pcm, on_tail_ready=on_tail_ready)
            if not current():
                raise AuditionUnavailable(409, "这句话已经过期。")
            return bind_current_audio(companion, sentence_id, entry.text, audio)

        return AuditionStreamResponse(stream, tail_ready=request.headers.get("x-mercy-tail-ready") == "1")

    try:
        audio = await app.state.step_audition.render(thread_id, sentence_id, entry.text, current, request.is_disconnected)
        if not current():
            raise HTTPException(409, "这句话已经过期。")
        return bind_current_audio(companion, sentence_id, entry.text, audio)
    except AuditionUnavailable as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@app.head("/api/speech/{sentence_id}")
async def speech_start_permission(sentence_id: str, thread_id: str):
    if not LOCAL_XIAOXUN:
        raise HTTPException(404)
    companion = app.state.companion
    owner = companion.audio.get(sentence_id)
    if not owner or owner[0] != thread_id or not companion.audio_current(sentence_id):
        raise HTTPException(409, "superseded_speech")
    key = companion.tasks.ledger.playback_key(thread_id, owner[1])
    return Response(status_code=204, headers={"X-Mercy-Playback-Key":key} if key else {})


@app.get("/api/speech/{sentence_id}")
async def sentence_speech_endpoint(sentence_id: str):
    """Synthesize a sentence previously emitted by the chat stream."""
    sentence = speech_queue.get_sentence_entry(sentence_id)
    if sentence is None:
        raise HTTPException(status_code=404, detail="Speech sentence not found")
    if LOCAL_XIAOXUN:
        from core.xiaoxun_voice import synthesize_local
        if not app.state.companion.audio_current(sentence_id):
            raise HTTPException(409, "superseded_speech")
        try:
            audio = await synthesize_local(sentence.text)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(503, str(exc)) from exc
        if not app.state.companion.audio_current(sentence_id):
            raise HTTPException(409, "superseded_speech")
        companion = app.state.companion
        return bind_current_audio(companion, sentence_id, sentence.text, audio)
    if sentence.persona is None:
        return await synthesize(sentence.text)
    return await synthesize(sentence.text, voice=sentence.persona.voice)


@app.get("/api/session/{thread_id}")
async def session_endpoint(thread_id: str):
    """Return saved reports and recent spoken conversation for a thread."""
    stage = await media_store.get_stage(thread_id)
    reports = await session_store.list_reports(thread_id)
    utterances = await session_store.recent_utterances(thread_id)
    if LOCAL_XIAOXUN:
        hidden = app.state.companion.hidden_replies(thread_id, utterances)
        recovered, stale = app.state.companion.tasks.ledger.recovered_session_turns(thread_id)
        hidden |= stale
        utterances = [u for u in utterances if u["role"] != "assistant" or u["turn_id"] not in hidden]
        if recovered:
            positions = {u["turn_id"]: i for i, u in enumerate(utterances)
                         if u["role"] == "user" and u["turn_id"] in recovered}
            utterances = [u for _, u in sorted(enumerate(utterances), key=lambda item: (
                positions.get(item[1]["turn_id"], item[0]), item[0]))]
    return {
        "reports": reports,
        "utterances": utterances,
        "stage": (
            {
                "caption": stage["caption"],
                "focus": stage["focus"],
                "items": stage["items"],
            }
            if stage
            else None
        ),
    }


@app.delete("/api/session/{thread_id}/stage", status_code=204)
async def delete_session_stage(thread_id: str, request: Request):
    _require_allowed_origin(request)
    await media_store.clear_stage(thread_id)
    return Response(status_code=204)


if __name__ == "__main__":
    import uvicorn
    # This repository's developer launcher opts into local debug traces; Uvicorn imports default to normal.
    os.environ.setdefault("MERCY_LOG_MODE", "debug")
    uvicorn.run(
        "main:app",
        host=os.environ.get("BACKEND_HOST", "127.0.0.1"),
        port=8000,
        reload=True,
        log_level=max(logging.INFO, runtime_logs.minimum_level()),
        access_log=False,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
    )
