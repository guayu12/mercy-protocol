"""User-requested previews of current assistant sentences on a dedicated local trial."""
import asyncio
from collections import OrderedDict
import base64
import hashlib
import io
import json
import os
import time
import wave
from pathlib import Path

import httpx
from dotenv import dotenv_values
from websockets.exceptions import WebSocketException

from core import xiaoxun_human_budget as human_budget
from core.xiaoxun_long_speech import NarrationError, SAMPLE_RATE, SLOT_BYTES, SLOT_CHARACTERS, fetch_narration

from core.xiaoxun_live_dialogue import _store

ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = "https://api.stepfun.com/v1/audio/speech"
VOICE = "tianrunnvsheng"
MODEL = "stepaudio-3-tts"


class AuditionUnavailable(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class AuditionUnconfirmed(AuditionUnavailable):
    """All declared sentence audio was delivered, but the supplier did not confirm the session."""

    def __init__(self, pcm_bytes):
        super().__init__(503, "各句音频已收到，阶跃尚未确认整次朗读完成。")
        self.pcm_bytes = pcm_bytes


def permit(thread):
    location = os.environ.get("MERCY_STEP_AUDITION_PERMIT")
    owner = os.environ.get("MERCY_STEP_AUDITION_THREAD") or os.environ.get("MERCY_DIALOGUE_TRIAL_THREAD")
    if not location or not owner or thread != owner or os.environ.get("MERCY_XIAOXUN_LOCAL") != "1":
        return None
    path = Path(location).resolve()
    try:
        data = json.loads(path.read_text())
        if (path.is_relative_to(ROOT) and path == (ROOT / data["original_permit"]).resolve()
                and data["audience"] in {"qa", "human"} and data["reserved_usd"] == "0.03"):
            return path, data
    except (OSError, ValueError, KeyError, TypeError):
        return None


def credential():
    from core.env import ENV_PATH
    values = dotenv_values(ENV_PATH, interpolate=False)
    for name in ("STEPFUN_API_KEY", "STEPFUN_API_KE"):
        value = os.environ.get(name) or values.get(name)
        if value and value.strip():
            return value.strip()
    return None


async def fetch_audio(key, text):
    body = {"model": MODEL, "voice": VOICE, "input": text, "response_format":"wav", "speed":1}
    audio = bytearray()
    async with asyncio.timeout(40), httpx.AsyncClient(timeout=httpx.Timeout(25, connect=5), trust_env=False, follow_redirects=False) as client:
        async with client.stream("POST", ENDPOINT, json=body, headers={"Authorization":"Bearer "+key}) as response:
            response.raise_for_status()
            async for block in response.aiter_bytes():
                if len(block) + len(audio) > 6_000_000:
                    raise ValueError("preview exceeds size limit")
                audio.extend(block)
    with wave.open(io.BytesIO(audio), "rb") as wav:
        frames, rate = wav.getnframes(), wav.getframerate()
        if not rate or not 0 < frames / rate <= 60:
            raise ValueError("invalid duration")
        if len(wav.readframes(frames)) != frames * wav.getsampwidth() * wav.getnchannels():
            raise ValueError("incomplete preview")
    return bytes(audio)


class Audition:
    def __init__(self):
        self.cache = OrderedDict()
        self.cache_characters = 0
        self.pending = set()

    async def render(self, thread, ident, text, current, disconnected=None, *, on_pcm=None, on_tail_ready=None):
        grant = permit(thread)
        if not grant:
            raise AuditionUnavailable(403, "此会话未启用阶跃试听。")
        if not current():
            raise AuditionUnavailable(409, "这句话已经过期。")
        use_websocket = on_pcm is not None or len(text) > 120 or len(text.encode()) > 360
        if not text.strip() or len(text) > SLOT_CHARACTERS or len(text.encode()) > SLOT_BYTES:
            raise AuditionUnavailable(422, "本节含多个部分，请从当前回复逐部分朗读。")
        path, _ = grant
        stamp = (path,thread,ident,text)
        if stamp in self.cache:
            self.cache.move_to_end(stamp)
            cached = self.cache[stamp]
            if on_pcm:
                with wave.open(io.BytesIO(base64.b64decode(cached["audio"])), "rb") as wav:
                    if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                        # Preserve an older HTTP WAV's format and its already-spent grant.
                        # No PCM is emitted, so the HTTP response can carry the original WAV.
                        return cached
                    while block := wav.readframes(4096):
                        if not current():
                            raise AuditionUnavailable(409, "这句话已经过期。")
                        await on_pcm(block)
            return cached
        key = credential()
        if not key:
            raise AuditionUnavailable(503, "本机未配置阶跃凭据。")
        if stamp in self.pending:
            raise AuditionUnavailable(409, "这句话正在合成，请稍等。")
        micros = human_budget.stepfun_speech_cost_micros(text)
        source = {"reserved_micros":micros, "time_unix":time.time(),
                  "transport":"tts_ws" if use_websocket else "tts_http",
                  "sentence_sha256":hashlib.sha256(text.encode()).hexdigest(), "model":MODEL, "voice":VOICE}
        source["sentence_id_sha256"] = hashlib.sha256((thread + "\0" + ident).encode()).hexdigest()
        try:
            policy = human_budget.configured(ROOT)
            slot = human_budget.reserve_micros(policy, "stepfun", "speech:" + source["sentence_id_sha256"],
                                               micros)
        except human_budget.AlreadyReserved:
            raise AuditionUnavailable(409, "本句已有阶跃请求，未再次发送。可切换本地朗读。") from None
        except human_budget.BudgetExhausted as exc:
            raise AuditionUnavailable(409, str(exc) + "可切换本地朗读。") from None
        except human_budget.BudgetUnavailable as exc:
            raise AuditionUnavailable(503, str(exc)) from None
        receipt_dir = policy.parent / "stepfun"
        prefix = f"{slot}-daily"
        _store(receipt_dir / f"{prefix}-reserved.json", {**source, "slot": slot})
        started = time.monotonic()
        first_pcm_ms = None

        async def forward_pcm(block):
            nonlocal first_pcm_ms
            if first_pcm_ms is None:
                first_pcm_ms = round((time.monotonic() - started) * 1000)
            await on_pcm(block)

        self.pending.add(stamp)
        try:
            if use_websocket:
                options = {"on_pcm": forward_pcm} if on_pcm else {}
                if on_pcm and on_tail_ready:
                    options["on_tail_ready"] = on_tail_ready
                audio = await fetch_narration(key, text, VOICE, current, disconnected, **options)
            else:
                audio = await fetch_audio(key, text)
        except asyncio.CancelledError as exc:
            _store(receipt_dir/(prefix+"-error.json"), {"stage": "client_disconnected", **getattr(exc, "evidence", {}),
                   "elapsed_ms": round((time.monotonic()-started)*1000), "time_unix": time.time()})
            raise
        except (httpx.HTTPError, WebSocketException, ValueError, OSError, TimeoutError, EOFError, wave.Error) as exc:
            evidence = {}
            if isinstance(exc, NarrationError):
                phase = exc.stage
                evidence = exc.evidence
                reason = {"websocket_closed": "音频收全前阶跃连接已关闭",
                          "narration_idle_timeout": "阶跃朗读长时间没有音频或协议进展",
                          "websocket_open_timeout": "连接阶跃朗读服务超时",
                          "narration_timeout": "阶跃朗读超过等待时限",
                          "speech_superseded": "本次朗读已被新的操作替代"}.get(phase, "未收到完整有效的阶跃音频")
            elif isinstance(exc, httpx.ReadTimeout):
                phase, reason = "response_read_timeout", "等待阶跃返回音频超时"
            elif isinstance(exc, TimeoutError):
                phase, reason = "total_timeout", "阶跃合成超过总时限"
            elif isinstance(exc, httpx.TimeoutException):
                phase, reason = "transport_timeout", "连接阶跃或传输请求超时"
            elif isinstance(exc, httpx.HTTPError):
                phase, reason = "provider_http", "阶跃请求失败"
            else:
                phase, reason = "invalid_audio", "未收到完整有效的阶跃音频"
            unconfirmed = (on_pcm is not None and evidence.get("closed_text_complete")
                           and phase in {"missing_terminal", "websocket_closed", "transport_disconnected",
                                         "narration_idle_timeout", "narration_timeout"} and current())
            _store(receipt_dir/(prefix+"-error.json"), {"error_type":type(exc).__name__, "stage":phase,
                   "outcome": "unconfirmed" if unconfirmed else "error",
                   "elapsed_ms":round((time.monotonic()-started)*1000), "time_unix":time.time(), **evidence})
            if unconfirmed:
                raise AuditionUnconfirmed(evidence["pcm_bytes"]) from None
            raise AuditionUnavailable(503, reason + "。本次费用预留已保留，可改用本地朗读。") from None
        finally:
            self.pending.discard(stamp)
        accepted = current()
        _store(receipt_dir/(prefix+"-result.json"), {"slot":slot, "bytes":len(audio),
               "wav_sha256":hashlib.sha256(audio).hexdigest(), "current_after_response":accepted,
               "backend_first_pcm_ms":first_pcm_ms, "elapsed_ms":round((time.monotonic()-started)*1000),
               "time_unix":time.time()})
        if not accepted:
            raise AuditionUnavailable(409, "回复已经切换，本段试听已丢弃。")
        payload = {"audio":base64.b64encode(audio).decode("ascii"), "mime":"audio/wav", "visemes":[]}
        self.cache[stamp] = payload
        self.cache_characters += len(payload["audio"])
        while self.cache_characters > 32 * 1024 * 1024 and len(self.cache) > 1:
            _, expired = self.cache.popitem(last=False)
            self.cache_characters -= len(expired["audio"])
        return payload
