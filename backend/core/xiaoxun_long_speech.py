"""Bounded narration of one authorized portion over one StepFun TTS connection."""
import asyncio
import base64
import binascii
import io
import json
import re
import time
import wave

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, WebSocketException

# At CNY 95 per million weighted characters, 1,800 units cost at most CNY 0.171.
# UTF-8 length upper bounds StepFun's 3 units per Chinese character.
SLOT_BYTES = 1800
SLOT_CHARACTERS = 600
SAMPLE_RATE = 24000
MAX_PCM_BYTES = SAMPLE_RATE * 2 * 360
# The terminal event repeats all PCM as base64, plus a small JSON envelope.
MAX_MESSAGE_BYTES = 4 * ((MAX_PCM_BYTES + 2) // 3) + 64 * 1024
IDLE_SECONDS = 30
TOTAL_SECONDS = 100
STYLE = "清亮亲切的成年女声。依原文逐句朗读，逗号稍停，每个自然段结束留一口气，结尾自然收住。"
ENDPOINT = "wss://api.stepfun.com/v1/realtime/audio?model=stepaudio-3-tts"


# Error receipts only record known event names; arbitrary provider fields can include input text.
PROTOCOL_EVENTS = frozenset({
    "tts.connection.done", "tts.response.created", "tts.response.sentence.start",
    "tts.response.audio.delta", "tts.response.sentence.end", "tts.response.subtitle",
    "tts.response.audio.done", "tts.response.error", "error",
})


class SingleConnection(connect):
    def process_redirect(self, error):
        return error


def open_socket(key):
    # This endpoint can keep streaming audio without answering WebSocket pings.
    # The receiver enforces progress and total deadlines independently.
    return SingleConnection(ENDPOINT, additional_headers={"Authorization": "Bearer " + key},
                            proxy=None, open_timeout=7, close_timeout=1, ping_interval=20,
                            ping_timeout=None, max_size=MAX_MESSAGE_BYTES)


def portions(text, limit=SLOT_CHARACTERS, byte_limit=SLOT_BYTES):
    """Prefer paragraph and sentence boundaries and retain every original character."""
    parts = []
    while text:
        end = min(limit, len(text))
        while len(text[:end].encode()) > byte_limit:
            end -= 1
        if end < len(text):
            prefix = text[:end]
            for boundaries in (r"\n+", r"[。！？!?；;]+[”’」』]*", r"[，、,：:。.]\s*|\s+"):
                stops = list(re.finditer(boundaries, prefix))
                if stops and stops[-1].end() >= end // 2:
                    end = stops[-1].end()
                    break
        parts.append(text[:end])
        text = text[end:]
    return parts


class NarrationCancelled(asyncio.CancelledError):
    def __init__(self, evidence):
        super().__init__()
        self.evidence = evidence


class NarrationError(ValueError):
    """Only locally named protocol stages and counters may enter a human error receipt."""

    def __init__(self, stage, evidence):
        self.stage = stage
        self.evidence = evidence
        super().__init__(stage)


def _close_frame(frame):
    if frame is None:
        return None
    # A peer-supplied reason is arbitrary text. Record known protocol diagnostics only.
    reason = {"keepalive ping timeout": "keepalive_ping_timeout", "": "empty"}.get(frame.reason, "other")
    return {"code": int(frame.code), "reason": reason}


async def fetch_narration(key, text, voice, current, disconnected=None, *, on_pcm=None, on_tail_ready=None):
    """Consume sentence-mode PCM to a verified terminal WAV before binding a receipt."""
    pcm = bytearray()
    expected_text = "".join(text.split())
    text_position = 0
    active_text = active_request_id = session = None
    started_sentences = 0
    complete = created = submitted = False
    active = None
    closed_sentences = 0
    loop = asyncio.get_running_loop()
    idle = asyncio.timeout(IDLE_SECONDS)
    started = time.monotonic()
    milestones = {}
    last_event = "opening"
    last_event_ms = None

    def elapsed():
        return round((time.monotonic() - started) * 1000)

    def closed_text_complete():
        # Each available PCM delta was awaited before its end; a closed sentence has nonempty PCM.
        return (submitted and not complete and active is None and started_sentences > 0
                and started_sentences == closed_sentences and text_position == len(expected_text) and bool(pcm))

    def failure(stage, **fields):
        return NarrationError(stage, {
            "matched_text_chars": text_position, "expected_text_chars": len(expected_text),
            "closed_text_complete": closed_text_complete(), "active_sentence": active is not None,
            "sentences_started": started_sentences, "sentences_ended": closed_sentences,
            "pcm_bytes": len(pcm), "last_event": last_event, "last_event_ms": last_event_ms,
            "milestones_ms": dict(milestones), **fields,
        })

    try:
        async with asyncio.timeout(TOTAL_SECONDS), idle, open_socket(key) as ws:
            milestones["socket_open"] = elapsed()
            idle.reschedule(loop.time() + IDLE_SECONDS)
            async for raw in ws:
                event = json.loads(raw)
                if not isinstance(event, dict):
                    raise failure("invalid_event")
                kind = event.get("type")
                data = event.get("data") or {}
                if not isinstance(data, dict):
                    raise failure("invalid_event")
                last_event = kind if isinstance(kind, str) and kind in PROTOCOL_EVENTS else "other"
                last_event_ms = elapsed()
                if kind != "tts.response.audio.delta":
                    if not current():
                        raise failure("speech_superseded")
                    if disconnected and await disconnected():
                        raise failure("client_disconnected")
                if session is not None and data.get("session_id", session) != session:
                    raise failure("session_mismatch")
                if kind == "tts.connection.done" and not created:
                    session = data["session_id"]
                    await ws.send(json.dumps({"type": "tts.create", "data": {
                        "session_id": data["session_id"], "voice_id": voice, "response_format": "pcm",
                        "sample_rate": SAMPLE_RATE, "mode": "sentence", "instruction": STYLE, "timestamp": True}}))
                    created = True
                    idle.reschedule(loop.time() + IDLE_SECONDS)
                elif kind == "tts.response.created" and created and not submitted:
                    sid = data["session_id"]
                    for piece in portions(text, 140, 560):
                        await ws.send(json.dumps({"type": "tts.text.delta", "data": {"session_id": sid, "text": piece}}, ensure_ascii=False))
                    await ws.send(json.dumps({"type": "tts.text.done", "data": {"session_id": sid}}))
                    submitted = True
                    milestones["text_submitted"] = elapsed()
                    idle.reschedule(loop.time() + IDLE_SECONDS)
                elif kind == "tts.response.sentence.start":
                    if not submitted or active is not None or not isinstance(data.get("text"), str):
                        raise failure("invalid_sentence_start")
                    active_text = "".join(data["text"].split())
                    if not active_text or not expected_text.startswith(active_text, text_position):
                        raise failure("sentence_text_mismatch")
                    active_request_id = data.get("request_id")
                    text_position += len(active_text)
                    started_sentences += 1
                    active = len(pcm)
                elif kind == "tts.response.audio.delta":
                    block = base64.b64decode(data["audio"], validate=True)
                    if active is None or len(block) % 2 or len(pcm) + len(block) > MAX_PCM_BYTES:
                        raise failure("invalid_pcm_block")
                    if block:
                        if not pcm:
                            milestones["first_pcm"] = elapsed()
                        idle.reschedule(loop.time() + IDLE_SECONDS)
                    pcm.extend(block)
                    if block and on_pcm:
                        if not current():
                            raise failure("speech_superseded")
                        await on_pcm(block)
                elif kind == "tts.response.sentence.end":
                    if active is None or len(pcm) <= active:
                        raise failure("empty_or_unopened_sentence")
                    if ("text" in data and (not isinstance(data["text"], str) or "".join(data["text"].split()) != active_text)
                            or active_request_id and data.get("request_id", active_request_id) != active_request_id):
                        raise failure("sentence_end_mismatch")
                    active = None
                    closed_sentences += 1
                    if on_pcm and on_tail_ready and closed_text_complete():
                        if not current():
                            raise failure("speech_superseded")
                        await on_tail_ready(len(pcm))
                elif kind == "tts.response.audio.done":
                    # done can repeat the complete waveform. It is evidence, never another playable chunk.
                    if "audio" in data and base64.b64decode(data["audio"], validate=True) != pcm:
                        raise failure("terminal_audio_mismatch")
                    complete = True
                    break
                elif kind in ("error", "tts.response.error"):
                    raise failure("provider_rejected_narration")
    except asyncio.CancelledError as exc:
        raise NarrationCancelled(failure("client_disconnected").evidence) from exc
    except ConnectionClosed as exc:
        raise failure("websocket_closed", close_sent=_close_frame(exc.sent), close_received=_close_frame(exc.rcvd),
                      received_then_sent=exc.rcvd_then_sent) from exc
    except TimeoutError as exc:
        if idle.expired():
            raise failure("narration_idle_timeout") from exc
        if "socket_open" not in milestones:
            raise failure("websocket_open_timeout") from exc
        raise failure("narration_timeout") from exc
    except (EOFError, ConnectionError) as exc:
        raise failure("transport_disconnected", transport_type=type(exc).__name__) from exc
    except (WebSocketException, OSError) as exc:
        raise failure("websocket_transport", transport_type=type(exc).__name__) from exc
    except (KeyError, TypeError, json.JSONDecodeError, binascii.Error, UnicodeError) as exc:
        raise failure("invalid_event") from exc
    if not complete:
        raise failure("missing_terminal", close_code=getattr(ws, "close_code", None))
    if active is not None:
        raise failure("unclosed_sentence")
    if not pcm:
        raise failure("empty_audio")
    if text_position != len(expected_text):
        raise failure("sentence_text_mismatch")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return output.getvalue()
