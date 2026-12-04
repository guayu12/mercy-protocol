"""
log_bus.py — Global real-time log broadcaster for the Mercy AI backend.
Captures structured events (LLM calls, tool use, flow steps) and
broadcasts them to all connected SSE clients.
"""
import asyncio
import json
import logging
import re
import time
from typing import List, Tuple

from core import runtime_logs

# The existing "level" labels are also used to style the App's sidebar.
_SEVERITY = {"tool": logging.DEBUG, "flow": logging.DEBUG, "llm": logging.INFO,
             "config": logging.INFO, "info": logging.INFO, "warn": logging.WARNING,
             "warning": logging.WARNING, "error": logging.ERROR}
_METRICS = {"latency_ms", "input_tokens", "output_tokens", "thought_tokens", "total_tokens",
            "video_seconds", "start_page", "end_page"}

_CATEGORIES = {"CONFIG": "运行配置", "ERROR": "请求处理", "EXPERT": "专家模型", "FLOW": "对话流程",
               "LLM": "对话模型", "MEDIA": "媒体处理", "MEMORY": "记忆服务", "RETRY": "依赖重试",
               "TOOL": "工具调用", "APP": "应用"}
_MODEL_LABEL = re.compile(r"(?:gpt-|gemini-|deepseek-|qwen|omlx|claude-)[a-zA-Z0-9._-]{1,80}", re.I)

# ── Global subscriber list: (queue, owning event loop) ──────────────
_subscribers: List[Tuple[asyncio.Queue, asyncio.AbstractEventLoop]] = []

def subscribe() -> asyncio.Queue:
    """Create a new subscriber queue and register it. Must be called from the event loop."""
    q: asyncio.Queue = asyncio.Queue(maxsize=200)
    _subscribers.append((q, asyncio.get_running_loop()))
    return q

def unsubscribe(q: asyncio.Queue):
    """Remove a subscriber when client disconnects."""
    for entry in list(_subscribers):
        if entry[0] is q:
            _subscribers.remove(entry)

def _put(q: asyncio.Queue, serialized: str):
    try:
        q.put_nowait(serialized)
    except asyncio.QueueFull:
        pass  # client too slow — drop message

def emit(level: str, category: str, message: str, data: dict = None):
    """
    Emit a structured log event to all SSE subscribers.
    Safe to call from synchronous code and from worker threads
    (e.g. sync tools that LangGraph runs in an executor).
    
    Parameters
    ----------
    level    : "info" | "warn" | "tool" | "llm" | "flow" | "error"
    category : Short label, e.g. "LLM", "TOOL", "FLOW"
    message  : Human-readable log line
    data     : Optional dict of extra structured fields
    """
    severity = _SEVERITY[level]
    if severity < runtime_logs.minimum_level():
        return
    # Legacy tool/flow messages can contain copied user text, filenames and tool arguments.
    # Only numeric metrics go to the managed file; full chat diagnostics have a private sink.
    category = category if category in _CATEGORIES else "APP"
    fields = data or {}
    public = {k: v for k, v in fields.items()
              if k in _METRICS and (type(v) in (int, float) or v == "?")}
    if level == "llm":
        if fields.get("role") in ("video", "document", "vision", "research", "conversation", "report"):
            public["role"] = fields["role"]
        model = fields.get("model")
        if isinstance(model, str) and _MODEL_LABEL.fullmatch(model) and not runtime_logs.SENSITIVE_TEXT.search(model):
            public["model"] = model
    error_type = fields.get("exception_type")
    if isinstance(error_type, type) and issubclass(error_type, Exception):
        public["error_type"] = error_type.__name__
    runtime_logs.event(severity, "agent." + category.lower(), **public)
    if severity == logging.DEBUG:
        return
    # Never forward a free-form diagnostic or arbitrary provider/tool fields to all subscribers.
    summary = _CATEGORIES[category] + " · " + logging.getLevelName(severity)
    metrics = " ".join(f"{key}={value}" for key, value in public.items())
    payload = {
        "ts": round(time.time() * 1000),
        "level": level,
        "category": category,
        "message": f"{summary} {metrics}".rstrip(),
        "data": public,
    }
    serialized = json.dumps(payload, ensure_ascii=False)
    try:
        current_loop = asyncio.get_running_loop()
    except RuntimeError:
        current_loop = None
    # Put into every subscriber queue (non-blocking; drop if full)
    for q, loop in list(_subscribers):
        if loop is current_loop:
            _put(q, serialized)
        elif not loop.is_closed():
            loop.call_soon_threadsafe(_put, q, serialized)
