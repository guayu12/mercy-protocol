"""Private, bounded local runtime logs. The browser log bus has a separate audience."""
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import islice
import json
import logging
import math
import os
from pathlib import Path
import re
import stat
import sys
import threading
import time

MAX_TOTAL_BYTES = 32 * 1024 * 1024
MAX_FILE_BYTES = 1024 * 1024
MAX_EVENT_BYTES = 128 * 1024
SWEEP_SECONDS = 60
RETENTION_SECONDS = 7 * 24 * 3600
LEVELS = {"debug": logging.DEBUG, "normal": logging.INFO, "release": logging.WARNING}
BUCKET = re.compile(r"mercy-runtime-(\d{8}T\d{2})-(\d{6})\.jsonl\Z")
LEGACY = "legacy-0055-console.log"
META = frozenset("turn_id attempt_key provider model route event_type status_code accepted slot request_id "
                 "error_type input_chars output_chars source_turn_id history_count duration_ms mode source "
                 "status success count elapsed_ms latency_ms input_tokens output_tokens cached_tokens total_tokens "
                 "thought_tokens video_seconds start_page end_page module function lineno exception_type stack".split())
SYMBOL = re.compile(r"[a-zA-Z0-9_.:-]{1,128}\Z")
SENSITIVE_KEY = re.compile(r"authorization|api.?key|password|secret|cookie|access.?token|refresh.?token|credential|headers|private.?key|attachment|image_url|file_data|input_audio|base64", re.I)
SENSITIVE_TEXT = re.compile(
    r"\bbearer\s+\S+|\bsk-[A-Za-z0-9_-]{8,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:api[_ -]?key|passw(?:or)?d|secret|access[_ -]?token|refresh[_ -]?token|authorization|cookie)"
    r"""["']?\s*[:=]\s*["']?\S|\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\."""
    r"|[?&](?:amp;)?(?:x-amz-(?:signature|credential|security-token)|x-goog-(?:signature|credential)"
    r"|sig(?:nature)?|token|access_token|refresh_token|api_?key|code)=[^\s&#]+"
    r"|https?://[^/\s:@]+:[^/\s@]+@|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", re.I)
_active = None
_last_error = float("-inf")


def _configured_level():
    return LEVELS.get(os.environ.get("MERCY_LOG_MODE", "normal").strip().lower(), logging.INFO)


def minimum_level():
    return _active.level if _active else _configured_level()


def debug_enabled():
    return _active is not None and _active.available and _active.level == logging.DEBUG


def _warn():
    global _last_error
    now = time.monotonic()
    if now - _last_error >= 60:
        _last_error = now
        try:
            print("mercy.runtime_log_unavailable", file=sys.stderr)
        except (ValueError, OSError):
            pass


def _safe(value, omissions, depth=0):
    if depth > 12:
        omissions.add("depth")
        return "[omitted]"
    if isinstance(value, str):
        if SENSITIVE_TEXT.search(value):
            omissions.add("redacted")
            return "[redacted]"
        if len(value) > 48_000:
            omissions.add("text_length")
        return value[:48_000]
    if isinstance(value, dict):
        if len(value) > 128:
            omissions.add("item_count")
        result = {}
        for key, child in islice(value.items(), 128):
            if isinstance(key, str) and SYMBOL.fullmatch(key) and not SENSITIVE_KEY.search(key):
                result[key] = _safe(child, omissions, depth + 1)
            else:
                omissions.add("redacted")
        return result
    if isinstance(value, (list, tuple)):
        if len(value) > 128:
            omissions.add("item_count")
        return [_safe(v, omissions, depth + 1) for v in value[:128]]
    if value is None or isinstance(value, (bool, int)) or isinstance(value, float) and math.isfinite(value):
        return value
    omissions.add("unsupported_type")
    return "[omitted]"


def _metadata(fields):
    result = {}
    for key, value in fields.items():
        if key not in META:
            continue
        if key == "stack" and isinstance(value, list):
            result[key] = [_metadata({k: row[k] for k in ("module", "function", "lineno") if k in row})
                           for row in value[-3:] if isinstance(row, dict)]
        elif type(value) in (bool, int) or value is None or type(value) is float and math.isfinite(value):
            result[key] = value
        elif isinstance(value, str) and SYMBOL.fullmatch(value) and not SENSITIVE_TEXT.search(value):
            result[key] = value
    return result


def _private(st):
    return os.name == "nt" or (st.st_uid == os.getuid() and not st.st_mode & 0o077)


def _regular(st):
    return stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and _private(st)


@contextmanager
def _file(path, flags):
    fd = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                 | getattr(os, "O_BINARY", 0), 0o600)
    try:
        if not _regular(os.fstat(fd)) or path.is_symlink():
            raise OSError("unsafe runtime log file")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _exclusive(directory):
    # One process-independent lock covers pruning, selecting a part and appending. No open log handles are rotated.
    with _file(directory / ".mercy-runtime.lock", os.O_CREAT | os.O_RDWR) as fd:
        if os.name == "nt":
            import msvcrt
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"0")
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield  # closing the descriptor releases the process lock


class _Sink:
    def __init__(self, directory, level):
        self.directory = directory
        self.level = level
        self.available = False

    def prepare(self):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        st = self.directory.lstat()
        if not stat.S_ISDIR(st.st_mode) or not _private(st):
            raise OSError("unsafe runtime log directory")
        self.maintain()
        self.available = True

    def maintain(self, record=None, now=None):
        now = time.time() if now is None else now
        incoming = len(record) if record is not None else 0
        if incoming > min(MAX_FILE_BYTES, MAX_TOTAL_BYTES):
            return
        # Refuse a replaced/symlinked directory rather than touching its target.
        st = self.directory.lstat()
        if not stat.S_ISDIR(st.st_mode) or not _private(st):
            raise OSError("unsafe runtime log directory")
        with _exclusive(self.directory):
            files = []
            for path in self.directory.iterdir():
                match = BUCKET.fullmatch(path.name)
                if not match and path.name != LEGACY:
                    continue
                info = path.lstat()
                if not _regular(info):
                    continue
                stamp = info.st_mtime
                if match:
                    try:
                        stamp = datetime.strptime(match[1], "%Y%m%dT%H").replace(tzinfo=timezone.utc).timestamp()
                    except ValueError:
                        continue
                if stamp <= now - RETENTION_SECONDS:
                    path.unlink()
                else:
                    files.append((stamp, path.name, info.st_size))
            files.sort()
            total = sum(size for _, _, size in files)
            while files and total + incoming > MAX_TOTAL_BYTES:
                _, name, size = files.pop(0)
                (self.directory / name).unlink()
                total -= size
            if record is None:
                return
            hour = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%dT%H")
            prefix = "mercy-runtime-" + hour + "-"
            current = [(name, size) for _, name, size in files if name.startswith(prefix)]
            name, size = current[-1] if current else (prefix + "000000.jsonl", 0)
            if size + incoming > MAX_FILE_BYTES:
                part = int(BUCKET.fullmatch(name)[2]) + 1
                if part > 999999:
                    raise OSError("runtime log parts exhausted")
                name = f"{prefix}{part:06d}.jsonl"
            with _file(self.directory / name, os.O_CREAT | os.O_WRONLY | os.O_APPEND) as fd:
                remaining = memoryview(record)
                while remaining:
                    n = os.write(fd, remaining)
                    if n <= 0:
                        raise OSError("short log write")
                    remaining = remaining[n:]


def event(level: int, name: str, **fields):
    sink = _active
    if (sink is None or level < sink.level or not isinstance(name, str)
            or not SYMBOL.fullmatch(name) or SENSITIVE_TEXT.search(name)):
        return
    try:
        now = time.time()
        meta = {"time": datetime.fromtimestamp(now, timezone.utc).isoformat(), "level": logging.getLevelName(level),
                "event": name}
        if level >= logging.INFO:
            console = {**meta, **_metadata(fields)} if name == "python.log" else meta
            print(json.dumps(console, separators=(",", ":")), file=sys.stderr)
        if not sink.available:
            return
        omissions = set()
        details = _safe(fields, omissions) if level == logging.DEBUG and sink.level == logging.DEBUG else _metadata(fields)
        item = {**meta, "fields": details}
        if omissions:
            item["detail_omitted"] = sorted(omissions)
        encode = lambda obj: (json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        record = encode(item)
        if len(record) > MAX_EVENT_BYTES:
            record = encode({**meta, "fields": _metadata(fields), "detail_omitted": "size"})
        sink.maintain(record, now)
    except (ValueError, OSError, RecursionError, OverflowError):
        _warn()


class _MetadataHandler(logging.Handler):
    def emit(self, record):
        # SDK text, traceback, interpolation args, URLs and request headers never enter our sink.
        fields = dict(source=record.name, module=record.module, function=record.funcName, lineno=record.lineno)
        if record.exc_info and record.exc_info[0] is not None:
            fields["exception_type"] = record.exc_info[0].__name__
            if record.levelno >= logging.ERROR:
                frames = []
                trace = record.exc_info[2]
                while trace is not None:
                    frame = trace.tb_frame
                    frames.append({"module": frame.f_globals.get("__name__"), "function": frame.f_code.co_name,
                                   "lineno": trace.tb_lineno})
                    trace = trace.tb_next
                fields["stack"] = frames[-3:]
        event(record.levelno, "python.log", **fields)


@contextmanager
def running(instance=None):
    global _active
    override = os.environ.get("MERCY_LOG_DIR")
    if instance is None and os.environ.get("MERCY_XIAOXUN_LOCAL") == "1":
        instance = os.environ.get("MERCY_XIAOXUN_DATA")
    base = Path(instance) if instance else Path(__file__).resolve().parents[1] / "data"
    sink = _Sink(Path(override) if override else base / "runtime-logs", _configured_level())
    try:
        sink.prepare()
    except (ValueError, OSError):
        _warn()
    saved, previous = [], _active
    _active = sink
    handler = _MetadataHandler()
    null_handler = logging.NullHandler()
    # Avoid escalating third-party verbosity. Only explicitly scoped application loggers inherit DEBUG.
    routes = {"": max(logging.WARNING, sink.level), "core": sink.level, "main": sink.level,
              "uvicorn": max(logging.INFO, sink.level), "uvicorn.error": max(logging.INFO, sink.level),
              "uvicorn.access": None, "uvicorn.asgi": None, "httpx": None, "httpcore": None, "openai": None}
    for name, threshold in routes.items():
        logger = logging.getLogger(name)
        saved.append((logger, logger.level, logger.handlers[:], logger.propagate, logger.disabled))
        logger.handlers = [null_handler if threshold is None else handler]
        logger.propagate = False
        logger.disabled = threshold is None
        logger.setLevel(threshold if threshold is not None else logging.CRITICAL + 1)
    stop = threading.Event()

    def clean():
        while not stop.wait(SWEEP_SECONDS):
            try:
                sink.maintain()
            except (ValueError, OSError):
                _warn()

    thread = threading.Thread(target=clean, name="mercy-runtime-log-cleanup", daemon=True) if sink.available else None
    if thread:
        thread.start()
    try:
        event(logging.INFO, "runtime.started")
        yield
    finally:
        event(logging.INFO, "runtime.stopped")
        stop.set()
        if thread:
            thread.join(timeout=2)
        _active = previous
        for logger, level, handlers, propagate, disabled in reversed(saved):
            logger.handlers = handlers
            logger.propagate = propagate
            logger.disabled = disabled
            logger.setLevel(level)
