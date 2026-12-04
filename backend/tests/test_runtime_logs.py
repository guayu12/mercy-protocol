import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from core import runtime_logs as logs


def records(directory):
    return [json.loads(line) for path in sorted(directory.glob("mercy-runtime-*.jsonl"))
            for line in path.read_text().splitlines()]


def owned(path, content="old"):
    path.write_text(content)
    path.chmod(0o600)
    return path


@pytest.mark.parametrize("mode,threshold", [
    ("debug", logging.DEBUG), ("normal", logging.INFO), ("release", logging.WARNING), ("typo", logging.INFO),
])
def test_mode_separates_private_and_console(tmp_path, monkeypatch, capsys, mode, threshold):
    directory = tmp_path / "owned"
    monkeypatch.setenv("MERCY_LOG_DIR", str(directory))
    monkeypatch.setenv("MERCY_LOG_MODE", mode)
    old = logging.getLogger("uvicorn.access").level
    with logs.running():
        assert logs.minimum_level() == threshold and logs.debug_enabled() == (mode == "debug")
        logs.event(logging.DEBUG, "dialogue.request", text="private sample", body={"password":"private-pass",
                   "turn":"authorization: Bearer injected-secret", "parts":["innocuous"]})
        logs.event(logging.INFO, "chat.metadata", text="private sample", input_tokens=18)
        logging.getLogger("uvicorn.access").error("GET /?thread=private-thread")
        logging.getLogger("openai").warning("private-sdk")
        try:
            raise RuntimeError("private-exception")
        except RuntimeError:
            logging.getLogger("core.example").exception("private-python")
    assert not logs.debug_enabled() and logging.getLogger("uvicorn.access").level == old
    rows = records(directory)
    all_data = json.dumps(rows)
    console = capsys.readouterr().err
    assert ("private sample" in all_data) == (mode == "debug")
    assert "private sample" not in console
    for bad in ("private-pass","injected-secret","private-thread","private-sdk","private-python","private-exception"):
        assert bad not in all_data + console
    assert any(r["event"] == "chat.metadata" and r["fields"] == {"input_tokens":18} for r in rows) == (mode != "release")
    err = next(r for r in rows if r["event"] == "python.log")
    assert err["fields"]["exception_type"] == "RuntimeError" and err["fields"]["stack"][-1]["lineno"] > 0
    assert err["fields"]["function"] == "test_mode_separates_private_and_console"
    if os.name != "nt":
        assert directory.stat().st_mode & 0o777 == 0o700
        assert all(p.stat().st_mode & 0o777 == 0o600 for p in directory.iterdir())


def test_truncation_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv("MERCY_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("MERCY_LOG_MODE", "debug")
    with logs.running():
        logs.event(logging.DEBUG, "trace", text="x"*48_001, items=list(range(129)))
        logs.event(logging.DEBUG, "big", first="x"*46000, second="x"*46000, third="x"*46000)
    assert next(r for r in records(tmp_path) if r["event"] == "trace")["detail_omitted"] == ["item_count", "text_length"]
    assert next(r for r in records(tmp_path) if r["event"] == "big")["detail_omitted"] == "size"


def test_expiry_idle_rotation_cap_and_unrelated_data(tmp_path, monkeypatch):
    monkeypatch.setenv("MERCY_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("MERCY_LOG_MODE", "normal")
    monkeypatch.setattr(logs, "SWEEP_SECONDS", .025)
    monkeypatch.setattr(logs, "MAX_TOTAL_BYTES", 780)
    monkeypatch.setattr(logs, "MAX_FILE_BYTES", 285)
    startup = owned(tmp_path / "mercy-runtime-20000101T00-000000.jsonl")
    foreign = owned(tmp_path / "personal.log")
    unrelated = tmp_path / "mercy-runtime-19990101T00-000000.jsonl"
    unrelated.symlink_to(foreign)
    legacy = owned(tmp_path / logs.LEGACY)
    os.utime(legacy,(0,0))
    with logs.running():
        assert not startup.exists() and not legacy.exists()
        idle = owned(tmp_path / "mercy-runtime-20010203T01-000000.jsonl")
        expire = time.monotonic() + 2
        while idle.exists() and time.monotonic() < expire:
            time.sleep(.025)
        assert not idle.exists()
        for i in range(50):
            logs.event(logging.INFO, "load", count=i)
        files = [p for p in tmp_path.glob("*.jsonl") if not p.is_symlink()]
        assert 1 < len(files) and max(p.stat().st_size for p in files) <= 285
        assert sum(p.stat().st_size for p in files) <= 780
        assert any('"count":49' in p.read_text() for p in files)
    assert unrelated.is_symlink() and foreign.read_text() == "old"


def test_processes_share_rotation_and_directory_lock(tmp_path):
    script = """
import logging
from core import runtime_logs as logs
logs.MAX_FILE_BYTES=1024
with logs.running():
    for i in range(35): logs.event(logging.WARNING, "concurrent", count=i)
"""
    env = {**os.environ, "MERCY_LOG_DIR":str(tmp_path),"MERCY_LOG_MODE":"release",
           "PYTHONPATH":str(Path(logs.__file__).resolve().parents[1])}
    procs = [subprocess.Popen([sys.executable,"-B","-c",script],env=env,stderr=subprocess.DEVNULL) for _ in range(3)]
    assert all(p.wait(timeout=10) == 0 for p in procs)
    assert sum(r["event"] == "concurrent" for r in records(tmp_path)) == 105


def test_unavailable_directory_skips_private_debug(tmp_path, monkeypatch):
    path = owned(tmp_path / "ordinary-file", "untouched")
    monkeypatch.setenv("MERCY_LOG_DIR",str(path))
    monkeypatch.setenv("MERCY_LOG_MODE","debug")
    with logs.running():
        assert not logs.debug_enabled()
        logs.event(logging.DEBUG,"trace",text="never written")
    assert path.read_text() == "untouched"


def test_sse_connects_immediately_with_metadata_only(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock
    import main

    monkeypatch.setenv("MERCY_LOG_MODE", "release")

    async def first_frame():
        response = await main.logs_sse(AsyncMock())
        try:
            return await asyncio.wait_for(anext(response.body_iterator), timeout=.2)
        finally:
            await response.body_iterator.aclose()

    assert asyncio.run(first_frame()) == ": connected\n\n"


@pytest.mark.parametrize("label", ["X-Amz-Signature", "X-Goog-Signature", "sig", "signature", "token"])
def test_pasted_signed_links_are_redacted(tmp_path, monkeypatch, label):
    monkeypatch.setenv("MERCY_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("MERCY_LOG_MODE", "debug")
    with logs.running():
        logs.event(logging.DEBUG, "trial.request", body={"text": f"这个链接 https://example.test/file?x=1&{label}=private-pasted"})
    row = next(r for r in records(tmp_path) if r["event"] == "trial.request")
    assert row["fields"]["body"]["text"] == "[redacted]"
    assert "private-pasted" not in json.dumps(row)
