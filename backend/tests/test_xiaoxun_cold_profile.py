import asyncio
import sqlite3

import pytest

from core.xiaoxun_chat import XiaoxunChat
from core.xiaoxun_continuity import ContinuityUnavailable


def close(chat):
    asyncio.run(chat.tasks.pilot.close())


def test_missing_profile_returns_in_same_running_instance(tmp_path):
    first = XiaoxunChat(tmp_path)
    try:
        first.memory.handle("我个人偏好淡紫色，请记住。", "initial")
    finally:
        close(first)

    db = tmp_path / "continuity.db"
    saved = tmp_path / "removed.sqlite"
    db.rename(saved)
    second = XiaoxunChat(tmp_path)
    try:
        with pytest.raises(ContinuityUnavailable):
            second.memory.handle("我个人偏好蓝色，请记住。", "missing")
        assert not db.exists()
        saved.rename(db)
        row = second.memory.choices()["配色"]
        assert (row["value"], row["version"], row["source_id"]) == ("淡紫色", 1, "initial")
    finally:
        close(second)


def test_old_session_alone_cannot_authorize_new_memory_file(tmp_path):
    (tmp_path / "session.db").touch()
    chat = XiaoxunChat(tmp_path)
    try:
        with pytest.raises(ContinuityUnavailable):
            chat.memory.context()
        assert not (tmp_path / "continuity.db").exists()
    finally:
        close(chat)


def test_foreign_existing_file_is_not_used_as_an_empty_profile(tmp_path):
    db = tmp_path / "continuity.db"
    with sqlite3.connect(db) as conn:
        conn.execute("create table unrelated(payload text)")
        conn.execute("insert into unrelated values ('keep')")
    original = db.read_bytes()
    chat = XiaoxunChat(tmp_path)
    try:
        with pytest.raises(ContinuityUnavailable):
            chat.memory.context()
        assert db.read_bytes() == original
    finally:
        close(chat)
