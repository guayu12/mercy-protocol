"""Exercise persisted cue identity, timezone and lifecycle through actual App endpoints."""
import io
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from core.xiaoxun_attachment_cue import deadline, thread_scope

TZ = timezone(timedelta(hours=8))
DAY = datetime(2026, 12, 3, 11, 30, tzinfo=TZ)
REGISTER = "明天上午9点前，如果在这个聊天收到这份附件，提醒我核对东门台账。"


@pytest.fixture
def app(tmp_path, monkeypatch):
    import main
    monkeypatch.setattr(main, "LOCAL_XIAOXUN", True)
    monkeypatch.setenv("MERCY_XIAOXUN_DATA", str(tmp_path))
    monkeypatch.setenv("MERCY_XIAOXUN_OFFICIAL_READS", "off")
    (tmp_path / ".xiaoxun-demo").touch()
    with TestClient(main.app) as client:
        memory = main.app.state.companion.memory
        clock = [DAY]
        memory.now = lambda: clock[0]

        def upload(color, thread="home", filename="contract.png"):
            buf = io.BytesIO()
            Image.new("RGB", (10, 10), color).save(buf, "PNG")
            r = client.post("/api/upload", data={"thread_id":thread},
                files={"file": (filename,buf.getvalue(),"image/png")})
            r.raise_for_status()
            return r.json()["media_id"]

        def say(text, files=(), thread="home", intent=None):
            r = client.post("/api/chat", json={"mode":"chat","persona_id":"xiaoxun","thread_id":thread,
                "message":text,"attachments":list(files),"local_request_id":intent or str(uuid4())})
            r.raise_for_status()
            events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
            return [e["text"] for e in events if e["type"] == "chat.text"][-1]

        yield say,upload,clock,memory


def test_matching_time_identity_single_delivery(app):
    say, upload, clock, memory = app
    assert "一起发" in say(REGISTER)
    red = upload("red")
    assert "一起发" in say(REGISTER, [red,upload("blue")])
    assert "09:00" in say(REGISTER,[red],intent="my-commitment")
    assert "东门台账" not in say("附件来了。",[red])
    clock[0] = DAY.replace(day=4,hour=8,minute=45)
    assert "东门台账" not in say("附件来了。",[upload("blue")])
    assert "东门台账" not in say("附件来了。",[upload("red","other")],"other")
    assert "东门台账" not in say("还有什么待办？", thread="other")
    assert "东门台账" not in say("先安静陪我。",[red])
    assert "东门台账" not in say("附件来了。",[red])
    say("可以说话了。")
    new_id = upload("red",filename="different-name.png")
    answer = say("附件来了。",[new_id])
    assert new_id != red and "09:00 前收到这份附件" in answer and "记得核对东门台账" in answer
    assert "东门台账" not in say("附件来了。",[new_id])
    with sqlite3.connect(memory.store.path) as db:
        cue = db.execute("select media_id,claimed_version,emitted_at from xiaoxun_attachment_cues").fetchone()
    assert cue == (red,1,"2026-12-04T00:45:00+00:00")


def test_revise_expire_and_withdraw(app):
    say, upload, clock, memory = app
    sample = upload("red")
    say(REGISTER,[sample])
    assert "10:30" in say("把待办延期到后天上午十点半。")
    clock[0] = DAY.replace(day=4,hour=8,minute=45)
    assert "东门台账" not in say("附件来了。",[sample])
    clock[0] = DAY.replace(day=5,hour=10,minute=30)
    assert "东门台账" not in say("附件来了。",[sample])
    assert "移除" in say("撤回刚才那条待办。")
    assert memory.store.context(thread_scope("home"))["commitments"] == []
    assert memory.store.attachment_candidates(thread_scope("home"), clock[0]-timedelta(minutes=1)) == []


def test_deadline_clock_formats():
    assert deadline("明早九点前",DAY).hour == 9
    assert deadline("明天09:15前",DAY).minute == 15
    assert deadline("后天晚上八点半",DAY).hour == 20
    assert deadline("明天25:80前",DAY) is None
