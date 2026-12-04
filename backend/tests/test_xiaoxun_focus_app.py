"""Local App route checks using generated PNGs and a disposable instance."""
import hashlib
import io
import json
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image


def test_focus_app(tmp_path, monkeypatch):
    monkeypatch.setenv("MERCY_XIAOXUN_DATA", str(tmp_path))
    monkeypatch.setenv("MERCY_XIAOXUN_OFFICIAL_READS", "off")
    monkeypatch.delenv("MERCY_LIVE_DIALOGUE_BUDGET", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".xiaoxun-demo").touch()
    import main
    monkeypatch.setattr(main, "LOCAL_XIAOXUN", True)
    with TestClient(main.app) as client:
        def say(text, ids=(), thread="owner"):
            response = client.post("/api/chat", json=dict(mode="chat", persona_id="xiaoxun", thread_id=thread,
                message=text, attachments=list(ids), local_request_id=uuid4().hex))
            response.raise_for_status()
            return [e["text"] for line in response.text.splitlines() if line.startswith("data: ")
                    and (e := json.loads(line[6:]))["type"] == "chat.text"][-1]

        def upload(color):
            out = io.BytesIO()
            Image.new("RGB", (12, 12), color).save(out, "PNG")
            data = out.getvalue()
            response = client.post("/api/upload", data={"thread_id": "owner"},
                headers={"origin": "http://testserver"}, files={"file": (color+".png", data, "image/png")})
            response.raise_for_status()
            ident = response.json()["media_id"]
            assert client.get("/api/media/"+ident, params={"thread_id":"owner"}).content == data
            for params in ({}, {"thread_id": "elsewhere"}):
                assert client.get("/api/media/"+ident, params=params).status_code == 404
            return ident, hashlib.sha256(data).hexdigest()

        say("比较 A 和 B 的语音样本。")
        task = main.app.state.companion.tasks.current("owner")
        url = f"/api/tasks/{task['task_id']}/focus"
        def focus():
            return client.get(url, params={"thread_id": "owner"}).json()["binding"]

        old, old_hash = upload("red")
        say("看这张截图的左列。", [old])
        assert focus()["sha256"] == old_hash
        new, new_hash = upload("blue")
        words = "请看新图右列。"
        say(words, [new])
        binding = focus()
        assert binding == dict(media_id=new, sha256=new_hash, region="right_column", task_id=task["task_id"],
                               revision=1, thread_id="owner", source_text=words)
        assert "左列" in say("请看新图左列和右列。")
        assert focus() == binding
        say("只看 A")
        assert focus() is None
        say("这次请看新图右列。")
        assert (focus()["revision"], focus()["sha256"]) == (2, new_hash)
        assert "找不到" in say(words, [new], thread="elsewhere")
        assert client.get(url, params={"thread_id":"elsewhere"}).status_code == 404
        print(json.dumps({"r1": binding, "r2": focus(), "old_sha256": old_hash}, ensure_ascii=False))
