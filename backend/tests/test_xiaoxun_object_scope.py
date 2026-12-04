"""Exercise intent routing and actual TaskPilot writes without network or model calls."""
import asyncio
from uuid import uuid4

import pytest

from core.xiaoxun_tasks import TaskConversation


@pytest.mark.asyncio
async def test_scope_source_and_question_are_independent(tmp_path):
    calls = []

    async def search(query):
        calls.append(query["subject"])
        return {"results": []}

    chat = TaskConversation(tmp_path / "ledger.db", search=search)
    thread = "scope"

    async def say(text):
        reply, pending = await chat.handle(thread, text, uuid4().hex)
        if pending:
            await pending[1]
        return reply

    try:
        await say("请核对 GitHub 的草稿能否合并，以及怎样标为可审阅。只看官网，不登录。最多两条。")
        old = chat.current(thread)
        await say("只参考官方文档，请核对 GitHub 和 GitLab 的草稿能否合并，以及怎样改为可供审阅的状态。不用登录。")
        new = chat.current(thread)
        assert new["task_id"] != old["task_id"] and new["revision"] == 1
        assert chat.ledger.snapshot(thread, old["task_id"]) == old
        assert [q["subject"] for q in new["spec"]["queries"]] == ["GitHub", "GitLab"]
        assert new["spec"]["max_items"] == 2
        assert new["spec"]["constraints"] == old["spec"]["constraints"]
        assert "不用登录" in new["sources"][0]["raw_text"]
        assert new["result"]["question_validation"]["requested"] == 4
        for words in ("只查一家就好。", "改为只看一个", "只查 GitHub 或 GitLab", "只查 GitHub 和另一个"):
            reply = await say(words)
            assert "哪一项" in reply and "GitHub" in reply and "GitLab" in reply
            assert chat.current(thread) == new
        reply = await say("只看官网，不登录。")
        assert "官网" in reply and chat.current(thread) == new
        await say("GitLab 先不看，只查 GitHub。最多两条，每条附官方原段链接。")
        kept = chat.current(thread)
        assert (kept["task_id"], kept["revision"]) == (new["task_id"], 2)
        assert kept["result"]["question_validation"]["requested"] == 2
        assert [q["subject"] for q in kept["spec"]["queries"]] == ["GitHub"]
        assert kept["spec"]["max_items"] == 2 and kept["spec"]["constraints"] == old["spec"]["constraints"]
        assert calls == ["GitHub", "GitHub", "GitLab", "GitHub"]
    finally:
        await chat.pilot.close()


@pytest.mark.asyncio
async def test_inflight_assignment_and_scope_only_cannot_expand(tmp_path):
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []
    async def held(query):
        calls.append(query["subject"])
        entered.set()
        await release.wait()
        return {"results": []}

    chat = TaskConversation(tmp_path / "ledger.db", search=held)
    single = "请核对 GitHub 的草稿能否合并，以及怎样标为可审阅。只看官网，不登录。"
    double = single.replace("GitHub 的", "GitHub 和 GitLab 的")
    try:
        _, (_, job) = await chat.handle("owner", single, "first")
        await asyncio.wait_for(entered.wait(), 2)
        running = chat.current("owner")
        reply, pending = await chat.handle("owner", double, "new")
        assert pending is None and "取消" in reply and "调查" in reply
        assert chat.current("owner") == running
        reply, pending = await chat.handle("owner", "改成只查 GitLab", "outside")
        assert pending is None and "GitHub" in reply
        assert chat.current("owner") == running
        release.set()
        await job
        assert calls == ["GitHub"] and chat.current("owner")["state"] == "completed"
    finally:
        release.set()
        await chat.pilot.close()
