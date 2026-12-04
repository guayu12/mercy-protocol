"""Playback controls and investigation routing through the Xiaoxun API."""

import asyncio
import json
from uuid import uuid4
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio

from core import xiaoxun_live_dialogue


THREAD = "quiet-synthetic"
INVESTIGATION = "帮我比较 A 和 B 的语音样本。"
QUIET_REQUEST = "先别念了，我想安静一会儿。"
MODEL_REPLY = "我听见了。"


@pytest_asyncio.fixture
async def quiet_app(tmp_path, monkeypatch):
    # Import before the temporary override so pytest restores main's original mode.
    import main

    monkeypatch.setenv("MERCY_XIAOXUN_LOCAL", "1")
    monkeypatch.setenv("MERCY_XIAOXUN_DATA", str(tmp_path))
    monkeypatch.setenv("MERCY_LOG_DIR", str(tmp_path / "runtime-logs"))
    monkeypatch.setenv("MERCY_XIAOXUN_OFFICIAL_READS", "off")
    monkeypatch.setenv("MERCY_DEEPSEEK_DIALOGUE_PERMIT", str(tmp_path / "stub-only.json"))
    monkeypatch.setenv("MERCY_DIALOGUE_TRIAL_THREAD", THREAD)
    monkeypatch.setenv("MERCY_LIVE_DIALOGUE_BUDGET", "")
    (tmp_path / ".xiaoxun-demo").touch()

    monkeypatch.setattr(main, "LOCAL_XIAOXUN", True)
    monkeypatch.setattr(main.app.state, "companion", None, raising=False)
    model = AsyncMock(return_value=MODEL_REPLY)
    monkeypatch.setattr(xiaoxun_live_dialogue, "reply", model)
    async with main.app.router.lifespan_context(main.app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://testserver") as client:
            async def say(message, request_id=None):
                response = await client.post("/api/chat", json={
                    "message": message, "thread_id": THREAD, "persona_id": "xiaoxun",
                    "mode": "chat", "local_request_id": request_id or uuid4().hex,
                })
                response.raise_for_status()
                assert response.headers["content-type"].startswith("text/event-stream")
                return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]

            yield client, main.app.state.companion, say, model


def events_of(events, kind):
    return [event for event in events if event["type"] == kind]


@pytest.mark.asyncio
@pytest.mark.parametrize("words", [
    "这条街真安静",
    "今天办公室好安静啊，你觉得呢",
    "先别念了，我头有点疼",
    "太吵了，先别说话",
    "声音有点吵，先别出声了好不好，我打个电话",
], ids=["quiet-street", "quiet-office", "headache", "noisy", "phone-call"])
async def test_unmatched_quiet_words_return_to_dialogue(quiet_app, words):
    _, companion, say, model = quiet_app
    await say(INVESTIGATION)
    task = companion.tasks.current(THREAD)
    assert task["state"] == "completed"

    response = await say(words, "quiet-words")
    model.assert_awaited_once_with(words, thread_id=THREAD, turns=(), facts=None)
    assert [event["text"] for event in events_of(response, "chat.text")] == [MODEL_REPLY]
    assert [event["text"] for event in events_of(response, "chat.audio")] == [MODEL_REPLY]
    assert not events_of(response, "playback.stop")
    assert THREAD not in companion.quiet
    assert companion.tasks.current(THREAD) == task

    retry = await say(words, "quiet-words")
    assert [event["text"] for event in events_of(retry, "chat.text")] == [MODEL_REPLY]
    assert not events_of(retry, "chat.audio")
    assert not events_of(retry, "playback.stop")
    assert model.await_count == 1
    assert companion.tasks.current(THREAD) == task


@pytest.mark.asyncio
async def test_exact_controls_and_quote_leave_readable_result_intact(quiet_app):
    client, companion, say, model = quiet_app
    result = await say(INVESTIGATION)
    task = companion.tasks.current(THREAD)
    history = f"/api/tasks/{task['task_id']}/history"

    async def read_result():
        response = await client.get(history, params={"thread_id": THREAD})
        response.raise_for_status()
        return response.json()["result"]

    before = await read_result()
    assert before is not None
    audio, = events_of(result, "chat.audio")

    async def permission():
        return (await client.head(f"/api/speech/{audio['id']}", params={"thread_id": THREAD})).status_code

    assert await permission() == 204
    exact = await say("停播", "exact-stop")
    stop, = events_of(exact, "playback.stop")
    assert stop["reason"] == "safeword"
    assert not events_of(exact, "chat.audio")
    assert await permission() == 409
    assert THREAD not in companion.quiet
    assert not events_of(await say("停播", "exact-stop"), "playback.stop")
    model.assert_not_awaited()

    quote = "「停播。暂停调查。安静。」"
    quoted = await say(quote)
    turn, = events_of(quoted, "turn")
    assert turn["preserve_playback"] is True
    assert not events_of(quoted, "playback.stop")
    assert events_of(quoted, "chat.audio")
    model.assert_awaited_once_with(quote, thread_id=THREAD, turns=(), facts=None)
    audio, = events_of(quoted, "chat.audio")
    assert await permission() == 204

    natural = await say(QUIET_REQUEST, "quiet-request")
    stop, = events_of(natural, "playback.stop")
    assert stop["reason"] == "request"
    assert not events_of(natural, "chat.audio")
    assert THREAD in companion.quiet
    assert await permission() == 409
    assert model.await_count == 1
    assert not events_of(await say("晚上好。"), "chat.audio")
    assert events_of(await say("可以说话了"), "chat.audio")
    assert THREAD not in companion.quiet
    assert not events_of(await say(QUIET_REQUEST, "quiet-request"), "playback.stop")
    assert THREAD not in companion.quiet
    assert await read_result() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(("message", "expected"), [
    ("再核对刚才的官网依据，环境很安静", "这次关闭了官网读取，我没法重新核对。"),
    ("请重新核对官网上的依据，办公室现在很安静", "这次关闭了官网读取，我没法重新核对。"),
])
async def test_existing_source_review_branch_still_handles_mixed_language(quiet_app, message, expected):
    _, companion, say, model = quiet_app
    await say(INVESTIGATION)
    task = companion.tasks.current(THREAD)

    response = await say(message)
    assert [event["text"] for event in events_of(response, "chat.text")] == [expected]
    assert companion.tasks.current(THREAD) == task
    model.assert_not_awaited()


@pytest.mark.asyncio
async def test_existing_topic_clarification_still_handles_mixed_language(quiet_app):
    _, companion, say, model = quiet_app
    await say("比较 GitHub 和 GitLab 草稿能否合并，以及如何设置那个状态。")
    assert companion.tasks.pending_question(THREAD) is not None

    response = await say("我是说改为可审阅。这里很安静。")
    assert "范围是 GitHub、GitLab" in events_of(response, "chat.text")[0]["text"]
    assert companion.tasks.pending_question(THREAD) is None
    task = companion.tasks.current(THREAD)
    assert task["state"] == "completed"
    assert "改为可审阅" in task["spec"]["goal"]
    model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("words", "state", "receipt"), [
    ("先别念了，顺便把刚才的调查也暂停一下", "paused", "这项调查已暂停"),
    ("先别念了，别取消这项调查，手头的调查先暂停", "paused", "这项调查已暂停"),
    ("先别出声了，取消这项调查", "cancelled", "这项调查已经取消"),
], ids=["pause", "pause-despite-negated-cancel", "cancel"])
async def test_only_explicit_investigation_control_affects_running_read(quiet_app, words, state, receipt):
    _, companion, say, model = quiet_app
    pilot = companion.tasks.pilot
    original_search = pilot.search
    entered, release = asyncio.Event(), asyncio.Event()

    async def held_search(query):
        entered.set()
        await release.wait()
        return await original_search(query)

    pilot.search = held_search
    investigation = asyncio.create_task(say(INVESTIGATION))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        task = companion.tasks.current(THREAD)
        assert task["state"] == "running"

        await say(QUIET_REQUEST)
        assert THREAD in companion.quiet
        assert companion.tasks.current(THREAD) == task
        await say("可以说话了")

        for aside in (
            "先别念了，先暂停一下，我想自己看会儿文字",
            "别说了吧，朗读先暂停一下，手头的任务照常",
            "先别念了，别取消这项调查",
            "我想安静想想，先别念了，刚才那项调查需要暂停吗？",
            "刚才那句是「先别出声，取消这项调查」，我是在举例。",
        ):
            response = await say(aside)
            assert [event["text"] for event in events_of(response, "chat.text")] == [MODEL_REPLY]
            assert not events_of(response, "playback.stop")
            assert companion.tasks.current(THREAD) == task
            assert model.await_args.args == (aside,)
        calls = model.await_count
        conflicting = "先别念了，暂停这项调查，取消这项调查"
        response = await say(conflicting)
        assert [event["text"] for event in events_of(response, "chat.text")] == [
            "你想对这项调查执行哪一个操作？"
        ]
        assert not events_of(response, "playback.stop")
        assert companion.tasks.current(THREAD) == task

        response = await say(words, "explicit-control")
        current = companion.tasks.current(THREAD)
        assert current["task_id"] == task["task_id"]
        assert current["revision"] == task["revision"]
        assert current["state"] == state
        text, = events_of(response, "chat.text")
        assert text["text"].startswith(receipt)
        assert not events_of(response, "playback.stop")
        assert THREAD not in companion.quiet

        audit = pilot.ledger.events(THREAD, current["task_id"])
        retry = await say(words, "explicit-control")
        assert not events_of(retry, "playback.stop")
        assert pilot.ledger.events(THREAD, current["task_id"]) == audit
        assert model.await_count == calls
    finally:
        release.set()
        await asyncio.wait_for(investigation, timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize(("words", "revoked"), [
    ("想到可审阅那一步，我突然理解同事为什么紧张了。", False),
    ("前面你查清楚的那两点是怎么写的来着？我想核一下笔记。", True),
    ("翻到那段合并规则，我才发现开会时我们说的是两件事。", False),
    ("我想照着笔记确认一下，你上回查清楚的两条原话是什么来着？", True),
], ids=["comment-06", "revoked-03", "new-comment", "new-revoked-reading"])
async def test_implicit_task_words_return_to_dialogue(quiet_app, words, revoked):
    _, companion, say, model = quiet_app
    seeded = await say(INVESTIGATION)
    task = companion.tasks.current(THREAD)
    ledger = companion.tasks.ledger
    previous_text, = events_of(seeded, "chat.audio")
    if revoked:
        completion = ledger.last_completion(THREAD)
        ledger.revoke_result(THREAD, completion, "fixture-revoke")
    with ledger.tx() as db:
        before = db.execute("SELECT COUNT(*) FROM pilot_tasks").fetchone()[0]
    before_events = ledger.events(THREAD, task["task_id"])

    response = await say(words, "conversation")
    model.assert_awaited_once_with(words, thread_id=THREAD, turns=(), facts=None)
    assert [event["text"] for event in events_of(response, "chat.text")] == [MODEL_REPLY]
    assert [event["text"] for event in events_of(response, "chat.audio")] == [MODEL_REPLY]
    assert previous_text["text"] not in str(response)
    retry = await say(words, "conversation")
    assert [event["text"] for event in events_of(retry, "chat.text")] == [MODEL_REPLY]
    assert not events_of(retry, "chat.audio")
    assert model.await_count == 1
    with ledger.tx() as db:
        assert db.execute("SELECT COUNT(*) FROM pilot_tasks").fetchone()[0] == before == 1
    assert ledger.events(THREAD, task["task_id"]) == before_events
    assert companion.tasks.pending_question(THREAD) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("words", ["请你对比。", "先对比一下。", "帮我调查一下。", "帮我核对草稿能不能合并。"])
async def test_explicit_investigation_without_subject_still_asks(quiet_app, words):
    _, companion, say, model = quiet_app

    response = await say(words)

    assert "你想比较哪两项" in events_of(response, "chat.text")[0]["text"]
    assert companion.tasks.current(THREAD) is None
    model.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("topic", ["草稿合并。", "草稿能否合并？", "怎样转为可审阅？"])
async def test_comparison_topic_clarification_supplies_no_default_new_assignment(quiet_app, topic):
    _, companion, say, model = quiet_app
    response = await say("请比较 GitHub 和 GitLab。")
    assert events_of(response, "chat.text")[0]["text"].startswith("你想比较哪一点")
    response = await say("刚才说起可审阅，我才想起明天还有一场会。")
    assert [event["text"] for event in events_of(response, "chat.text")] == [MODEL_REPLY]
    assert companion.tasks.current(THREAD) is None

    assert [event["text"] for event in events_of(await say(topic), "chat.text")] == [MODEL_REPLY]
    assert companion.tasks.current(THREAD) is None

    response = await say("请比较 GitHub 和 GitLab。")
    assert events_of(response, "chat.text")[0]["text"].startswith("你想比较哪一点")
    response = await say(topic)
    assert "范围是 GitHub、GitLab" in events_of(response, "chat.text")[0]["text"]
    assert companion.tasks.current(THREAD)["state"] == "completed"
