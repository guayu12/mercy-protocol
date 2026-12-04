"""End-to-end history delivery over the App SSE and displayed receipt routes."""

from pathlib import Path

import pytest

from core import xiaoxun_history_trial
from core.xiaoxun_chat import XiaoxunChat
from test_xiaoxun_quiet_app import INVESTIGATION, THREAD, events_of, quiet_app


WORDS = "这两份上回交给我的结果，各自怎么写的？"
EXPLICIT = "请给我看上次的调查结果。"


@pytest.mark.asyncio
@pytest.mark.parametrize("cold", [False, True])
async def test_history_retry_returns_original_delivery_and_no_audio(quiet_app, monkeypatch, cold):
    import main

    client, companion, say, model = quiet_app
    await say(INVESTIGATION)
    monkeypatch.setenv("MERCY_XIAOXUN_HISTORY_RESULT_TRIAL", "1")
    model.return_value = xiaoxun_history_trial.SHOW_PREVIOUS_RESULT
    original = await say(WORDS, "lost")
    answer, = events_of(original, "chat.text")
    assert "固定样本 A" in answer["text"] and events_of(original, "chat.audio")
    delivery = answer["delivery"]
    model.assert_awaited_once_with(WORDS, thread_id=THREAD, turns=(), facts=None, history_offer=True)
    task_id = companion.tasks.current(THREAD)["task_id"]
    ledger = companion.tasks.ledger
    before = ledger.events(THREAD, task_id)
    with ledger.tx() as db:
        output_count = db.execute("SELECT COUNT(*) FROM pilot_outputs").fetchone()[0]

    reopened = None
    if cold:
        await companion.tasks.pilot.close()
        reopened = XiaoxunChat(Path(ledger.path).parent)
        monkeypatch.setattr(main.app.state, "companion", reopened)
    try:
        replay = await say(WORDS, "lost")
        assert replay[0]["turn_id"] == delivery["turn_id"] and replay[0]["preserve_playback"]
        assert events_of(replay, "chat.text") == [answer]
        assert not events_of(replay, "chat.audio")
        assert model.await_count == 1 and ledger.events(THREAD, task_id) == before
        with ledger.tx() as db:
            assert db.execute("SELECT COUNT(*) FROM pilot_outputs").fetchone()[0] == output_count
        receipt = {key: value for key, value in delivery.items() if key != "corrections"}
        received = await client.post("/api/xiaoxun/delivery", headers={"Origin": str(client.base_url).rstrip("/")},
                                     json={**receipt, "stage": "displayed"})
        assert received.status_code == 204
        acknowledged = await say(WORDS, "lost")
        assert [event["type"] for event in acknowledged] == ["done"]
        assert model.await_count == 1
    finally:
        if reopened:
            await reopened.tasks.pilot.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["revoked", "new-task", "different-words", "old-database"])
async def test_history_retry_does_not_recover_unavailable_output(quiet_app, change):
    _, companion, say, model = quiet_app
    await say(INVESTIGATION)
    original = await say(EXPLICIT, "lost")
    answer, = events_of(original, "chat.text")
    assert answer.get("delivery") and "固定样本 A" in answer["text"]
    ledger = companion.tasks.ledger
    if change == "revoked":
        ledger.revoke_result(THREAD, ledger.last_completion(THREAD), "fixture")
    elif change == "new-task":
        await say("帮我比较 A 和 C 的语音样本。")
    elif change == "old-database":
        with ledger.tx() as db:
            db.execute("DELETE FROM pilot_history_deliveries")
    retry = await say(EXPLICIT if change != "different-words" else WORDS, "lost")
    assert "固定样本 A" not in str(retry)
    assert "delivery" not in str(retry)
    assert not events_of(retry, "chat.audio")
    model.assert_not_awaited()
