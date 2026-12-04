import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from core import session_store
from core.xiaoxun_chat import XiaoxunChat


class LocalDialogueApp(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.chat = XiaoxunChat(Path(tmp))
        await session_store.init_store(str(Path(tmp) / "session.db"))
        self.addAsyncCleanup(session_store.close_store)
        self.addAsyncCleanup(self.chat.tasks.pilot.close)
        self.enterContext(patch.dict(os.environ, MERCY_DIALOGUE_PORT="18418", MERCY_DIALOGUE_MODEL="local"))
        self.model = self.enterContext(patch("core.xiaoxun_dialogue.reply", new_callable=AsyncMock))
        self.model.return_value = "它叫什么？"

    async def say(self, text, thread="one"):
        req = SimpleNamespace(thread_id=thread, message=text, local_request_id=None)
        return [json.loads(line[6:]) async for line in self.chat.stream(req)]

    async def test_history_ownership_and_forget(self):
        await self.say("比较 A 和 B 的语音样本")
        before = self.chat.tasks.current("one")
        await self.say("我养了一只云朵猫。")
        await self.say("它总爱趴在窗边。")
        self.assertEqual(self.model.await_args.kwargs["turns"], (
            {"role": "user", "content": "我养了一只云朵猫。"}, {"role": "assistant", "content": "它叫什么？"}))
        await self.say("我刚刚到家。", "two")
        self.assertEqual(self.model.await_args.kwargs["turns"], ())
        await self.say("忘掉我的称呼", "two")
        await self.say("晚上好")
        self.assertEqual(self.model.await_args.kwargs["turns"], ())
        await self.say("刚才查到什么了？")
        self.assertEqual(before, self.chat.tasks.current("one"))
        self.assertEqual(self.model.await_count, 4)

    async def test_late_and_fallback(self):
        entered, release = asyncio.Event(), asyncio.Event()
        async def delayed(*args, **kwargs):
            entered.set()
            await release.wait()
            return "迟到的旧回复"
        self.model.side_effect = delayed
        job = asyncio.create_task(self.say("今天外面好冷。"))
        await asyncio.wait_for(entered.wait(), 2)
        await self.say("先别说")
        release.set()
        self.assertFalse(any(e["type"] in {"chat.text","chat.audio"} for e in await job))
        self.assertFalse(self.chat.casual_history)
        self.model.side_effect = None
        self.model.return_value = None
        events = await self.say("今天有点冷", "two")
        self.assertTrue(any("手" in e.get("text","") or "凉" in e.get("text","") for e in events))
        with patch.dict(os.environ, MERCY_DIALOGUE_PORT=""):
            self.model.reset_mock()
            await self.say("晚上好", "two")
            self.model.assert_not_awaited()

    async def test_live_trial_is_exclusive(self):
        with patch.dict(os.environ, MERCY_LIVE_DIALOGUE_BUDGET="stub"), patch(
                "core.xiaoxun_live_dialogue.reply", new_callable=AsyncMock, return_value="远端桩") as remote:
            await self.say("今天有点冷", "mercy-0010-synthetic")
            remote.assert_awaited_once()
            self.model.assert_not_awaited()
