"""Targeted behavior tests with a controllable read; no live service or external API."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from uuid import uuid4

from core import session_store
from core.xiaoxun_chat import XiaoxunChat


class LocalChatTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name)
        # Match the local App lifespan: classify the new instance before creating its session database.
        self.chat = XiaoxunChat(path)
        self.addAsyncCleanup(self.chat.tasks.pilot.close)
        await session_store.init_store(str(path / "session.db"))
        self.addAsyncCleanup(session_store.close_store)

    def request(self, text, intent=None):
        return SimpleNamespace(thread_id="single", message=text, local_request_id=intent or uuid4().hex)

    async def collect(self, request):
        return [json.loads(line[6:]) async for line in self.chat.stream(request)]

    async def test_inflight_pause_resume_narrow_and_late_original(self):
        entered, release = asyncio.Event(), asyncio.Event()
        original = self.chat.tasks.pilot.search

        async def hold(query):
            entered.set()
            await release.wait()
            return await original(query)

        self.chat.tasks.pilot.search = hold
        old = asyncio.create_task(self.collect(self.request("帮我比较 A 和 B 的语音样本")))
        await asyncio.wait_for(entered.wait(), 2)
        await self.collect(self.request("先暂停这项调查"))
        self.assertEqual(self.chat.tasks.current("single")["state"], "paused")
        resume = asyncio.create_task(self.collect(self.request("接着查")))
        await asyncio.sleep(0.03)
        narrow = asyncio.create_task(self.collect(self.request("B 先不查了，只看 A")))
        await asyncio.sleep(0.03)
        release.set()
        earlier, _, latest = await asyncio.gather(old, resume, narrow)
        self.assertFalse(any(e["type"] == "chat.audio" for e in earlier))
        result = next(e for e in latest if e["type"] == "chat.audio")
        self.assertIn("固定样本 A", result["text"])
        self.assertNotIn("固定样本 B", result["text"])
        self.assertTrue(self.chat.audio_current(result["id"]))
        quiet = await self.collect(self.request("安静陪我一会儿"))
        self.assertFalse(any(e["type"] == "chat.audio" for e in quiet))
        self.assertFalse(self.chat.audio_current(result["id"]))
        self.assertEqual(self.chat.tasks.current("single")["state"], "completed")

    async def test_retry_rechecks_current_without_dispatch(self):
        request = self.request("帮我比较 A 和 B 的中文语音打断。")
        await self.collect(request)
        await self.collect(self.request("这轮只看 A"))
        task = self.chat.tasks.current("single")
        before = self.chat.tasks.ledger.events("single", task["task_id"])
        events = await self.collect(request)
        self.assertEqual(before, self.chat.tasks.ledger.events("single", task["task_id"]))
        self.assertEqual(self.chat.tasks.current("single")["task_id"], task["task_id"])
        self.assertNotIn("固定样本 B", next(e["text"] for e in events if e["type"] == "chat.text"))

    async def test_memory_origin_forget_and_defer(self):
        for text in ("叫我阿兰", "改一下，叫我阿禾", "忘掉我的称呼"):
            await self.collect(self.request(text))
        view = self.chat.memory.context()
        self.assertFalse(view["preferences"])
        await self.collect(self.request("帮我记下明天接着看草稿审阅的资料。"))
        before = self.chat.memory.context()["commitments"][0]
        await self.collect(self.request("那件事推迟到后天"))
        after = self.chat.memory.context()["commitments"][0]
        self.assertEqual(before["key"], after["key"])
        self.assertLess(before["due_at"], after["due_at"])
        self.assertNotIn("明天", after["value"])

    async def test_command_source_across_chat_threads_and_telemetry(self):
        from core import log_bus
        marker = "合成样本月桂"
        request = self.request("以后叫我" + marker, "fixed-command")
        queue = log_bus.subscribe()
        try:
            await self.collect(request)
            await self.collect(request)
            record, = self.chat.memory.context()["preferences"]
            self.assertEqual((record["version"], record["source_id"], record["source_text"]),
                             (1, "fixed-command", request.message))
            other = self.request("你还记得我叫什么吗？")
            other.thread_id = "second-thread"
            reply = await self.collect(other)
            self.assertTrue(any(marker in e.get("text", "") for e in reply))
            withdraw = self.request("撤回我的称呼偏好", "withdraw-command")
            withdraw.thread_id = other.thread_id
            await self.collect(withdraw)
            await self.collect(request)
            self.assertFalse(self.chat.memory.context()["preferences"])
            await asyncio.sleep(0)
            while not queue.empty():
                self.assertNotIn(marker, queue.get_nowait())
        finally:
            log_bus.unsubscribe(queue)

    async def test_completed_comparison_then_new_question_and_real_narrowing(self):
        await self.check_followup("请比较 GitHub 和 GitLab 的草稿能否合并，以及怎样改为可审阅。")

    async def test_equivalent_new_question_and_ambiguous_scope(self):
        await self.check_followup("请比较 GitHub 和 GitLab 的草稿能否合并，以及怎样改为可供审阅的状态。")

    async def check_followup(self, question):
        async def empty_search(query):
            return {"results": []}

        await self.collect(self.request("帮我比较 A 和 B 的语音样本"))
        tasks = self.chat.tasks
        original = tasks.current("single")
        self.assertEqual(original["state"], "completed")
        tasks.pilot.search = empty_search

        await self.collect(self.request(question))
        comparison = tasks.current("single")
        self.assertNotEqual(original["task_id"], comparison["task_id"])
        self.assertEqual(comparison["revision"], 1)
        self.assertEqual([q["subject"] for q in comparison["spec"]["queries"]], ["GitHub", "GitLab"])

        clarification = await self.collect(self.request("改为只看一个"))
        self.assertTrue(any("你想留下哪一项" in e.get("text", "") for e in clarification))
        self.assertEqual(tasks.current("single"), comparison)

        await self.collect(self.request("只看 GitHub"))
        narrowed = tasks.current("single")
        self.assertEqual((narrowed["task_id"], narrowed["revision"]), (comparison["task_id"], 2))
        self.assertEqual([q["subject"] for q in narrowed["spec"]["queries"]], ["GitHub"])
        self.assertEqual(tasks.ledger.snapshot("single", original["task_id"]), original)
