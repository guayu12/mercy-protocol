import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from core import xiaoxun_live_dialogue as live


class LiveDialogueTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "budget.json"
        self.path.write_text(json.dumps({"slots": [4, 5, 6], "thread_id": "synthetic", "usd_reserved_per_send": "0.01"}))
        self.enterContext(patch.dict(os.environ, MERCY_LIVE_DIALOGUE_BUDGET=str(self.path)))
        spec = SimpleNamespace(provider="openai", model=live.MODEL, effort="none")
        self.enterContext(patch.object(live, "current_snapshot", return_value=SimpleNamespace(active="full", spec=lambda _: spec)))
        self.enterContext(patch.object(live, "provider_key", return_value=("unit-test", "test")))
        self.enterContext(patch.object(live, "_base_url", return_value=live.BASE))
        self.enterContext(patch.object(live.httpx, "AsyncClient", return_value=MagicMock()))
        client = self.enterContext(patch.object(live, "AsyncOpenAI"))
        self.send = client.return_value.__aenter__.return_value.responses.create
        self.result = SimpleNamespace(status="completed", output_text="先从草稿转为可审阅。", model=live.MODEL,
                                      _request_id="fake", usage=MagicMock(model_dump=lambda: {"input_tokens": 22}))
        self.send.return_value = self.result
        self.fact = {"status": "supported", "url": "https://docs.github.com/path#original-anchor",
                     "text":"原句", "quote":"Original", "evidence_id":"e1"}

    async def test_source_rebuilt_after_success(self):
        value = await live.reply("然后呢", thread_id="synthetic", facts=[self.fact, self.fact])
        self.assertEqual(value, "先从草稿转为可审阅。\nhttps://docs.github.com/path#original-anchor")
        args = self.send.await_args.kwargs
        self.assertNotIn(self.fact["url"], json.dumps(args))
        self.assertEqual(args["service_tier"], "default")
        self.assertEqual(args["tools"], [])
        self.assertTrue((self.path.parent / "4-reserved.json").exists())

    async def test_rejection_and_restart_share_unchanged_cap(self):
        self.result.output_text = "请看 https://docs.github.com/changed"
        self.assertIsNone(await live.reply("哪里", thread_id="synthetic", facts=[self.fact]))
        self.assertFalse(json.loads((self.path.parent / "4-result.json").read_text())["accepted"])
        self.result.output_text = "知道了。"
        self.assertEqual(await live.reply("继续", thread_id="synthetic"), "知道了。")
        self.send.side_effect = TimeoutError
        self.assertIsNone(await live.reply("等一下", thread_id="synthetic"))
        self.assertIsNone(await live.reply("第四次", thread_id="synthetic"))
        self.assertEqual(self.send.await_count, 3)
        self.assertTrue((self.path.parent / "6-error.json").exists())

    async def test_private_thread_missing_evidence_and_disabled(self):
        self.assertIsNone(await live.reply("隐私", thread_id="regular"))
        self.assertIsNone(await live.reply("问题", thread_id="synthetic", facts=[]))
        with patch.dict(os.environ, MERCY_LIVE_DIALOGUE_BUDGET=""):
            self.assertIsNone(await live.reply("问候", thread_id="synthetic"))
        self.send.assert_not_awaited()
