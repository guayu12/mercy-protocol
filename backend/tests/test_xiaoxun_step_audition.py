import asyncio
import hashlib
import io
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from core import xiaoxun_step_audition as step
from core import xiaoxun_human_budget as budget


class StepAuditionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        rel=Path("docs/tasks/MERCY-0026/author/quota-qa/permit.json")
        self.path=self.root/rel
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps(dict(audience="qa", original_permit=str(rel), reserved_usd="0.03", slot=23)))
        self.policy = self.root / budget.POLICY
        self.policy.parent.mkdir(parents=True)
        self.policy.write_text(json.dumps({"version": 1, **budget.FLOORS}))
        budget.initialize(self.policy)
        budget.prepare_daily(self.policy, [], manifest_sha256="a" * 64)
        self.receipts = self.policy.parent / "stepfun"
        self.enterContext(patch.object(step,"ROOT",self.root))
        self.enterContext(patch.dict(os.environ,MERCY_XIAOXUN_LOCAL="1",MERCY_STEP_AUDITION_THREAD="trial",
                                     MERCY_STEP_AUDITION_PERMIT=str(self.path)))
        self.enterContext(patch.object(step,"credential",return_value="test"))
        self.svc=step.Audition()

    async def test_dedicated_thread_cache_and_original_grant(self):
        with patch.object(step,"fetch_audio",new=AsyncMock(return_value=b"mock")) as send:
            for thread, text, current in [("other","一句",True),("trial","一句",False),("trial","长"*601,True)]:
                with self.assertRaises(step.AuditionUnavailable):
                    await self.svc.render(thread,"a",text,lambda:current)
            send.assert_not_awaited()
            copied=self.root/"copy.json"
            copied.write_bytes(self.path.read_bytes())
            with patch.dict(os.environ,MERCY_STEP_AUDITION_PERMIT=str(copied)):
                self.assertIsNone(step.permit("trial"))
            value=await self.svc.render("trial","a","一句",lambda:True)
            self.assertEqual(await self.svc.render("trial","a","一句",lambda:True),value)
            with self.assertRaises(step.AuditionUnavailable):
                await step.Audition().render("trial","a","一句",lambda:True)
            await step.Audition().render("trial","b","另一句",lambda:True)
            self.assertEqual(send.await_count, 2)

    async def test_superseded_or_double_click(self):
        started=asyncio.Event()
        release=asyncio.Event()
        current=True
        async def blocked(*args):
            started.set()
            await release.wait()
            return b"mock"
        with patch.object(step,"fetch_audio",side_effect=blocked) as send:
            first=asyncio.create_task(self.svc.render("trial","a","现场回复",lambda:current))
            await asyncio.wait_for(started.wait(),2)
            with self.assertRaises(step.AuditionUnavailable):
                await self.svc.render("trial","a","现场回复",lambda:current)
            current=False
            release.set()
            with self.assertRaises(step.AuditionUnavailable):
                await first
            send.assert_awaited_once()
            self.assertFalse(self.svc.cache)
            result=json.loads((self.receipts/"1-daily-result.json").read_text())
            self.assertFalse(result["current_after_response"])

    async def test_timeout_uses_slot(self):
        with patch.object(step,"fetch_audio",side_effect=TimeoutError) as send:
            for _ in range(2):
                with self.assertRaises(step.AuditionUnavailable):
                    await self.svc.render("trial","a","现场回复",lambda:True)
            send.assert_awaited_once()
            self.assertTrue((self.receipts/"1-daily-error.json").is_file())

    async def test_legacy_receipt_and_old_shared_row_match_current_sentence(self):
        for ident, prefix in (("old-shared", ""), ("old-permit", "legacy:speech:")):
            digest = hashlib.sha256(f"trial\0{ident}".encode()).hexdigest()
            budget.reserve_micros(self.policy, "stepfun", prefix + digest, 30_000)
        previous = budget.status(self.policy)["reserved_micros"]
        with patch.object(step, "fetch_audio", new=AsyncMock(return_value=b"recording")) as send:
            for ident in ("old-shared", "old-permit"):
                with self.assertRaises(step.AuditionUnavailable) as conflict:
                    await self.svc.render("trial", ident, "相同的内容。", lambda: True)
                self.assertEqual(conflict.exception.status, 409)
            self.assertEqual(previous, budget.status(self.policy)["reserved_micros"])
            send.assert_not_awaited()
            await self.svc.render("trial", "new-id", "相同的内容。", lambda: True)
            send.assert_awaited_once()

    async def test_human_limit_includes_previous_use_and_cached_replay(self):
        rel = Path("docs/tasks/MERCY-0026/author/quota-human/permit.json")
        path = self.root / rel
        path.parent.mkdir(parents=True)
        slots = [24, *range(48, 67)]
        path.write_text(json.dumps(dict(audience="human", slots=slots, reserved_usd="0.03",
                                        original_permit=str(rel))))
        (path.parent / "24-reserved.json").write_text("{}")
        started, release = asyncio.Event(), asyncio.Event()

        async def fetch(key, text):
            started.set()
            await release.wait()
            return b"sample"

        with patch.dict(os.environ, MERCY_STEP_AUDITION_PERMIT=str(path)), \
             patch.object(step, "fetch_audio", side_effect=fetch) as send:
            first = asyncio.create_task(self.svc.render("trial", "first", "第一句", lambda: True))
            await asyncio.wait_for(started.wait(), 2)
            with self.assertRaises(step.AuditionUnavailable):
                await self.svc.render("trial", "first", "第一句", lambda: True)
            self.assertEqual(len(list(self.receipts.glob("*-reserved.json"))), 1)
            release.set()
            await first
            for index in range(18):
                last = await self.svc.render("trial", str(index), "其他回复", lambda: True)
            self.assertEqual(await self.svc.render("trial", "17", "其他回复", lambda: True), last)
            last_spend = budget.status(self.policy)["reserved_micros"]
            budget.reserve_micros(self.policy, "openai", "fills-daily", budget.MICROS_LIMIT-last_spend)
            with self.assertRaises(step.AuditionUnavailable) as exhausted:
                await step.Audition().render("trial", "next", "下一句", lambda: True)
            self.assertEqual(exhausted.exception.status, 409)
            self.assertEqual(send.await_count, 19)

    async def test_current_long_text_uses_one_slot_and_never_uses_short_http(self):
        text = "小桥流水。" * 101 + "最后是明天见。"
        with patch.object(step, "fetch_narration", new=AsyncMock(return_value=b"sample")) as stream, \
             patch.object(step, "fetch_audio", new=AsyncMock()) as http:
            first = await self.svc.render("trial", "long", text, lambda: True)
            replay = await self.svc.render("trial", "long", text, lambda: True)
            self.assertEqual(first, replay)
            self.assertEqual(stream.await_args.args[1], text)
            self.assertEqual(stream.await_count, 1)
            http.assert_not_awaited()
            self.assertEqual(len(list(self.receipts.glob("*-reserved.json"))), 1)

    async def test_fixed_official_request_body(self):
        out=io.BytesIO()
        with wave.open(out,"wb") as w:
            w.setparams((1,2,24000,0,"NONE",""))
            w.writeframes(bytes(9600))
        def handler(req):
            self.assertEqual(str(req.url),step.ENDPOINT)
            self.assertEqual(json.loads(req.content),{"model":"stepaudio-3-tts","voice":"tianrunnvsheng",
                             "input":"现在这句。","response_format":"wav","speed":1})
            return httpx.Response(200,content=out.getvalue())
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with patch.object(step.httpx,"AsyncClient",return_value=client):
            self.assertEqual(await step.fetch_audio("test","现在这句。"),out.getvalue())
