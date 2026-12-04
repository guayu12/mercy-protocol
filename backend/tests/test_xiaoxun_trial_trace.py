"""Compare App results and private trial evidence against the real SDK's HTTP entities."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx

from core import runtime_logs, session_store
from core import xiaoxun_human_budget as budget
from core import xiaoxun_live_dialogue as live
from core.xiaoxun_chat import XiaoxunChat


class TrialTrace(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        permit = self.root / budget.ORIGINAL["deepseek"]
        permit.parent.mkdir(parents=True)
        permit.write_text(json.dumps(dict(provider="deepseek", audience="human",
            original_permit=str(budget.ORIGINAL["deepseek"]), usd_reserved_per_send="0.01", slots=[14])))
        policy = self.root / budget.POLICY
        policy.parent.mkdir(parents=True)
        policy.write_text(json.dumps({"version": 1, **budget.FLOORS}))
        budget.initialize(policy)
        budget.prepare_daily(policy, [], manifest_sha256="a" * 64)
        self.logs = self.root / "logs"
        self.enterContext(patch.dict(os.environ, MERCY_LOG_DIR=str(self.logs), MERCY_DEEPSEEK_DIALOGUE_PERMIT=str(permit),
            MERCY_HUMAN_BUDGET_POLICY=str(policy), MERCY_HUMAN_CHAT_MODEL=live.HUMAN_SOL, MERCY_LOG_MODE="debug",
            MERCY_XIAOXUN_LOCAL="1", MERCY_DIALOGUE_TRIAL_THREAD="owner", OPENAI_BASE_URL=live.BASE,
            DEEPSEEK_BASE_URL="https://api.deepseek.com", MERCY_DIALOGUE_PORT="", MERCY_XIAOXUN_OFFICIAL_READS="off"))
        self.enterContext(patch.object(live, "ROOT", self.root))
        self.enterContext(patch.object(live, "provider_key", return_value=("sk-FakeTransportCredential", "test")))
        self.enterContext(patch.object(live, "current_snapshot", return_value=SimpleNamespace(
            profiles_view={"lite": {"conversation": "deepseek:deepseek-flash@none"}})))
        self.wire = []
        self.status = 200
        self.answer = "轻响*两下。"
        def handler(request):
            if self.status != 200:
                obj = {"error": {"message": "NEVER-RECORD-UPSTREAM-ERROR", "type": "failure"}}
            elif request.url.path.endswith("/responses"):
                obj = {"id": "resp_echo", "object": "response", "status": "completed", "model": live.HUMAN_SOL,
                       "created_at": 1, "output": [{"type": "message", "role": "assistant", "id": "msg_test",
                       "status": "completed", "content": [{"type": "output_text", "annotations": [], "text": self.answer}]}]}
            else:
                obj = {"id": "chatcmpl-test", "object": "chat.completion", "created": 1, "model": "deepseek-flash",
                       "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": self.answer}}]}
            response = httpx.Response(self.status, json=obj, headers={"x-request-id": "req-test", "set-cookie": "WIRE-COOKIE"})
            self.wire.append((request.content, response.content))
            return response
        self.enterContext(patch.object(live, "httpx", SimpleNamespace(AsyncClient=lambda **kw:
            httpx.AsyncClient(transport=httpx.MockTransport(handler), **kw))))
        self.chat = XiaoxunChat(self.root)
        await session_store.init_store(str(self.root / "session.db"))
        self.addAsyncCleanup(self.chat.tasks.pilot.close)
        self.addAsyncCleanup(session_store.close_store)

    async def say(self, text, ident, thread="owner"):
        req = SimpleNamespace(thread_id=thread, local_request_id=ident, message=text, attachments=[])
        return [json.loads(frame[6:]) async for frame in self.chat.stream(req)]

    def rows(self):
        return [json.loads(line) for f in self.logs.glob("*.jsonl") for line in f.read_text().splitlines()]

    async def test_wire_matches_emitted_text_and_replay(self):
        console = io.StringIO()
        with redirect_stderr(console), redirect_stdout(console), runtime_logs.running():
            first = await self.say("先看窗外那颗*星。", "retry-key")
            await self.say("先看窗外那颗*星。", "retry-key")
            with patch.dict(os.environ, MERCY_HUMAN_CHAT_MODEL=""):
                await self.say("刚才那颗星呢？", "next-key")
            await self.say("停播", "stop-key")
            await self.say("这是其他线程的私人标识。", "other-key", "other")
            self.status = 400
            await self.say("那只白鹤飞回来了吗？", "failure-key")
        rows = self.rows()
        values = lambda event: [r["fields"] for r in rows if r["event"] == event]
        reqs, responses = values("trial.http.request"), values("trial.http.response")
        self.assertEqual(len(self.wire), 3)
        self.assertEqual([r["provider"] for r in reqs], ["openai", "deepseek", "openai"])
        for i, (outgoing, incoming) in enumerate(self.wire):
            self.assertEqual(reqs[i]["body"], json.loads(outgoing))
            self.assertEqual(reqs[i]["body_sha256"], hashlib.sha256(outgoing).hexdigest())
            if i < 2:
                self.assertEqual(responses[i]["body"], json.loads(incoming))
                self.assertEqual(responses[i]["body_sha256"], hashlib.sha256(incoming).hexdigest())
        self.assertEqual(responses[-1]["status_code"], 400)
        self.assertNotIn("body", responses[-1])
        self.assertEqual(responses[-1]["detail_omitted"], "upstream_error")
        self.assertEqual(len(values("trial.failed")), 1)
        inputs = values("trial.input")
        self.assertEqual(inputs[0]["attempt_key"], inputs[1]["attempt_key"])
        self.assertNotEqual(inputs[0]["turn_id"], inputs[1]["turn_id"])
        turn = next(r["turn_id"] for r in first if r["type"] == "turn")
        expected = [(r["type"], r["text"]) for r in first if r["type"] in ("chat.text", "chat.audio")]
        captured = [(r["event_type"], r["text"]) for r in values("trial.output") if
                    r["turn_id"] == turn and r["event_type"] in ("chat.text", "chat.audio")]
        self.assertEqual(expected, captured)
        self.assertIn("playback_stop", [r["route"] for r in values("trial.route")])
        for hidden in ("NEVER-RECORD-UPSTREAM-ERROR", "sk-FakeTransportCredential", "WIRE-COOKIE", "其他线程的私人标识"):
            self.assertNotIn(hidden, str(rows) + console.getvalue())
        self.assertNotIn("轻响", console.getvalue())

    async def test_normal_and_release_log_only_metadata(self):
        for mode in ("normal", "release"):
            self.logs = self.root / mode
            console = io.StringIO()
            with patch.dict(os.environ, MERCY_LOG_MODE=mode, MERCY_LOG_DIR=str(self.logs)), redirect_stderr(console), runtime_logs.running():
                await self.say("刚才那颗星呢？", mode)
                self.status = 500
                await self.say("纸鹤随后去了哪里？", mode + "-error")
                self.status = 200
            rows = self.rows()
            self.assertTrue(any(r["event"] == "trial.failed" and r["level"] == "ERROR" for r in rows))
            if mode == "normal":
                self.assertTrue(any(r["event"] == "trial.http.response" for r in rows))
            else:
                self.assertTrue(all(r["level"] in {"WARNING", "ERROR", "CRITICAL"} for r in rows))
            for secret in ("刚才那颗星", "纸鹤", "轻响", "NEVER-RECORD-UPSTREAM-ERROR"):
                self.assertNotIn(secret, str(rows) + console.getvalue())

    async def test_http_scope_opaque_data_and_redaction(self):
        hooks = live._wire_hooks("a" * 32, "openai", live.HUMAN_SOL)
        def req(url):
            return httpx.Request("POST", url, json={"input": "Authorization: Bearer private-test-only"})
        with redirect_stderr(io.StringIO()), runtime_logs.running():
            for foreign in ("https://other.invalid/v1/responses", live.BASE + "/responses?token=LEAK"):
                await hooks["request"][0](req(foreign))
            official = req(live.BASE + "/responses")
            await hooks["request"][0](official)
            for content_type, data in (("audio/wav", b"WAVE-never-log"), ("application/json", b"not-json"),
                                      ("application/json", b"x" * (live.TRACE_BODY_LIMIT + 1))):
                response = httpx.Response(200, request=official, headers={"Content-Type": content_type}, content=data)
                await hooks["response"][0](response)
            await hooks["response"][0](httpx.Response(200, request=official,
                json={"id": "resp_test", "output": [], "metadata": {"private": "NEVER_ATTRIBUTE"}}))
        rows = self.rows()
        self.assertEqual(sum(r["event"] == "trial.http.request" for r in rows), 1)
        detail = [r["fields"] for r in rows if r["event"] == "trial.http.response"]
        self.assertEqual([r["detail_omitted"] for r in detail], ["content_type", "invalid_json", "body_size", ["opaque_field"]])
        for marker in ("LEAK", "NEVER_ATTRIBUTE", "WAVE-never", "private-test-only"):
            self.assertNotIn(marker, str(rows))
