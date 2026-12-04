"""The dedicated consent thread uses the real reservation path and a local SDK double."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import MagicMock, patch

from core import xiaoxun_human_budget as budget
from core import xiaoxun_live_dialogue as live


class HumanSolTrial(IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(live, "ROOT", root))
        self.permit = root / budget.ORIGINAL["deepseek"]
        self.permit.parent.mkdir(parents=True)
        self.configure("human")
        self.policy = root / budget.POLICY
        self.policy.parent.mkdir(parents=True)
        self.policy.write_text(json.dumps({"version": 1, **budget.FLOORS}))
        budget.initialize(self.policy)
        budget.prepare_daily(self.policy, [], manifest_sha256="a" * 64)
        self.enterContext(patch.dict(os.environ, MERCY_HUMAN_CHAT_MODEL=live.HUMAN_SOL,
            MERCY_HUMAN_BUDGET_POLICY=str(self.policy), MERCY_DEEPSEEK_DIALOGUE_PERMIT=str(self.permit),
            MERCY_XIAOXUN_LOCAL="1", MERCY_DIALOGUE_TRIAL_THREAD="new-consent-owner", OPENAI_BASE_URL=live.BASE))
        self.enterContext(patch.object(live, "current_snapshot", return_value=SimpleNamespace(
            profiles_view={"lite": {"conversation": "deepseek:deepseek-flash@none"}})))
        self.enterContext(patch.object(live, "provider_key", return_value=("local-test", "test")))
        self.enterContext(patch.object(live.httpx, "AsyncClient", return_value=MagicMock()))
        self.client = self.enterContext(patch.object(live, "AsyncOpenAI"))
        self.responses = self.client.return_value.__aenter__.return_value.responses.create
        self.chat = self.client.return_value.__aenter__.return_value.chat.completions.create
        self.result = SimpleNamespace(output_text="沿纸边再折一下。", status="completed",
            _request_id="req-local", model=live.HUMAN_SOL, usage=MagicMock(model_dump=lambda: {"input_tokens": 91, "output_tokens": 21}))
        self.responses.return_value = self.result

    def configure(self, audience):
        self.permit.write_text(json.dumps(dict(provider="deepseek", audience=audience,
            original_permit=str(budget.ORIGINAL["deepseek"]), usd_reserved_per_send="0.01", slots=[14])))

    async def test_equivalent_prompt_history_reservation_and_receipt(self):
        turns = [{"role": "user", "content": "我拿了张纸。"}, {"role": "assistant", "content": "打算折什么？"}]
        text = "帮我折个纸船吧。"
        self.assertEqual(await live.reply(text, thread_id="new-consent-owner", turns=turns), self.result.output_text)
        request = self.responses.await_args.kwargs
        self.assertEqual(self.client.call_args.kwargs["max_retries"], 0)
        self.assertEqual(self.client.call_args.kwargs["base_url"], live.BASE)
        self.assertEqual(request["model"], live.HUMAN_SOL)
        self.assertEqual(request["reasoning"], {"effort": "low"})
        self.assertEqual((request["service_tier"], request["tools"], request["store"]), ("default", [], False))
        self.assertEqual(budget.status(self.policy)["openai"], 1)
        receipt = json.loads(next((self.policy.parent / "openai").glob("*-result.json")).read_text())
        self.assertEqual(receipt["usage"], {"input_tokens": 91, "output_tokens": 21})
        self.assertGreater(receipt["input_token_bound"], len(json.dumps(request, ensure_ascii=False).encode()))
        self.assertEqual(receipt["reserved_micros"], budget.status(self.policy)["reserved_micros"])
        for raw in [text, *[m["content"] for m in turns], self.result.output_text]:
            self.assertNotIn(raw, str(receipt))
        self.chat.assert_not_awaited()
        with patch.dict(os.environ, MERCY_HUMAN_CHAT_MODEL=""):
            self.chat.return_value = SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop",
                message=SimpleNamespace(content="好。"))], _request_id="req-local", model="deepseek-flash", usage=None)
            await live.reply(text, thread_id="new-consent-owner", turns=turns)
        deepseek = self.chat.await_args.kwargs
        self.assertEqual([{"role": "system", "content": request["instructions"]}, *request["input"]], deepseek["messages"])
        self.assertEqual(request["max_output_tokens"], deepseek["max_tokens"])

    async def test_fail_closed_and_count_requests(self):
        self.assertIsNone(await live.reply("你好", thread_id="old-thread"))
        self.configure("qa")
        self.assertIsNone(await live.reply("你好", thread_id="new-consent-owner"))
        self.configure("human")
        with patch.dict(os.environ, OPENAI_BASE_URL="https://example.invalid"):
            self.assertIsNone(await live.reply("你好", thread_id="new-consent-owner"))
        with patch.dict(os.environ, MERCY_DEEPSEEK_DIALOGUE_PERMIT=""):
            self.assertIsNone(await live.reply("你好", thread_id="new-consent-owner"))
        self.responses.assert_not_awaited()
        self.assertEqual(budget.status(self.policy)["openai"], 0)
        self.responses.side_effect = TimeoutError("never retain this plaintext")
        self.assertIsNone(await live.reply("你好", thread_id="new-consent-owner"))
        failure = next((self.policy.parent / "openai").glob("*-error.json")).read_text()
        self.assertNotIn("never retain", failure)
        self.assertNotIn("你好", failure)
        self.responses.side_effect = None
        self.result.model = "unexpected-model"
        self.assertIsNone(await live.reply("你好", thread_id="new-consent-owner"))
        self.assertEqual(budget.status(self.policy)["openai"], 2)
        self.chat.assert_not_awaited()
