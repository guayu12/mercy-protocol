import unittest
from unittest.mock import patch

from core import xiaoxun_dialogue as dialogue


class DialogueTest(unittest.IsolatedAsyncioTestCase):
    @patch.dict("os.environ", {}, clear=True)
    @patch.object(dialogue, "_generate")
    async def test_default_never_connects(self, generate):
        self.assertIsNone(await dialogue.reply("你好"))
        generate.assert_not_called()

    @patch.dict("os.environ", {"MERCY_DIALOGUE_MODEL": "local", "MERCY_DIALOGUE_PORT": "12345"})
    @patch.object(dialogue, "_generate", return_value="还在想那只猫？")
    async def test_recent_chat_only(self, generate):
        turns = [{"role": "user", "content": str(i)} for i in range(6)]
        turns.append({"role": "system", "content": "rejected"})
        self.assertEqual(await dialogue.reply("猫呢", turns=turns), "还在想那只猫？")
        port, body = generate.call_args.args
        self.assertEqual(port, 12345)
        self.assertEqual([m["content"] for m in body["messages"][1:]], ["1","2","3","4","5","猫呢"])
        self.assertNotIn("tools", body)

    @patch.dict("os.environ", {"MERCY_DIALOGUE_MODEL": "local", "MERCY_DIALOGUE_PORT": "12345"})
    @patch.object(dialogue, "_generate", side_effect=TimeoutError)
    async def test_unavailable_uses_fallback(self, generate):
        self.assertIsNone(await dialogue.reply("猫呢"))
        generate.assert_called_once()
