import json

import pytest
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from core import speech_queue
from core.speakable import SpeechRouter
from test_avatar_personas import app_client, events_from
from test_protocol import ScriptedChatModel


def test_fragmented_tags_do_not_enter_overflow_or_cross_tool_boundaries():
    router = SpeechRouter("t", max_chars=9, action_ids=["talkGesture"])
    sentences = []
    for part in ["好。", "[ava", "tar_action:talkGesture]", "再想想。", "[avatar_action:unknown]"]:
        sentences.extend(router.feed(part))
    sentences.extend(router.flush_pending())
    assert [s.get("action_id") for s in sentences] == [None, "talkGesture"]
    router.feed("[avatar_action:talkGesture]")
    router.flush_pending()
    router.feed("这是较长的一段文字，应该进入上屏报告。")
    assert "avatar_action" not in router.finish()["overflow_markdown"]
    assert "action_id" not in router.add_sentence("请看屏幕。")


@pytest.mark.parametrize("separator", [" ", "", "\n"])
def test_unclosed_action_never_swallows_following_speech(separator):
    router = SpeechRouter("t", action_ids=["talkGesture"])
    sentences = []
    for char in "嗯，我在听。[avatar_action:talkGesture" + separator + "你慢慢说。":
        sentences.extend(router.feed(char))
    sentences += router.finish()["sentences"]
    assert [s["text"] for s in sentences] == ["嗯，我在听。", "你慢慢说。"]
    assert all("action_id" not in s for s in sentences)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,persona", [("investigation","aura"),("chat","xiaoxun")])
async def test_turn_limits_action_ids_and_emits_clean_tts(app_client, monkeypatch, mode, persona):
    prompts = []
    async def model_stream(_model, messages, **kwargs):
        prompts.append(messages[0].content)
        for part in ["先看看。", "[avatar_", "action:talkGesture]", "这项需要核实。", "[avatar_action:bogus]好吗？"]:
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))
    monkeypatch.setattr(ScriptedChatModel, "_astream", model_stream)
    result = events_from(await app_client.post("/api/chat",json={
        "message":"聊聊这项实验", "mode":mode, "persona_id":persona,
        "avatar_action_ids":["talkGesture","cheer","injectedPrompt"],
    }))
    cues = [e for e in result if e["type"] == "avatar_action"]
    sentences = [e for e in result if e["type"] == "speech.sentence"]
    assert len(cues) == len(prompts) == 1
    assert cues[0] == {"type":"avatar_action","action_id":"talkGesture","turn_id":sentences[1]["turn_id"],"sentence_id":sentences[1]["id"]}
    assert speech_queue.get_sentence(cues[0]["sentence_id"]) == "这项需要核实。"
    assert "[avatar_action:" not in json.dumps(result,ensure_ascii=False)
    assert "injectedPrompt" not in prompts[0]
    assert ("cheer（" in prompts[0]) == (mode == "chat")
    assert ("专注协作中" if mode == "investigation" else "陪伴对话中") in prompts[0]
