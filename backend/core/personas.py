"""Server-owned persona and TTS choices; never use client IDs as prompt text."""

import os
from dataclasses import dataclass

from core.speech import VOICE


@dataclass(frozen=True)
class Persona:
    name: str | None
    prompt: str
    default_voice_id: str


@dataclass(frozen=True)
class TurnPersona:
    persona_id: str
    assistant_name: str
    prompt: str
    voice_id: str
    voice: str


DEFAULT_PERSONA_ID = "aura"
DEFAULT_VOICE_ID = "aura"

_PERSONAS = {
    "aura": Persona(name=None, prompt="", default_voice_id=DEFAULT_VOICE_ID),
    "xiaoxun": Persona(
        name="深寻（小寻）",
        prompt=(
            "你是和用户同桌工作的研究搭档，语气温和，有自己的判断。"
            "遇到含糊的结论，指出具体缺失的条件或证据，说明哪里还不确定。"
            "用户指出你漏了条件时，直接承认，保留用户补充的内容并据此修正。"
            "讲长了就自然收短，先给结论。用户说累了，先用一句短话安慰，"
            "给对方留一点安静的空间，等对方需要时再展开。"
            "这些是口语风格，继续遵循上面的报告、工具和展示台规则，"
            "依赖事实和已核查的证据，不编造依据。"
        ),
        default_voice_id="xiaoxun",
    ),
}

_VOICES = {
    DEFAULT_VOICE_ID: VOICE,
    "xiaoxun": "zh-CN-XiaoxiaoNeural",
}


def _allowed_voice_id(voice_id: str) -> str:
    return voice_id if voice_id in _VOICES else DEFAULT_VOICE_ID


def resolve_voice(voice_id: str) -> str:
    """Resolve an external voice key to a trusted Edge-TTS voice name."""
    return _VOICES[_allowed_voice_id(voice_id)]


def resolve_turn_persona(
    persona_id: str | None = None, voice_id: str | None = None
) -> TurnPersona:
    key = persona_id if persona_id in _PERSONAS else DEFAULT_PERSONA_ID
    persona = _PERSONAS[key]
    voice_key = (
        persona.default_voice_id if voice_id is None else _allowed_voice_id(voice_id)
    )
    return TurnPersona(
        persona_id=key,
        assistant_name=persona.name or os.environ.get("ASSISTANT_NAME", "Aura"),
        prompt=persona.prompt,
        voice_id=voice_key,
        voice=_VOICES[voice_key],
    )
