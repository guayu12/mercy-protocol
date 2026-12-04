"""Explicit, thread-local reminder for a registered attachment before a local deadline."""
import asyncio
from datetime import datetime, timedelta
import re

from core.xiaoxun_focus import _read_upload


def thread_scope(thread):
    return f"local-demo:xiaoxun:thread:{thread}"


def is_control(text):
    return bool(re.search(r"待办|约定|提醒", text) and re.search(r"撤回|撤销|取消|忘掉|不要再提醒|别再提醒|推迟|延期|改到|办完", text))


def is_registration(text):
    return not is_control(text) and bool(re.search(r"提醒我", text) and re.search(r"附件|截图|这张图|这份图", text)
                and re.search(r"收到|收到了|再发|发来|上传|发给你", text))


def _number(text):
    if text.isdigit():
        return int(text)
    digits = "零一二三四五六七八九"
    text = text.replace("两", "二")
    if "十" in text:
        tens, units = text.split("十", 1)
        return (digits.index(tens) if tens else 1) * 10 + (digits.index(units) if units else 0)
    return digits.index(text)


def deadline(text, now, *, preserve=None):
    days = 2 if "后天" in text else 1 if re.search(r"明天|明[早晚]", text) else None
    if days is None:
        return None
    number = r"[0-9零一二两三四五六七八九十]{1,3}"
    match = re.search(rf"({number})\s*(?:点|时|[:：])\s*(半|{number})?", text)
    date = now + timedelta(days=days)
    if not match:
        return date.replace(hour=preserve.hour, minute=preserve.minute, second=0, microsecond=0) if preserve else None
    try:
        hour = _number(match[1])
        minute = 30 if match[2] == "半" else _number(match[2]) if match[2] else 0
        if re.search(r"下午|晚上|傍晚|明晚", text) and 1 <= hour < 12:
            hour += 12
        return date.replace(hour=hour, minute=minute, second=0, microsecond=0)
    except ValueError:
        return None


async def register(memory, thread, text, intent, records, still_current):
    if len(records) != 1:
        return "请把要认的那一张附件和这条约定一起发给我，我好认准。"
    when = deadline(text, memory.now())
    if not when or not re.search(r"前|以前|之前", text):
        return "你希望在明天还是后天、几点以前收到附件时提醒？"
    value = text.partition("提醒我")[2].strip(" ，。；;：:")
    if not value:
        return "看到这个附件时，具体要提醒你做哪件事？"
    try:
        digest, _ = await asyncio.to_thread(_read_upload, records[0])
    except (ValueError, OSError):
        return "我读不到这个附件，请把原件重新发一次。"
    if not still_current():
        return ""
    scope = thread_scope(thread)
    memory.store.apply(scope, "commitment", intent, action="set", value=value, expected_version=0,
                       source_id=intent, source_text=text, due_at=when.isoformat(),
                       attachment=(records[0]["media_id"], digest))
    return f"记下了。{when:%m月%d日 %H:%M} 前，你在这段对话里再发来这份附件时，我会提醒你{value}。"


async def match(memory, thread, records):
    if not records:
        return None
    candidates = memory.store.attachment_candidates(thread_scope(thread), memory.now())
    if not candidates:
        return None
    for record in records:
        try:
            digest, _ = await asyncio.to_thread(_read_upload, record)
        except (ValueError, OSError):
            continue
        for cue in candidates:
            if digest == cue["sha256"]:
                return cue
    return None
