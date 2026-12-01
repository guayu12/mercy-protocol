"""Trusted sentence gestures and their private streaming control channel."""

import json
import re
from pathlib import Path

PUBLIC = json.loads(Path(__file__).with_name("public_motions.json").read_text(encoding="utf-8"))
ID_END = re.compile(r"[^a-zA-Z0-9_-]")
PREFIX = "[avatar_action:"
RESEARCH = {
    "takeNotes": "记下条件", "checkSources": "核对资料",
    "pausePen": "停笔思考", "pointCondition": "指出条件",
    "noticeMissingCondition": "发现漏项", "correctLine": "更正笔记",
}
COMPANION = {
    "listenNod": "点头倾听", "offerPen": "递笔", "showNotes": "展示笔记",
    "spin": "应邀转圈", "doze": "应邀休息", "cheer": "共同庆祝好消息",
}


def allowed_actions(offered, persona, mode):
    catalog = {key: entry["semantic"] for key, entry in PUBLIC.items()
               if (mode or "investigation") in entry["modes"]}
    if persona == "xiaoxun":
        catalog.update(RESEARCH)
        if mode == "chat":
            catalog.update(COMPANION)
    return {key: label for key, label in catalog.items() if key in offered}


def action_prompt(actions, mode, persona):
    if not actions:
        return ""
    choices = "、".join(f"{key}（{label}）" for key, label in actions.items())
    context = ("专注协作中，优先安静核对与简短解释。" if mode != "chat" else
               "陪伴对话中自然回应；休息、舞步、转圈或庆祝须有明确邀请或适当情境。")
    style = "小寻像同桌研究搭档，动作克制。" if persona == "xiaoxun" else "Aura 轻柔回应，给对方说话的空间。"
    return (context + style + "多数句子无需动作。合适时只在该句台词开头写 "
            "[avatar_action:ID] 并立即接上台词，每句最多一个。从本回合可用项中选：" + choices +
            "。标签只用于口头发言，禁止在报告、工具参数中写入或解释它。")


class ActionTags:
    """Split model deltas into literal text and complete reserved tags, across token boundaries."""
    def __init__(self):
        self.tail = ""
        self.payload = None

    def feed(self, chunk):
        text = self.tail + chunk
        self.tail = ""
        while text:
            if self.payload is not None:
                boundary = ID_END.search(text)
                end = boundary.start() if boundary else len(text)
                # Long/malformed IDs are consumed but can never match the catalog.
                self.payload = (self.payload + text[:end])[:64]
                if end == len(text):
                    return
                closing = text[end] == "]"
                yield True, self.payload if closing else ""
                self.payload = None
                text = text[end + int(closing):]
                continue
            start = text.find(PREFIX)
            if start >= 0:
                if start:
                    yield False, text[:start]
                self.payload = ""
                text = text[start + len(PREFIX):]
                continue
            for size in range(min(len(PREFIX)-1,len(text)),0,-1):
                if text.endswith(PREFIX[:size]):
                    self.tail = text[-size:]
                    text = text[:-size]
                    break
            if text:
                yield False, text
            return

    def finish(self):
        tail, self.tail, self.payload = self.tail, "", None
        return tail if not tail.startswith("[avatar_") else ""


def strip_tags(text):
    tags = ActionTags()
    return "".join(s for control, s in tags.feed(text) if not control) + tags.finish()
