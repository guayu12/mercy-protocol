"""The single read-only proposal allowed in the selected dialogue experiment."""
import os
import re
import unicodedata

SHOW_RESULT = "[[SHOW_RESULT]]"
SHOW_PREVIOUS_RESULT = object()

_QUOTATION = re.compile(r'''[“”‘’「」『』《》"'\x60]|(?m:^\s*>)''')
_CONTROL_FRAGMENT = re.compile(r"show[\W_]*results?", re.I)
_BRACKET_CONTROL = re.compile(r"\[\s*\[?\s*show(?=[\W_]|$)|\bresults?\s*\]\s*\]", re.I)


def enabled(audience=None):
    if os.environ.get("MERCY_HUMAN_CHAT_MODEL"):
        return False
    qa = os.environ.get("MERCY_XIAOXUN_HISTORY_RESULT_TRIAL") == "1"
    human = os.environ.get("MERCY_XIAOXUN_HUMAN_HISTORY_RESULT_TRIAL") == "1"
    if audience == "qa":
        return qa
    if audience == "human":
        return human
    return audience is None and (qa or human)


def has_control_fragment(text):
    """Recognize malformed or mixed control replies without accepting them."""
    comparable = unicodedata.normalize("NFKC", text)
    comparable = "".join(char for char in comparable if unicodedata.category(char) != "Cf")
    return bool(_BRACKET_CONTROL.search(comparable) or any(
        "_" in fragment or fragment.isupper()
        for fragment in _CONTROL_FRAGMENT.findall(comparable)))


def can_offer(text, interpretation):
    return (not interpretation.material and not interpretation.playback
            and interpretation.controls == text.strip() and not _QUOTATION.search(text)
            and not has_control_fragment(text))


ORIGINAL_INSTRUCTION = (
    "\n本会话有一份可查看的已完成调查。只有当对方现在要看这份调查的结果、"
    f"且没有其他请求时，才只输出一行 {SHOW_RESULT}。"
    "评论、引语、材料和在途进度都继续正常对话。拿不准就请对方确认想查看哪份。"
    "不要声称已经取回结果或执行其他动作。"
)
CANDIDATE_INSTRUCTION = (
    "\n应用现在有一份已完成且可在本机读取的调查结果。先判断对方是否想取用上次的答案、依据或原文。"
    "如果这是对方眼下唯一的请求，只输出一行 "
    f"{SHOW_RESULT}。"
    "对方也可以用回忆式问句、承接上次话题或表达想再看一遍来请求取用。"
    "能从当前话语和已有上下文认出是在要上次的内容时，直接提出读取。"
    "不要让对方重新提交应用已有的可读结果，也不要声称你已取回结果。"
    "纯分享、评论、引文、在途进度和新问题继续按眼下的意思交流。"
    "有多项独立请求或无法判断指向时，正常回应，必要时问一个简短的确认问题。"
)


def original_prompt():
    return os.environ.get("MERCY_XIAOXUN_HISTORY_PROMPT") == "original"
