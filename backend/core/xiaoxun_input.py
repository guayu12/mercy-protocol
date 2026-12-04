"""Separate a user's action request from content they submitted for discussion."""
from dataclasses import dataclass
import re

PLAYBACK_SAFEWORD = "停播"
# Long unframed prose is safe to discuss, but cannot authorize a side effect just
# because its first or last sentence looks imperative. Explicitly framed requests still work.
MAX_UNFRAMED_ACTION_CHARS = 512

_QUOTED = re.compile(r'```[\s\S]*?(?:```|$)|(?m:^\s*>[^\n]*)|“[^”]*(?:”|$)|「[^」]*(?:」|$)|『[^』]*(?:』|$)|"[^"\n]*"')
_REPORTED = re.compile(r"(?:研究者|受访者|参与者|作者|用户|他|她|他们|对方|文中|原文|笔记|示例|例子|故事里)[^。！？；;\n]{0,15}"
                       r"(?:转述|提到|写道|写着|说过|说道|说|要求|答过|回答|示范|举例)")
_MATERIAL = re.compile(r"(?:下文|以下|下面|这里是|这是|附上|贴上|我贴的)?(?:是|为)?(?:一段)?(?:示例|举例|比如|例如|原文|正文|材料|引用|提示词|聊天记录|研究摘录|笔记)(?:如下|内容)?[：:]")
def addressed_text(text):
    """Keep the speaker's own framing for local controls; generation still receives the submitted text."""
    def quoted(match):
        literal = match[0]
        before = text[:match.start()]
        if (re.search(r"(?:叫我|喊我|称呼我为|把|偏好|喜欢|要求用|这次用)\s*$", before)
                and re.fullmatch(r'[「“"]([\w·-]{1,25})[」”"]', literal)):
            return literal
        return " "
    outer = _QUOTED.sub(quoted, text)
    before_material = _MATERIAL.split(outer, maxsplit=1)[0]
    if before_material != outer:
        outer = before_material
    return "".join(part for part in re.findall(r"[^。！？;；\n]+[。！？;；\n]?", outer)
                   if not _REPORTED.search(part)).strip()


@dataclass(frozen=True)
class InputIntent:
    controls: str
    material: bool = False
    playback: str | None = None


# Playback controls describe the whole utterance, including a limited optional reason.
# A mention inside prose, quoted dialogue, or a question never stops the player's current audio.
_QUIET = re.compile(r"(?:小寻[，,\s]*)?(?:(?:现在|今天|暂时|这次|麻烦你|请你?|你|先)\s*)*"
    r"(?:安静(?:点|一点|一会儿?|一下|地?陪(?:着)?我(?:一会儿?)?)?|别(?:再)?(?:说(?:话)?|出声|读|念|朗读|播放)(?:了)?|"
    r"(?:不要|不用)(?:再)?(?:说话|读|念|朗读|播放)(?:了)?|停(?:一下|止)?(?:播放|朗读|念)|暂停(?:一下)?(?:朗读|播放))"
    r"(?:吧|好吗|一下|一会儿)?(?:[，,]\s*(?:我(?:想|要|需要)?(?:自己|先)?(?:看|读|想想|看会儿|安静|静一静|休息|歇歇)|让我(?:自己|先)?(?:看|读|安静|休息))(?:一会儿|一下|就好|了)?)?[。！!\s]*")
_RESUME = re.compile(r"(?:小寻[，,\s]*)?(?:现在|请|你|先)?(?:可以说话了|可以说了|可以念(?:了)?|恢复朗读|读给我听|念给我听)[吧。！!\s]*")
_ANALYSE = re.compile(r"(?:概括|总结|提炼|解读|点评|润色|分析|归纳|翻译|改写|评价|讨论)"
                      r"(?:一下)?(?:这|上|下|刚才那)(?:一)?(?:段|份|篇|面|个)?(?:话|文字|资料|材料|内容|记录|摘录|引文|笔记|文章|说明|例子)")
_LABEL = re.compile(r"(?m)^\s*(?:[-*#>]\s+|\[[^\]\n]{1,35}\]\s*|[^：:\n。！？]{1,18}[：:]\s*)")
# Only a distinctly framed action outside a marked document may dispatch side effects.
_ADDRESSED_PREFIX = r"(?:小寻[，,\s]*)?(?:(?:今天|现在|今晚|请你?|我想请你|我想让(?:你|小寻)|我想听你?|帮我|麻烦你|你|先|从头到尾|逐字)\s*)*"
_ACTION = re.compile(r"^" + _ADDRESSED_PREFIX +
                     r"(?:查|核对|调查|搜|比较|对比|记住|记下|忘掉|撤回|读|念|背|朗读|讲|把.{1,45}(?:背|读|念)|"
                     r"取消(?:调查|任务)|暂停(?:调查|任务)|继续(?:调查|任务))")
_SOURCE_FIRST_INVESTIGATION = re.compile(
    r"^(?:(?:接下来|这次|然后)\s*)?" + _ADDRESSED_PREFIX + r"(?:仍|先|只|仅)?(?:用|按|根据|依据|参考|以)\s*"
    r"(?:官网(?:资料|文档|说明)?|官方(?:文档|资料|说明|来源|网站|页面|原文))"
    r"(?:为准)?[，,、；;\s]*(?:(?:请你?|帮我|麻烦你|再|先)\s*)*"
    r"(?:查|核对|核实|调查|搜|比较|对比|对照|比一比)"
)
_WORDING_DISCUSSION = re.compile(
    r"(?:这|那|上面(?:的)?|刚才(?:的)?)(?:一)?(?:句(?:话|子)?|段(?:话)?|种(?:说法|写法)|些字|几个字)"
    r"[^。！？!?；;]{0,30}(?:措辞|语气|写法|开头|改写|读起来|听起来|听着|啰嗦|礼貌|自然|顺[吗不口]|像在催)"
    r"|(?:我(?:刚才|刚|正在|只)?(?:在|想|是想)?(?:写|改|拟|练习)(?:一条|一个)?提示(?:词)?"
    r"|这是我(?:刚才|刚|先前)?(?:记下|抄下|写下)的说法"
    r"|(?:只|仅)(?:问|谈|聊|讨论|评价)(?:这|那)?(?:句话|句子|措辞|语气|写法))"
)
_DECLINED_LOOKUP = re.compile(
    r"(?:^|[，,。！？!?；;])\s*(?:(?:实际(?:上)?|现在|眼下|暂时|这次|先|请)[，,]?\s*)*"
    r"(?:不要|不用|不必|无需|别|不需要|不想让你|不)(?:(?:再|真的?|实际|帮我|替我|你|去)\s*)*"
    r"(?:查(?:询|找)?|核(?:对|实)|调查|搜(?:索)?)(?:这(?:件事|个问题|一项|项|两项))?"
    r"(?:了|就好|即可)?\s*(?=$|[，,。！？!?；;])"
)
_EXPLICIT_REASSIGNMENT = re.compile(
    r"[，,。！？!?；;]\s*(?:(?:不过|但(?:是)?)[，,]?\s*)?"
    r"(?P<request>(?:现在|接下来|这次|然后)\s*(?:请|麻烦|帮我|我想请你))"
)
_END_MATERIAL = re.compile(r"(?:以上(?:是|为)(?:全部)?(?:原文|材料|记录|正文)|(?:原文|材料|记录|正文)(?:结束|完))[。！!：:\s]*(.*)$",re.S)


def _source_first_request(original, unquoted):
    """Keep wording discussion outside any separately addressed investigation."""
    first = _SOURCE_FIRST_INVESTIGATION.match(original)
    blocks = (*_WORDING_DISCUSSION.finditer(unquoted), *_DECLINED_LOOKUP.finditer(unquoted))
    if not blocks:
        return original if first else None
    if len(original) <= MAX_UNFRAMED_ACTION_CHARS and len(original.splitlines()) == 1:
        # A later, clearly addressed request can supersede discussion or a withdrawal.
        last_stop = max(block.end() for block in blocks)
        for restart in _EXPLICIT_REASSIGNMENT.finditer(unquoted):
            start = restart.start("request")
            if start < last_stop:
                continue
            tail = original[start:]
            if (tail == unquoted[start:] and _SOURCE_FIRST_INVESTIGATION.match(tail)
                    and not (_MATERIAL.search(tail) or _REPORTED.search(tail)
                             or _ANALYSE.search(tail) or re.search(r"[：:]", tail)
                             or PLAYBACK_SAFEWORD in tail)):
                return tail
    return "" if first else None


def interpret(text):
    original = text.strip()
    if original == PLAYBACK_SAFEWORD:
        return InputIntent("", playback="safeword")
    if _QUIET.fullmatch(original):
        return InputIntent(original, playback="request")
    if _RESUME.fullmatch(original):
        return InputIntent(original, playback="resume")
    controls = addressed_text(original)
    lines = original.splitlines()
    unquoted = _QUOTED.sub(lambda match: " " * len(match[0]), original)
    marker = _MATERIAL.search(unquoted)
    source_request = _source_first_request(original, unquoted)
    if source_request == "":
        return InputIntent("", material=True)
    if source_request is not None and source_request != original and not marker:
        return InputIntent(source_request)
    reported = _REPORTED.search(original)
    # Independent clauses/paragraphs and source formatting indicate submitted prose even
    # without a 'material:' header. Normal short compound requests retain their own framing.
    sentences = re.findall(r"[^。！？!?\n]+[。！？!?]", original)
    unframed_long = len(original) > MAX_UNFRAMED_ACTION_CHARS
    material = bool(unframed_long or marker or reported or _ANALYSE.search(original) or _LABEL.search(original)
                    or len(lines) > 1 or len(sentences) >= 3 or PLAYBACK_SAFEWORD in original
                    or (controls != original and _QUOTED.search(original)))
    if not material:
        return InputIntent(controls)
    end = _END_MATERIAL.search(unquoted)
    if end:
        tail = addressed_text(original[end.start(1):])
        if len(tail) <= MAX_UNFRAMED_ACTION_CHARS and _ACTION.match(tail):
            return InputIntent(tail)
    if marker:
        head = addressed_text(original[:marker.start()]).strip()
        if len(head) <= MAX_UNFRAMED_ACTION_CHARS and _ACTION.match(head) and not _ANALYSE.search(head):
            return InputIntent(head)
    source_first = source_request == original and unquoted == original and not re.search(r"[：:]", original)
    if (not unframed_long and len(lines) == 1 and not (marker or reported or _LABEL.search(original)
            or _ANALYSE.search(original)) and (_ACTION.match(original) or source_first)):
        # A directly addressed multi-clause request remains usable. Bound its authority
        # to the speaker's request line; individual paragraphs may contain contrary examples.
        if controls and PLAYBACK_SAFEWORD not in controls:
            return InputIntent(controls)
    return InputIntent("", material=True)
