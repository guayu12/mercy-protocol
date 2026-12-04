"""Bounded local conversation adapter for one user's Xiaoxun instance."""
import asyncio
import os
import json
import re
from pathlib import Path
from core.xiaoxun_sources import CONTEXT_CHANGED, DRAFT_ACCEPTANCE, assess_evidence, draft_topics, is_draft_scope, recheck_draft_pages, search_official_drafts

from core.task_pilot import PilotError, TaskCommand, TaskPilot, TaskSpec, canonical, token

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = {"GitHub": "docs.github.com", "GitLab": "docs.gitlab.com",
           "A": "a.example", "B": "b.example", "C": "c.example"}
SUBJECT = re.compile(r"git\s*hub|git\s*lab|(?<![A-Za-z0-9])[ABC](?![A-Za-z0-9])", re.I)
NARROW = re.compile(r"只[想需用要]?(?:看|查|留|比|保留|关注|核对|研究)|(?P<change>改(?:成|为))|仅(?:查|看|留|保留)|就(?:看|查)|保留")
SUBJECT_LIST = re.compile(rf"(?:{SUBJECT.pattern})(?:\s*(?:和|与|及|、|跟|以及)\s*(?:{SUBJECT.pattern}))*", re.I)
SKIP = re.compile(r"(?:先)?(?:不(?:用|要|再)?(?:看|查|比(?:较)?|核对)|不用|不要|去掉|排除|删掉|跳过|放下|算了)")
OFFICIAL_ONLY = re.compile(r"(?:只|仅)(?:想|要|需要)?(?:看|查|用|核对|参考|依据|采用|允许)\s*"
                           r"(?:官网|官方(?:文档|网站|资料|说明|来源|原文|页面|渠道))")
WORK = re.compile(r"比较|对比|对照|比一比|(?<!调)查(?:一查|一下|查)?|核对|看看|帮我看|研究|区别|能否合并|可审阅|差别"
                  r"|^(?:小寻[，, ]*)?(?:(?:请你?|帮我|麻烦你|现在)\s*)*调查")
_PROGRESS_REQUEST = re.compile(
    r"(?:小寻[，, ]*)?(?:请问|请你?|帮我|麻烦你)?(?:告诉我|说说|看看)?"
    r"(?:(?:当前|现在|目前|刚才|手头|后台)(?:的)?[，, ]*)?"
    rf"(?:(?P<subjects>{SUBJECT_LIST.pattern})\s*的?)?"
    r"(?:(?:这项|那项|这次|那次)?(?:调查|任务)(?:的)?[，, ]*)?"
    r"(?:进[度展](?:如何|怎样(?:了)?|怎么样(?:了)?|呢)?|(?:查|做)到(?:哪(?:一步|里|儿)?|什么)(?:了)?|"
    r"查(?:得)?(?:怎么样|完|好)了|怎么样了|有(?:什么)?进[展度](?:了|吗)?)[？?。！! ]*",
    re.I,
)
_HISTORY_TARGET = r"(?:上次|历史|之前|此前|先前|已完成|刚才(?:完成)?)的?(?:那份|这份|那次)?(?:调查|任务)?的?(?:结果|结论|答复)"
_HISTORY_REQUEST = re.compile(
    rf"(?:小寻[，, ]*)?(?:我想|想请你)?(?:请你?|麻烦你|能否|能不能|可以|帮我)?(?:再)?"
    rf"(?:(?:把|将){_HISTORY_TARGET}(?:再)?(?:给我看|发给我|告诉我|展示给我)|"
    rf"(?:给我看|让我看|展示|查看|看看|回看|重看|回顾|调出){_HISTORY_TARGET}|"
    rf"{_HISTORY_TARGET}[，, ]*(?:请|能否|能不能|可以)?(?:再)?(?:给我看|发给我|告诉我|展示给我))"
    r"(?:一下|一遍|看)?(?:吧|吗)?[？?。！! ]*"
)
_LATEST_RESULT_REQUEST = re.compile(
    r"(?:(?:刚才|刚刚)(?:这项调查)?(?:查到什么了?|有什么结论|结果如何)|"
    r"(?:请)?(?:查看|看看|给我看)(?:这次|这项)?(?:调查)?的?结果)[？?。！! ]*"
)
_RESULT_REFERENCE = re.compile(r"查到|查得|查完|查好|结果|结论|答复")
PAUSE = re.compile(r"暂停|先停一?下|先别查|等一等|先放一放")
RESUME = re.compile(r"继续|接着查|恢复调查")
CANCEL = re.compile(r"取消(?:这|任|调)|^(?:这项调查)?不查了[。！! ]*$|结束调查|撤销任务")


TOPIC_LABELS = {"merge": "草稿能否合并", "ready": "怎样转为可审阅"}
_TOPIC_SHORT_ANSWER = re.compile(
    r"(?:草稿(?:的)?)?(?:合并(?:规则|条件)?|(?:转为|改为|转成|标记为)?可审阅(?:状态)?)[。！!？? ]*"
)
QUESTION = re.compile(r"怎么|怎样|如何|能否|能不能|可否|可不可以|是否|什么|哪[个里项]|吗")
CLAUSE = re.compile(r"[,，、。；;？?！!]|以及|另外|还想问|(?<=合并)(?=怎么|怎样|如何)")

_DRAFT_SUBJECTS = {"GitHub", "GitLab"}
_DRAFT_WORD = re.compile(r"草稿|\bdraft\b", re.I)
_DRAFT_TOPIC_PROMPT = "你想核对草稿能否合并，还是怎么转为可审阅？"
_DRAFT_OPTION_INDEX = {"第一个": 0, "第一项": 0, "第一问": 0, "前者": 0,
                       "第二个": 1, "第二项": 1, "第二问": 1, "后者": 1}
_DRAFT_ASSIGNMENT = re.compile(
    r"^(?:小寻[，, ]*)?(?:(?:我想(?:请你|让你)?|请你?|麻烦你?|帮我|替我|先|现在|能否|能不能|可以|顺便)\s*)*"
    r"(?:查|核对|调查|对比|比较|对照|确认|核实|看看|研究)"
)
_BOTH_DRAFT_TOPICS = re.compile(
    r"(?:(?:这)?两[项个问]|(?:(?:这)?两[项个问])?都(?:想)?(?:问|查|核对|看|要|知道))"
)
_DRAFT_TOPIC_CHANGE = re.compile(
    r"^(?:我们)?(?:先)?(?:换(?:个|一个)话题|(?:说|聊)(?:点|些)?别的)(?=$|[，,。！!？? ]|吧)"
)
_DRAFT_SELECTION_CANCEL = re.compile(
    r"^(?:算了[，, ]*)?(?:(?:这次|这项|暂时|先)\s*)?(?:不(?:用|需要|要)|别)查(?:了|吧)?"
    r"(?=$|[，,。！! ]|吧)"
)
_DRAFT_QUESTION_ANSWER = re.compile(
    r"(?:草稿(?:的)?(?:拉取请求|合并请求)?)?\s*"
    r"(?:(?:能否|能不能|可否|可不可以|是否)合并|(?:能|可以)?合并吗|"
    r"(?:怎么|怎样|如何)(?:把草稿)?(?:转成|转为|改为|改成|标为|标记为|设为)可审阅(?:状态)?)"
)
_DRAFT_ANSWER_PREFIX = re.compile(r"^(?:我是说[，, ]*|(?:我)?(?:只|就|先)?(?:想)?(?:问|查|核对)[，, ]*)")


_PLAYBACK_MENTION = re.compile(r"先别说|别出声|安静|停播|别念|别说了")
_INVESTIGATION_TARGET = r"(?:(?:刚才|当前|手头|后台|原来|之前)的?)?(?:这项|那项|这次|那次)?(?:调查|任务|复核)"
_CONTROL_PREFIX = r"(?:(?:顺便|另外|然后|请你?|帮我|麻烦你|也|先|暂时|现在)\s*)*"
_CONTROL_ACTION = r"(?:暂停|停一下|别查|取消|继续|接着查|恢复)"
_MIXED_INVESTIGATION_CONTROL = re.compile(
    rf"{_CONTROL_PREFIX}(?:{_CONTROL_ACTION}{_INVESTIGATION_TARGET}"
    rf"|(?:把\s*)?{_INVESTIGATION_TARGET}{_CONTROL_PREFIX}{_CONTROL_ACTION}"
    rf"|{_INVESTIGATION_TARGET}{_CONTROL_PREFIX}(?:只查|只看|只留)\s*{SUBJECT_LIST.pattern})"
    r"(?:一下|一会儿|了)?(?:吧)?[！!]*",
    re.I,
)


# Decide whether work words describe the user's own experience or a request to act now.
# Leave ordinary task parsing, factual questions and existing control semantics to the caller.
_LISTEN = re.compile(r"陪我(?:聊|说)|听我(?:说|讲|吐槽|唠)|(?:只想|只是|就是想|就想|先|只)(?:跟你|和你)?(?:聊|说说|吐槽|唠)|只想有人听")
_DECLINE = re.compile(r"(?:别|不用|不必|不要|不需要)(?:你)?(?:再|现在)?(?:替我|帮我|代我|你去|去)(?:再)?(?:查|找|搜|看|比较|核对|研究)|(?:不用|不必|别)你(?:再)?(?:查|找|搜|看|核对)|(?:没(?:有)?(?:叫|让)你|不想让你|没说要你)(?:再|去|帮我|替我)*(?:查|找|搜|核对)")
_REQUEST = re.compile(r"(?:请(?:你)?|麻烦(?:你)?|帮我|替我|需要你|想让你|还是想请你|你能不能|你可以|你也)"
                      r"(?:再|现在|去|帮我|替我|给我|一下|顺便|一块儿|仔细)*"
                      r"(?:查|搜|核对|核实|比较|对比|对照|比一比|调查|看看|研究|确认)|"
                      r"^(?:小寻[，, ]*)?(?:现在|接下来|还是|然后|先)?(?:查一下|查一查|查查|核对一下|比较一下|对比一下|对照一下|调查一下|比一比|帮忙查)|"
                      r"^(?:比较|对比|对照|调查|核对|查)[吧。！!？? ]*$")
_ACCOUNT = re.compile(r"^(?:我(?:们)?(?:今天|刚刚|刚才|刚|昨天|昨晚|上午|下午|自己|已经|先前|之前|这几天|都|一直|忙着|折腾)|"
                      r"(?:刚刚|刚才|刚|今天|昨天|昨晚|上午|下午|这两天)(?:我|我们|自己|把))")
_ACTIVITY = re.compile(r"查|搜|看|翻|比|对照|核对|核实|研究|审阅|合并")
_KEEP_WORKING = re.compile(r"照常|照旧|照原样|按原(?:定)?(?:范围|计划|安排)|不(?:必|用|要)?(?:暂停|停|取消)|不用管手头")
_EXPLICIT_CONTROL = re.compile(r"(?:这项|那项|原来|刚才|手头|手上|之前).{0,12}(?:暂停|先别查|停一下|取消|改成|缩到|只查|只看)|"
                               r"^(?:请(?:你)?|帮我)?(?:暂停|取消|撤销|恢复|缩小)(?:刚才|之前|手头|原来|这|那|调查|任务)")


def listening_turn(text):
    clauses = re.split(r"[，,。；;！？!?]+",text)
    explicit_company = bool(_LISTEN.search(text))
    intent = None
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        if explicit_company and _KEEP_WORKING.search(clause):
            intent = intent or "listen"
        elif _EXPLICIT_CONTROL.search(clause):
            return False
        elif _DECLINE.search(clause):
            intent = "declined"
        elif _ACCOUNT.search(clause) and _ACTIVITY.search(clause) and not re.search(r"现在请|还是请|想请你|想让你",clause):
            intent = intent or "listen"
        elif _REQUEST.search(clause):
            intent = "request"
        elif _LISTEN.search(clause):
            intent = intent or "listen"
        elif intent != "declined" and QUESTION.search(clause) and (draft_topics(clause) or names(clause)):
            intent = "request"
    return intent in {"listen", "declined"}


def topic_labels(topics):
    return "、".join(label for key, label in TOPIC_LABELS.items() if key in topics)


def clarified_draft_topics(text):
    text = text.strip().rstrip("。！!？?").strip()
    if text in _DRAFT_OPTION_INDEX:
        return {tuple(TOPIC_LABELS)[_DRAFT_OPTION_INDEX[text]]}
    if _BOTH_DRAFT_TOPICS.fullmatch(text):
        return set(TOPIC_LABELS)
    clauses = [part.strip() for part in CLAUSE.split(text) if part.strip()]
    topics = set()
    for part in clauses:
        answer = _DRAFT_ANSWER_PREFIX.sub("", part, count=1)
        if not (_TOPIC_SHORT_ANSWER.fullmatch(answer) or _DRAFT_QUESTION_ANSWER.fullmatch(answer)):
            return set()
        topics.update(draft_topics(answer))
    return topics


def incomplete_draft_question(text, subjects):
    if not subjects or not set(subjects) <= _DRAFT_SUBJECTS:
        return False
    if not _DRAFT_WORD.search(text) or len(draft_topics(text)) != 1:
        return False
    return any(QUESTION.search(clause) and not draft_topics(clause) for clause in CLAUSE.split(text))


def names(text):
    return list(dict.fromkeys(next(k for k in DOMAINS if k.lower() == match.group().replace(" ", "").lower())
                              for match in SUBJECT.finditer(text)))


def scope_subjects(text):
    """None means no object directive. An empty list needs clarification."""
    for clause in re.split(r"[，,。；;！？!?]", text):
        for match in NARROW.finditer(clause):
            target = clause[match.end():].lstrip()
            before = clause[:match.start()]
            if match.group("change") and (NARROW.match(target) or QUESTION.search(before)):
                continue
            objects = SUBJECT_LIST.match(target)
            if objects:
                if re.match(r"\s*(?:或|还是|和|与|及|跟|、)", target[objects.end():]):
                    return []
                return names(objects.group())
            # A task can ask how to change a state or limit the question itself.
            if draft_topics(target) and (match.group("change") or QUESTION.search(target) or WORK.search(before)):
                continue
            if match[0] == "保留" and not re.fullmatch(_CONTROL_PREFIX, before.strip()):
                continue
            return []
    return None


def excluded_subjects(text):
    excluded = []
    for clause in re.split(r"[，,。；;！？!?]", text):
        for match in SKIP.finditer(clause):
            target = clause[match.end():].strip()
            objects = SUBJECT_LIST.match(target)
            if not objects and target in {"", "了", "吧", "了吧"}:
                before = clause[:match.start()].rstrip()
                objects = next((m for m in SUBJECT_LIST.finditer(before) if m.end() == len(before)), None)
            if objects:
                excluded.extend(names(objects.group()))
    return excluded


def queries(subjects, question):
    return [dict(subject=s, domain=DOMAINS[s], query=question[:500]) for s in subjects]


def output_limit(text, default):
    match = re.search(r"(?:最多|不超过|至多)\s*([一二两三四五1-5])\s*条", text)
    if not match:
        return default
    value = match[1].replace("两", "二")
    return min(default, int(value) if value.isdigit() else "一二三四五".index(value) + 1)


async def source_search(query, *, official_reads):
    if query["subject"] in {"A", "B", "C"}:
        samples = json.loads((ROOT / "backend/tests/fixtures/task_pilot/sources.json").read_text())
        return samples[query["subject"]]
    if not official_reads:
        return {"results": []}
    return await search_official_drafts(query)


class TaskConversation:
    def __init__(self, path, search=None):
        from functools import partial
        mode = os.environ.get("MERCY_XIAOXUN_OFFICIAL_READS", "on")
        if mode not in {"on", "off"}:
            raise ValueError("MERCY_XIAOXUN_OFFICIAL_READS must be on or off")
        self.official_reads = mode == "on"
        resolver = search or partial(source_search, official_reads=self.official_reads)
        self.pilot = TaskPilot(path, search=resolver, timeout=28)
        self.ledger = self.pilot.ledger
        self.ledger.recover()
        with self.ledger.tx() as db:
            db.execute("CREATE TABLE IF NOT EXISTS local_draft_questions (thread TEXT PRIMARY KEY, body TEXT NOT NULL)")

    def pending_question(self, thread):
        with self.ledger.tx() as db:
            row = db.execute("SELECT body FROM local_draft_questions WHERE thread=?", (thread,)).fetchone()
        return json.loads(row[0]) if row else None

    def save_question(self, thread, question):
        with self.ledger.tx() as db:
            if question is None:
                db.execute("DELETE FROM local_draft_questions WHERE thread=?", (thread,))
            else:
                db.execute("INSERT OR REPLACE INTO local_draft_questions VALUES (?,?)",
                           (thread, json.dumps(question, ensure_ascii=False)))

    def current(self, thread):
        with self.ledger.tx() as db:
            row = db.execute("SELECT task_id FROM pilot_tasks WHERE thread_id=? ORDER BY rowid DESC LIMIT 1",
                             (thread,)).fetchone()
        return self.ledger.snapshot(thread, row[0]) if row else None

    def result_request(self, text):
        if re.search(r"(?:结果|结论|答复)", text):
            for clause in re.split(r"[,，。;；]", text):
                revoke = re.search(r"(?:撤回|收回|撤销|取消)(?:(?!保留|继续|仍可).){0,20}(?:访问|查看|阅读)(?:的)?(?:权限?|许可)|(?:禁止|不再允许).{0,6}(?:访问|查看)", clause)
                if revoke and not re.search(r"不要|不用|不必|别|如果|能否|是否|怎么|如何|可以吗|[?？]", clause):
                    return "revoke"
        if _HISTORY_REQUEST.fullmatch(text):
            return "history"
        return None

    def access_reply(self, thread, action, command_id, style):
        completion = self.ledger.last_completion(thread)
        if not completion:
            return "这个会话还没有已完成的调查结果。", None
        if action == "revoke":
            self.ledger.revoke_result(thread, completion, command_id)
            return "这份结果的查看权限已经撤回。", None
        ident = completion["task_id"]
        try:
            view = self.ledger.history(thread, ident)
        except PilotError as exc:
            if exc.code == "result_access_revoked":
                return "这份结果的查看权限已经撤回。", None
            if exc.code == "historical_result_unavailable":
                return "这份历史结果目前无法核实。", None
            raise
        if view["revision"] != completion["revision"]:
            return "历史结果刚有变化，请再确认要看哪一份。", None
        return self.render_result(view["result"], view["max_items"], style), view

    def latest_result_requested(self, text, task):
        return (task and task["state"] in {"completed", "cancelled"}
                and _LATEST_RESULT_REQUEST.fullmatch(text))

    def command_receipt(self, thread, command_id):
        with self.ledger.tx() as db:
            row = db.execute("SELECT response FROM pilot_commands WHERE thread_id=? AND command_id=?",
                             (thread, command_id)).fetchone()
        return json.loads(row[0])["command_receipt"] if row else None

    def new_delivery(self, thread, command_id, lease):
        """Only a completion derived from this turn's accepted command may supply new facts."""
        command = self.command_receipt(thread, command_id)
        if (not command or command["type"] not in {"create", "amend", "resume"}
                or token(command) != lease):
            return None
        current = self.current(thread)
        if not current or token(current) != lease or current["state"] != "completed":
            return None
        completion = self.ledger.last_completion(thread, lease["task_id"])
        if not completion or token(completion) != lease or completion["seq"] <= command["seq"]:
            return None
        try:
            view = self.ledger.present(thread, lease["task_id"])
        except PilotError as exc:
            if exc.code == "result_access_revoked":
                return None
            raise
        if (token(view) != lease or not view["result"]
                or view["result"]["result_hash"] != completion["data"]["result_hash"]):
            return None
        return view, current["spec"]["max_items"], completion["event_id"]

    def corrected_delivery(self, thread, task, command_id):
        if not task:
            return None
        ident = task["task_id"]
        current = self.current(thread)
        if not current or current["task_id"] != ident or current["state"] != "completed":
            return None
        if not any(review["id"] == command_id and review["status"] == "changed"
                   for review in current.get("source_reviews", [])):
            return None
        for event in self.ledger.events(thread, ident, after=task["seq"]):
            data = event["data"]
            if (event["type"] == "source_review_finished" and token(event) == token(current)
                    and data["id"] == command_id and data["status"] == "changed"):
                return {**token(current), "result_hash": data["result_hash"]}
        return None

    def status(self, task):
        """Describe execution state without reading stored evidence."""
        state = task["state"]
        if state == "cancelled":
            ops = [op for op in task["operations"].values() if op["lease"]["revision"] == task["revision"]]
            known = sum(op["status"] == "observed" and not op.get("observation", {}).get("error") for op in ops)
            detail = f"这版已派出 {len(ops)} 项读取，{known} 项已取得响应，{len(ops)-known} 项响应仍未知。" if ops else "这版没有派出读取。"
            return "这项调查已经取消，不会再派新读取。" + detail
        return {"blocked": "这次取证没有完成，我手上还没有能交给你的结论。",
                "paused": "这项调查已暂停，范围还留着。", "waiting_resume": "上次中断了，我还没续查。",
                "completed": "这项调查已经结束，当前没有正在执行的查询。",
                "queued": "已经记下范围，正在等待查询。"
                }.get(state, "查询还在进行，我还没有核实完。")

    def report(self, thread, ident, style="", *, historical=False):
        try:
            view = self.ledger.history(thread, ident) if historical else self.ledger.present(thread, ident)
        except PilotError as exc:
            if exc.code == "result_access_revoked":
                return "这份结果的查看权限已经撤回。"
            if exc.code == "historical_result_unavailable":
                return "这份历史结果目前无法核实。"
            raise
        rows = view["result"]
        task = self.ledger.snapshot(thread, ident)
        if not rows:
            return self.status(task)
        if not historical and token(task) != token(view):
            return "范围刚有变化，我还没有这版的结论。"
        limit = view["max_items"] if historical else task["spec"]["max_items"]
        return self.render_result(rows, limit, style)

    def render_result(self, rows, limit, style=""):
        parts = []
        by_subject = {}
        multiple_sites = len(rows["claims"]) > 1 and "question_validation" in rows
        # present() already checked the current lease, result hash and acceptance.
        answers = rows["question_validation"]["questions"] if "question_validation" in rows else assess_evidence(rows)
        withdrawn = {(r["subject"], r["question"]): r for r in rows.get("withdrawals", [])}
        for answer in answers:
            question = "草稿能否合并" if answer["question"] == "merge" else "怎样转为可审阅"
            entry = by_subject.setdefault(answer["subject"], [])
            answer_text = answer["text"]
            if multiple_sites and not answer_text.startswith(answer["subject"]):
                answer_text = f'{answer["subject"]}：{answer_text}'
            withdrawal = withdrawn.get((answer["subject"], answer["question"]))
            if withdrawal and withdrawal.get("reason") == CONTEXT_CHANGED:
                prefix = f'{answer["subject"]} 的「{question}」，原出处附近的内容有变，需要重新核实。'
                if not withdrawal.get("before_publication"):
                    prefix += "之前那条回答我收回。"
                entry.append(prefix)
            elif withdrawal and withdrawal.get("before_publication"):
                entry.append(f'{answer["subject"]} 的「{question}」，提交前复核时发现官网段落有变，目前还不能确认。')
            elif withdrawal:
                entry.append(f'{answer["subject"]} 的「{question}」，原先引用的段落变了。之前那条回答我收回，目前还不能确认。')
            elif not answer["url"]:
                entry.append(f'{answer["subject"]} 的「{question}」还没找到能核实的段落。')
            elif style == "先讲依据":
                entry.append(f'官网写的是「{answer["quote"]}」。{answer_text}\n{answer["url"]}')
            elif style == "详细":
                entry.append(f'{answer_text} 原文是「{answer["quote"]}」。\n{answer["url"]}')
            else:
                entry.append(answer_text + "\n" + answer["url"])
        for claim in rows["claims"]:
            if claim["subject"] in {"A", "B", "C"}:
                refs = [e for e in rows["evidence"] if e["evidence_id"] in claim["evidence_refs"]]
                excerpt = refs[0]["excerpt"] if refs else "没有匹配摘录。"
                parts.append(f"{claim['subject']}（本地固定材料）：{excerpt}")

        answers = [answer for group in by_subject.values() for answer in group]
        if "question_validation" in rows and len(answers) > limit:
            # One item per site keeps its answer and outstanding questions together.
            answers = ["\n".join(group) for group in by_subject.values()]
        return "\n\n".join((answers + parts)[:limit]) or "现有材料回答不了这次的问题。"

    async def recheck(self, thread, task, request_id, style):
        if not self.official_reads:
            return "这次关闭了官网读取，我没法重新核对。"
        if not task:
            return "这次对话还没有可复核的官网依据。"
        ident = task["task_id"]
        status, questions = self.ledger.begin_source_review(thread, ident, request_id)
        if status != "started":
            return {"already_requested":"这次核对已经登记了。",
                    "budget":"这项调查的读取额度已用完，这次没有重查。",
                    "ineligible":"这项调查目前没有已核实、可重新检查的官网段落。"}[status]

        async def examine():
            def active():
                return self.ledger.review_is_active(thread, ident, request_id)
            try:
                observations = await asyncio.wait_for(
                    recheck_draft_pages(questions, self.pilot.slots, active), self.pilot.timeout)
            except asyncio.TimeoutError:
                observations = []
            return self.ledger.finish_source_review(thread, ident, request_id, observations)

        key = ("source_review", thread, request_id)
        job = self.pilot.jobs[key] = asyncio.create_task(examine())
        def finished(done):
            self.pilot.jobs.pop(key, None)
            if not done.cancelled():
                done.exception()
        job.add_done_callback(finished)
        try:
            outcome = await asyncio.shield(job)
        except asyncio.CancelledError:
            if job.cancelled() and not asyncio.current_task().cancelling():
                return "这次复核已经停止。"
            raise
        if outcome == "stale":
            return "调查已经有了新的安排。刚才那次复核没有改动当前结论。"
        if outcome == "inconclusive":
            return "这次没能核实所有原段，之前的结论先保留；我还不能确认官网有没有变化。"
        if outcome == "unchanged":
            return "刚核对过，原先引用的官网段落还在。"
        return self.report(thread, ident, style)

    async def handle(self, thread, text, event_id, style="", previous_subjects=()):
        """Return text and an optional current-lease job for the SSE presenter."""
        abandon_selection = _DRAFT_SELECTION_CANCEL.match(text.strip())
        if abandon_selection or _DRAFT_TOPIC_CHANGE.match(text.strip()):
            active_selection = self.pending_question(thread)
            if active_selection and not active_selection["topics"]:
                self.save_question(thread, None)
                return ("那这次先不查了。" if abandon_selection else None), None
        if listening_turn(text):
            return None, None
        task = self.current(thread)
        current = [q["subject"] for q in task["spec"]["queries"]] if task else []
        named = names(text)
        if (not named or set(named) == set(current)) and re.match(
                r"^\s*(?:小寻[，, ]*)?(?:请你?|帮我)?(?:再|重新|再次)(?:帮我)?(?:核对|复核|查证|核实).{0,20}(?:官网|官方|依据|出处)", text):
            return await self.recheck(thread, task, event_id, style), None
        source_text = text
        # Keep the original utterance in the command and evidence query. Source modifiers
        # constrain reads and must not supply an object for a scope amendment.
        text, official_only = OFFICIAL_ONLY.subn(" ", text)
        mentioned = names(text)
        new_request = bool(_REQUEST.search(text))
        # Previous subjects only come from the immediately preceding question about comparison topics.
        if (not mentioned and previous_subjects and draft_topics(text)
                and (new_request or QUESTION.search(text) or _TOPIC_SHORT_ANSWER.fullmatch(text.strip()))):
            mentioned = list(previous_subjects)
        keep = scope_subjects(text)
        excluded = excluded_subjects(text)
        options = {}
        clarified = False
        pending = self.pending_question(thread)
        base = token(task) if task else None
        if pending and pending["base"] != base:
            self.save_question(thread, None)
            pending = None
        if pending:
            explicit_cancel = CANCEL.search(text) or re.fullmatch(
                r"(?:算了|取消|不查了|不用查了|不需要查了|别查了)[吧。！! ]*", text)
            discard = re.search(r"(?:第[二2]个?|另一个|后[面一]|剩下).{0,8}(?:不用|不要|不查|跳过|算了)", text)
            new_scope = keep
            if new_scope is None and excluded:
                new_scope = [subject for subject in pending["subjects"] if subject not in excluded]
            if explicit_cancel:
                self.save_question(thread, None)
                return "那这次先不查了。", None
            if new_scope is not None and (not new_scope or not set(new_scope) <= set(pending["subjects"])):
                return "你想留下哪一项？现在的范围是" + "、".join(pending["subjects"]) + "。", None
            new_assignment = bool(mentioned and WORK.search(text) and not new_scope)
            waiting_for_topics = not pending["topics"]
            if waiting_for_topics:
                answer_text = text.strip()
                subject = SUBJECT_LIST.match(answer_text)
                if subject:
                    answer_text = answer_text[subject.end():].lstrip().removeprefix("的").lstrip()
                supplied = clarified_draft_topics(answer_text)
                if subject and set(mentioned) != set(pending["subjects"]):
                    new_assignment = bool(supplied or _DRAFT_ASSIGNMENT.match(text.strip()))
                    supplied = set()
                else:
                    new_assignment = new_assignment and bool(_DRAFT_ASSIGNMENT.match(text.strip())) and not supplied
            else:
                supplied = draft_topics(text)
            additional = supplied - set(pending["topics"])
            only_topics = supplied and re.search(r"(?:只|仅)(?:问|查|核对|看|要)", text)
            if new_scope:
                pending["subjects"] = new_scope
                pending["scope_text"] = source_text
                pending["limit"] = output_limit(text, pending.get("limit", output_limit(pending["original"], 5)))
                self.save_question(thread, pending)
                if not (discard or only_topics or additional):
                    if waiting_for_topics:
                        return f"那就只看{'、'.join(new_scope)}。{_DRAFT_TOPIC_PROMPT}", None
                    return f"那就只看{'、'.join(new_scope)}。{topic_labels(pending['topics'])}这项留着，另一项想问什么？", None
            if waiting_for_topics and discard and not supplied:
                return _DRAFT_TOPIC_PROMPT, None
            if new_assignment and not only_topics:
                self.save_question(thread, None)
            elif discard or only_topics or additional:
                topics = set(supplied if only_topics else pending["topics"])
                if not discard:
                    topics.update(additional)
                mentioned = new_scope or pending["subjects"]
                text = "核对" + "、".join(mentioned) + "的" + topic_labels(topics)
                keep = None
                excluded = []
                clarified = True
            elif re.search(r"第二[个项问]|另一[个项问]", text) and not mentioned:
                if waiting_for_topics:
                    return _DRAFT_TOPIC_PROMPT, None
                return f"已经听清的是{topic_labels(pending['topics'])}。另一项具体想核对什么？", None
        incomplete = not clarified and incomplete_draft_question(text, mentioned)
        if incomplete and (not task or task["state"] not in {"queued", "running", "validating", "paused", "waiting_resume"}):
            topics = sorted(draft_topics(text))
            self.save_question(thread, dict(subjects=mentioned, topics=topics, original=source_text, base=base))
            return f"我听清了，要查{'、'.join(mentioned)}的{topic_labels(topics)}。另一项我没听清，想核对什么？", None
        if _PLAYBACK_MENTION.search(text):
            # Playback belongs to the chat layer. The task keywords below require
            # a direct command naming the investigation in a mixed utterance.
            commands = tuple(dict.fromkeys(
                clause for raw in re.split(r"[，,。；;\n]+", text)
                if (clause := raw.strip()) and _MIXED_INVESTIGATION_CONTROL.fullmatch(clause)
                and (PAUSE.search(clause) or CANCEL.search(clause) or RESUME.search(clause) or NARROW.search(clause))
            ))
            if not commands:
                return None, None
            if len(commands) > 1:
                return "你想对这项调查执行哪一个操作？", None
            text, = commands
            mentioned = names(text)
            keep = scope_subjects(text)
            excluded = excluded_subjects(text)
        stop_review = task and any(r["status"] == "pending" for r in task.get("source_reviews", [])) and re.search(
            r"取消.{0,8}(?:复核|核对)|(?:不用|不要|停止).{0,5}(?:复核|核对)", text)
        if CANCEL.search(text) or stop_review:
            action = "cancel"
        elif PAUSE.search(text) and not (WORK.search(text) and len(mentioned) >= 2):
            action = "pause"
        elif RESUME.search(text) and keep is None:
            action = "resume"
        elif task and (keep is not None or excluded):
            if keep is None:
                keep = [subject for subject in current if subject not in excluded]
            if not keep or not set(keep + excluded) <= set(current) or set(keep) & set(excluded):
                return "你想留下哪一项？现在的范围是" + "、".join(current) + "。", None
            action = "amend"
            spec = dict(task["spec"])
            spec["queries"] = [q for q in spec["queries"] if q["subject"] in keep]
            spec["max_items"] = output_limit(text, spec["max_items"])
            if len(keep) > spec["max_items"]:
                return "按这个条数上限，放不下每个对象的一条摘录。你想先看哪一项？", None
            if is_draft_scope(spec["queries"]):
                spec["acceptance_kind"] = DRAFT_ACCEPTANCE
            options["spec"] = TaskSpec.model_validate(spec)
        elif progress := _PROGRESS_REQUEST.fullmatch(text):
            if not task:
                return "这个会话还没有调查。你想先查哪两项？", None
            if progress["subjects"] and not set(names(progress["subjects"])).issubset(current):
                return "手头这项调查不包含你刚提到的对象。", None
            return self.status(task), None
        elif _RESULT_REFERENCE.search(text) and not mentioned and not new_request:
            return None, None
        elif WORK.search(text) or (mentioned and draft_topics(text) and QUESTION.search(text)) or (len(mentioned) >= 2 and (not task or previous_subjects)):
            if not mentioned and not new_request:
                return None, None
            missing_draft_topics = bool(mentioned and set(mentioned) <= _DRAFT_SUBJECTS
                                        and _DRAFT_WORD.search(text) and not draft_topics(text))
            if missing_draft_topics and not _DRAFT_ASSIGNMENT.match(text.strip()):
                return None, None
            pair_requested = re.search(r"两家|两站|两者|两个(?:对象|平台)|另一家", text)
            if not mentioned or len(mentioned) == 1 and (pair_requested or
                    not missing_draft_topics and re.search(r"比较|对比|对照", text) and not draft_topics(text)):
                return "你想比较哪两项？我可以核对 GitHub 和 GitLab 的草稿合并、转审阅规则，也能读 A、B 的本地语音样本。", None
            if any(s in {"GitHub","GitLab"} for s in mentioned) and not re.search(r"草稿|draft|审阅|合并", text, re.I):
                return "你想比较哪一点？我能查的是草稿能否合并，以及怎样转为可审阅。", None
            if task and task["state"] in {"queued", "running", "validating", "paused", "waiting_resume"}:
                return "手头还有一项调查。你想调整它的范围，还是先取消它再开新题？", None
            if missing_draft_topics:
                self.save_question(thread, dict(subjects=mentioned, topics=[], original=source_text, base=base))
                return _DRAFT_TOPIC_PROMPT, None
            action = "create"
            limit = task["spec"]["max_items"] if task and set(mentioned).intersection(current) else 5
            if clarified:
                limit = min(limit, pending.get("limit", output_limit(pending["original"], 5)))
            limit = output_limit(source_text, limit)
            if len(mentioned) > limit:
                return "这个上限放不下每个对象的一条摘录。你想先看哪一项？", None
            goal = source_text[:1000]
            if clarified:
                statements = [pending["original"][:600]]
                if pending.get("scope_text") and pending["scope_text"] != source_text:
                    statements.append(pending["scope_text"][:170])
                statements.append(source_text[:200])
                goal = "\n".join(statements)
            requested_queries = queries(mentioned, text if clarified else source_text)
            spec = dict(goal=goal, queries=requested_queries, max_items=limit)
            if is_draft_scope(requested_queries):
                spec["acceptance_kind"] = DRAFT_ACCEPTANCE
            options["spec"] = TaskSpec.model_validate(spec)
        elif official_only:
            if pending:
                if not pending["topics"]:
                    return "只看官网。" + _DRAFT_TOPIC_PROMPT, None
                return f"只看官网。{topic_labels(pending['topics'])}这项留着，另一项想问什么？", None
            if task and not is_draft_scope(task["spec"]["queries"]):
                return "这项调查用的是本地材料。你想核对哪一家的官网？", None
            if current:
                return "这项调查的对象仍是" + "、".join(current) + "。来源限于官网，不登录。", None
            return "可以，只用官网资料，不登录。你想查哪一项？", None
        else:
            return None, None
        if action != "create":
            if not task:
                return "这个会话还没有可以调整的调查。", None
            if action == "resume" and task["state"] not in {"paused", "waiting_resume"}:
                return self.status(task), None
            options.update(task_id=task["task_id"], expected_revision=task["revision"],
                           expected_control_version=task["control_version"])
        cmd = TaskCommand(command_id=event_id, action=action, **options)
        receipt = await self.pilot.submit(thread, cmd, source_text)
        if clarified:
            self.save_question(thread, None)
        ident = receipt["task_id"]
        task = self.ledger.snapshot(thread, ident)
        if action in {"cancel", "pause"}:
            stopped = False
            for review in task.get("source_reviews", []):
                key = ("source_review", thread, review["id"])
                if review["status"] == "cancelled" and key in self.pilot.jobs:
                    self.pilot.jobs[key].cancel()
                    stopped = True
            if stopped:
                return "这次官网复核停了，此前的结果还留着。已派出读取的远端响应尚未确认。", None
            if task["state"] == "completed":
                return "这项调查已经结束，当前没有正在执行的查询。", None
            return self.status(task), None
        scope = "、".join(q["subject"] for q in task["spec"]["queries"])
        if action == "resume":
            lead = f"好，我接着查{scope}。"
        elif any(q["subject"] in {"GitHub", "GitLab"} for q in task["spec"]["queries"]):
            topics = draft_topics(task["spec"]["queries"][0]["query"])
            lead = f"我去看 {scope} 的官方说明，核对{topic_labels(topics) or '草稿规则'}。"
        else:
            lead = f"那就先看 {scope} 的摘录。" if action == "amend" else f"我来看看 {scope} 的本地材料里怎么说。"
        if not self.official_reads and any(q["subject"] in {"GitHub", "GitLab"} for q in task["spec"]["queries"]):
            lead = "范围是 " + scope + "。这个实例关闭了官网查询，本轮不会读取官方段落。"
        lease = token(task)
        return lead, (lease, self.pilot.jobs.get(canonical(lease)))
