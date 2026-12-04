"""Interpret explicit continuity requests for the isolated single-profile chat."""
import re
from datetime import datetime, timedelta

from core.xiaoxun_input import addressed_text, interpret
from core.xiaoxun_continuity import ContinuityStore
from core.xiaoxun_attachment_cue import deadline, is_control, thread_scope

SCOPE = "local-demo:xiaoxun"


PROJECT_PREFIX = SCOPE + ":project:"
CHOICE = "choice:"
_FIELDS = r"配色|颜色|字体|字号|语气|风格|称谓|标题格式"
_PROJECT = re.compile(r"(?:^|[，,。；;：:\s])(?:(?:我正在做|我在做|我正在负责|我负责|我想知道|我想确认|我想问一下|我想问|我想了解|能说说|请问一下|请问|帮我看看|请记住|关于|对于|回到|切到|说到|聊聊|在|给)[，,：: ]*)*[「《【]?(?P<name>[\w·-]{1,24}?)[」》】]?项目")
_GENERIC = {"这","那","该","哪个","什么","其他","每个","两个","其他的","别的","另一个","几个"}


_GENERAL_RECALL = re.compile(r"(?:我(?:个人)?的(?:回答)?偏好(?:是(?:什么|哪些)|有(?:哪些|什么)|呢)|"
    r"我(?:有|还记着我有)(?:什么|哪些)偏好|我(?:习惯|喜欢)什么|"
    r"(?:记得|记着|记住了|记下了|说说|列出|查查|查看|回顾).{0,8}我(?:个人)?的?(?:哪些|什么)?(?:回答)?偏好|"
    r"你(?:是)?(?:怎么知道|从哪(?:里)?记得).{0,8}(?:我|这项|那项))")


_AGREEMENT_PARTIES = r"(?:我们(?:俩)?|咱们(?:俩)?|(?:我(?:和|跟)(?:你|小寻)|(?:你|小寻)(?:和|跟)我)(?:俩)?)"
_RECALL_TIME = r"(?:上次|上回|之前)"
_DIRECT_ADDRESS = r"(?:小寻[，,、\s]*)?"
_RECALL_PREFACE = (
    r"(?:(?:那(?:么)?|请问(?:一下)?|提醒我(?:一下)?|帮我看(?:看|一下)|(?:麻烦|请)(?:你)?(?:告诉我|帮我回想一下))"
    r"[，,、\s]*)*"
)
_OPEN_QUALIFIER = r"(?:(?:尚?未完成|(?:还)?没(?:有)?(?:做完|办完|完成|做|办))的?)?"
_COMMITMENT_RECALL = re.compile(
    # Match the whole addressed question so third-party speech cannot read the ledger.
    rf"{_DIRECT_ADDRESS}{_RECALL_PREFACE}(?:"
    r"(?:(?:你)?(?:还)?记得[，,\s]*)?"
    rf"(?:{_AGREEMENT_PARTIES}(?:{_RECALL_TIME})?|{_RECALL_TIME}(?:{_AGREEMENT_PARTIES})?)"
    r"约(?:好|定)?了?(?:什么(?:事(?:情)?)?|哪(?:件|些)事(?:情)?)|"
    rf"(?:{_RECALL_TIME})?约好的事(?:情)?还有哪些|"
    rf"(?:{_RECALL_TIME})?(?:我(?:们)?|你|咱们)?(?:还有|留下|记着|记得)"
    rf"(?:什么|哪些|哪件|几件){_OPEN_QUALIFIER}(?:待办|约定|未(?:做|完)|要做的事)|"
    rf"(?:{_RECALL_TIME})?(?:待办|约定)(?:有(?:什么|哪些)|是什么|还有哪些)|"
    rf"(?:你还)?记得(?:我们)?(?:{_RECALL_TIME}|约好)?的?那件事|"
    r"(?:你还欠我|我还欠你|我们还欠)(?:什么|哪件(?:事)?)|接着上次的?(?:待办|约定)"
    r")[吗呢呀啊]?[？?。！!\s]*"
)

_COMMITMENT_TARGET = (
    r"(?:(?:刚才|之前)的?)?(?:(?:(?:这|那|上)(?:一)?(?:条|个|件|项))?(?:待办|约定|提醒)|"
    r"(?:这|那)(?:一)?件事(?:情)?)"
)
_COMPLETED = r"(?:办完|做完|完成)"
_ACTION_PREFACE = rf"{_DIRECT_ADDRESS}(?:(?:请|麻烦)(?:你)?)?(?:帮我)?"
_COMMITMENT_COMPLETE = re.compile(
    rf"{_ACTION_PREFACE}(?:{_COMMITMENT_TARGET}[，,\s]*(?:我)?(?:已经|已)?{_COMPLETED}了?|"
    rf"(?:我)?(?:已经|已)?把{_COMMITMENT_TARGET}{_COMPLETED}了?|"
    rf"把{_COMMITMENT_TARGET}(?:标记为|记作|记成|记为)(?:已经|已)?{_COMPLETED})"
    r"[。！!\s]*"
)
_COMMITMENT_CANCEL = re.compile(
    rf"{_ACTION_PREFACE}(?:(?:取消|撤掉){_COMMITMENT_TARGET}|"
    rf"(?:把)?{_COMMITMENT_TARGET}[，,\s]*(?:取消|撤掉))(?:了|吧)?[。！!\s]*"
)


def has_named_project(name):
    if re.match(r"^(?:我|你|您|他|她|大家|有人|听说|据说|今天|昨天|如果|请|也许|最近|目前|朋友|同事|正在|打算|准备)",name):
        return False
    return name not in _GENERIC and not re.search(
        r"(?:这个|那个|哪个|某个|几个|每个|各个|其余|别家|当前|上一个|下一个|前一个|后一个|之前|之前的|自己的|客户的|另一个|另外的|的)$", name)


def referred_project(text, previous_messages):
    named = project_name(text)
    if named or text.count("项目") > 1 or not re.search(r"这个项目|该项目|这家客户|這個項目", text):
        return named
    if len(previous_messages) == 2 and previous_messages[0]["role"] == "user" and previous_messages[1]["role"] == "assistant":
        return project_name(previous_messages[0]["text"])
    return None


def project_name(text):
    # The name may precede 项目 or follow it in an explicit label.
    # A sentence naming several projects cannot select one silently.
    if text.count("项目") > 1:
        return None
    names = {m["name"] for m in _PROJECT.finditer(text) if has_named_project(m["name"])}
    prefix = re.search(r"(?:^|[，,。；;\s])项目(?:[：:「《【]([\w·-]{1,24})[」》】]?|([\w·-]{1,18}?)(?=的客户|的要求|[，,：:。 ]))", text)
    if prefix and has_named_project(prefix[1] or prefix[2]):
        names.add(prefix[1] or prefix[2])
    return next(iter(names)) if len(names) == 1 else None


def field_name(text):
    match = re.search(_FIELDS, text)
    return ("配色" if match[0] == "颜色" else match[0]) if match else None


# Bind the preference holder and the requested facet in the same phrase.
_PERSONAL_CHOICE = re.compile(
    rf"我(?:个人)?(?:以前|之前|平时|通常|比较|最|更)?(?:喜欢|偏好|偏爱|习惯用|常用)(?:用|的|是)*"
    rf"(?:什么样的?|什么|哪(?:一)?(?:种|个|款|些)(?:的)?)?(?P<liked>{_FIELDS})"
    rf"|我(?:个人)?的(?P<owned>{_FIELDS})(?:方面|上)?的?(?:偏好|喜好|偏爱|习惯)"
    rf"|我的(?:个人)?(?:偏好|喜好)的?(?P<preferred>{_FIELDS})"
)


def personal_choice_field(text):
    match = _PERSONAL_CHOICE.search(text)
    return field_name(match[match.lastgroup]) if match else None


def choice_value(text):
    # Only explicit preference / requirement / current-turn declarations introduce a value.
    match = re.search(r"(?:我(?:个人)?(?:的)?(?:偏好|喜欢)|客户(?:方)?要求|(?:这个)?项目要求|这次|本次|这轮)"
                      r"(?:的)?(?:在(?:这个|这份)?[^，。；]{1,12}时)?"
                      rf"(?:{_FIELDS})?(?:方面)?(?:是|为|用|采用|选|要|偏好|喜欢|设为|改用|改成)*"
                      r"[「“]?([^，,。；;！!？?：:」”\s]{1,32})", text)
    if not match:
        return None
    value = match[1].removesuffix("吧")
    # A project or one-turn instruction can introduce its facet before the declaration.
    # A personal liking takes its facet from the liking itself, not an unrelated clause.
    facet_source = match[0] if match[0].startswith("我") else text
    field = field_name(facet_source) or ("配色" if value.endswith("色") else None)
    return (field, value) if field and value else None


class MemoryTurns:
    def __init__(self, path, now=None, *, new_profile=True):
        self.now = now or (lambda: datetime.now().astimezone())
        self.store = ContinuityStore(path, new_profile=new_profile)

    def context(self):
        return self.store.context(SCOPE)

    def choices(self, project=None):
        # A project may override one facet, never the user's entire profile.
        result = {}
        for owner in ([SCOPE, PROJECT_PREFIX+project] if project else [SCOPE]):
            for row in self.store.context(owner)["preferences"]:
                if row["key"].startswith(CHOICE):
                    result[row["key"][len(CHOICE):]] = row
        return result

    def projection(self, project):
        return [{"范围": ("个人" if r["scope"] == SCOPE else "项目 "+project),
                 "事项": key, "值": r["value"]} for key,r in self.choices(project).items()]

    def local_projection(self, text, project, *, records=None):
        records = self.projection(project) if records is None else records
        if re.search(r"这次|本次|这轮", text):
            override = choice_value(text)
            if override and not re.search(r"不是|并非|如果|假如", text):
                key, value = override
                records = [row for row in records if row["事项"] != key]
                records.append({"范围":"本次", "事项":key, "值":value})
        return records

    def choice_turn(self, text, project, save):
        owner = PROJECT_PREFIX+project if project else SCOPE
        personal = self.choices()
        project_request = "项目" in text or "客户" in text
        forget = re.search(r"(?:忘[掉记]|撤回|删除)(?:把)?[「“]?([^，,。；;」”]{1,30}?)[」”]?(?:当作|当成|当|作为)(?:我(?:个人)?的?)偏好", text)
        if forget:
            target = forget[1]
            found = [(key,row) for key,row in personal.items() if row["value"] == target]
            if len(found) == 1:
                key,_ = found[0]
                save("preference", CHOICE+key, "forget")
                return "已撤回我的记录里对你个人偏好的这条归类，项目要求和待办各自保留。"
            return "我的记录里没有这项个人偏好。现有项目要求和待办会各自保留。"
        question = ("？" in text or "?" in text or bool(re.search(r"什么|哪[一条种个些]|怎么知道|从哪记|[吗呢][。！!\s]*$", text)))
        field = field_name(text)
        if question:
            if re.search(r"这次|本次|这轮",text) and choice_value(text):
                return None
            if project_request and re.search(r"要求|偏好|配色|颜色|字体|字号|语气|风格",text):
                if not project:
                    return "你想问哪个项目的客户要求？"
                rows = [r for r in self.store.context(owner)["preferences"] if r["key"].startswith(CHOICE)
                        and (not field or r["key"] == CHOICE+field)]
                return "；".join(f"你说过「{r['source_text']}」" for r in rows) or f"我还没有记下{project}项目的这项要求。"
            field = personal_choice_field(text)
            if field:
                row = personal.get(field)
                return f"你说过「{row['source_text']}」。" if row else f"我还没有记下你的个人{field}偏好。"
            return None
        value = choice_value(text)
        if re.search(r"不是|不要把|并非|如果|假如|据说|别人说|他说|她说", text):
            return None
        if not value and project_request and re.search(r"简[短洁]|详细|先[说讲](?:结论|依据)",text):
            if not project:
                return "这是哪个项目的回答方式？"
            matched = re.search(r"简[短洁]|详细|先[说讲](?:结论|依据)",text)[0]
            value = ("回答方式",matched)
        if not value:
            # Avoid allowing a project declaration to fall through into the legacy personal name/format setters.
            if project_request and re.search(r"客户要求|客户希望",text):
                return "你想为哪个项目记下哪项具体要求？" if not project else f"你希望给{project}项目记下哪项具体要求？"
            return None
        if not project_request and not re.match(r"^(?:(?:请|帮我)?记(?:下|住)[，,：: ]*)?我",text) and not re.match(r"^(?:这次|本次|这轮)",text):
            return None
        key, content = value
        if re.search(r"这次|本次|这轮|仅限本次|只限这次",text):
            if project_request and not project:
                return "这次是哪个项目？"
            return f"这次{project+'项目' if project else ''}用{content}。长期要求照原记录。"
        if project_request and not project:
            return "这是哪个项目的要求？"
        save("preference", CHOICE+key, "set", content, owner=owner)
        return f"记下了，{project+'项目的客户要求' if project else '你的个人偏好'}是{content}。"

    @staticmethod
    def needs_memory(text):
        # Controls such as canceling the current investigation remain owned by TaskLedger.
        return bool(_COMMITMENT_RECALL.fullmatch(text) or _COMMITMENT_COMPLETE.fullmatch(text)
                    or _COMMITMENT_CANCEL.fullmatch(text) or re.search(r"偏好|我的?习惯|我(?:个人)?喜欢|称呼|叫我|叫(?:什么|名字)|名字|记[下住得]|忘[掉记]|别记|不要记|"
                              r"待办|约定|提醒|上次约|还欠|还有什么|那件事|未完成|接着上次|明天.*(?:继续|接着)|"
                              r"(?:和|跟)上次一样|照旧|沿用|按.{0,12}(?:习惯|偏好|约定|要求|配色|限制)|上次.{0,10}(?:客户|要求|偏好)|客户(?:方)?要求|客户希望|"
                              r"(?:以前|之前|上回|上次).{0,14}(?:说过|提过|聊过|说的|提的|答应|约定|叫|偏好|告诉|是什么)|"
                              r"回答方式|以后.{0,9}(?:简[短洁]|详细|结论|依据)",text))

    def retry_source(self, thread, text, ident, project):
        scopes = [SCOPE, thread_scope(thread)]
        if project:
            scopes.append(PROJECT_PREFIX+project)
        rows = self.store.source_status(scopes, ident)
        if not rows:
            return "现在没有查到这次写入的回执。我没有重复登记。"
        if len(rows) != 1:
            return "这个编号关联了多条记录，暂时无法唯一确认。我没有重复登记。"
        row = rows[0]
        if row["state"] == "forgotten":
            return "已核对当前记录，这一项已经撤回。"
        if row["source_id"] != ident or row["state"] != "active":
            return "原请求已有后续更新，我会沿用现行记录。"
        return "已从原记录核对，这条待办已经保存。" if row["kind"] == "commitment" else "已从原记录核对，这项要求已经保存。"

    def handle(self, text, command_id, *, thread=None, project=None):
        text = interpret(text).controls
        if not text:
            return None
        ctx = self.context()
        preferences = {p["key"]: p for p in ctx["preferences"]}
        open_items = ctx["commitments"]
        if thread:
            scoped = self.store.context(thread_scope(thread))["commitments"]
            if is_control(text) and re.search(r"附件|提醒", text):
                open_items = scoped
            else:
                open_items += scoped

        def save(kind, key, action, value="", due=None, owner=SCOPE):
            return self.store.apply(owner, kind, key, action=action, value=value,
                                    source_text=text, source_id=command_id, due_at=due,
                                    expected_version=self.store.version(owner, kind, key))

        choice = self.choice_turn(text, project or project_name(text), save)
        if choice is not None:
            return choice
        withdraw = re.search(r"撤回|收回|撤销|不要再提醒|别再提醒", text) and re.search(r"偏好|称呼|名字|待办|约定|提醒|回答方式", text)
        if withdraw or re.search(r"忘[记掉]|别记|不要记|不要再叫|别再叫|别叫我|不要叫我", text):
            if re.search(r"称呼|名字|叫", text):
                key = "name"
            elif re.search(r"格式|回答|结论|简短|详细", text):
                key = "format"
            elif "偏好" in text:
                if len(preferences) != 1:
                    return "你想撤回哪条偏好，称呼还是回答方式？" if preferences else "我这里还没有记下偏好。"
                key = next(iter(preferences))
            elif re.search(r"待办|约定|那件事|提醒", text) and len(open_items) == 1:
                save("commitment", open_items[0]["key"], "forget", owner=open_items[0]["scope"])
                return "这条待办已经从我的待办记录里移除了。"
            else:
                return "你想让我忘掉哪一项？可以说称呼、回答方式，或刚才那条待办。"
            save("preference", key, "forget")
            return "好，以后不会再按这个称呼叫你。" if key == "name" else "那我以后就不沿用这条回答偏好了。"
        name = re.search(r"(?:叫我|称呼我为|喊我)([^，。！？、,!?\s]{1,18})[。！!\s]*$", text)
        if name and not re.search(r"什么|怎么|为什么|谁|[？?]", text):
            value = name[1].removesuffix("吧")
            save("preference", "name", "set", value)
            return f"好，{value}。"
        if re.search(r"我叫什么|怎么称呼我|记得我的名字|你叫我什么", text):
            return f"你说过让我叫你{preferences['name']['value']}。" if "name" in preferences else "我还没有记下你想用的称呼。"
        if re.search(r"我习惯|我喜欢|以后|改成|改为|我更想|别再", text) and re.search(r"先说结论|先听结论|简[短洁]|详细|先说依据|先讲依据", text):
            value = "先讲依据" if re.search(r"先[说讲]依据", text) else "详细" if "详细" in text else "简短" if re.search(r"简[短洁]",text) else "先说结论"
            save("preference", "format", "set", value)
            return f"记下了，你希望我{value}。"
        if _GENERAL_RECALL.search(text):
            return "、".join(f"你说过「{p['source_text']}」" for p in preferences.values()) or "目前你还没有托我记下回答偏好。"
        completed = _COMMITMENT_COMPLETE.fullmatch(text)
        if completed or _COMMITMENT_CANCEL.fullmatch(text):
            if len(open_items) != 1:
                return "你想更新哪条待办？" if open_items else "我这里没有未完的约定。"
            save("commitment", open_items[0]["key"], "complete" if completed else "cancel", owner=open_items[0]["scope"])
            return "这件事我记作办完了。" if completed else "好，这条约定取消了。"
        if re.search(r"改到|推迟|延期", text) and open_items:
            if len(open_items) != 1 or not re.search(r"明天|后天", text):
                return "要把哪件事移到哪一天？"
            item = open_items[0]
            prior = datetime.fromisoformat(item["due_at"]).astimezone() if item["due_at"] else None
            when = deadline(text, self.now(), preserve=prior)
            if when is None and re.search(r"(?:点|时|[0-9][:：])", text):
                return "要改到当地几点几分？"
            when = when or self.now() + timedelta(days=2 if "后天" in text else 1)
            save("commitment", item["key"], "set", item["value"], when.isoformat(), owner=item["scope"])
            return f"已把「{item['value']}」挪到{when:%m月%d日 %H:%M}。"
        if _COMMITMENT_RECALL.fullmatch(text):
            items = []
            for item in open_items:
                due = datetime.fromisoformat(item["due_at"]).astimezone() if item["due_at"] else None
                items.append((due.strftime("%m月%d日 %H:%M") if due else "") + "「" + item["value"] + "」")
            return "我们还留着" + "、".join(items) + "。" if items else "我这里没有记着未完的约定。"
        if re.search(r"记下.*待办|记一[下条].*待办|明天.*(?:接着|继续|再看|提醒)|帮我记[下住].*(?:明天|后天)", text):
            when = (deadline(text, self.now()) or self.now() + timedelta(days=2 if "后天" in text else 1)) if re.search(r"明天|后天", text) else None
            value = re.sub(r"^(?:帮我|请)?(?:记下一条待办|记下|记住)?(?:明天|后天)?", "", text).strip("，。 ：:")
            save("commitment", command_id, "set", value or text, when.isoformat() if when else None)
            return "我把这件事记在待办里了。下次你问起，我们能接着看。"
        return None
