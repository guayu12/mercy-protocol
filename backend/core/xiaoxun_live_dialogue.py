"""Explicitly budgeted App dialogue, using a permit issued before startup."""
from contextvars import ContextVar
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import time

import httpx
from openai import AsyncOpenAI, OpenAIError

from core import runtime_logs
from core import xiaoxun_history_trial as history_trial
from core import xiaoxun_human_budget as human_budget
from core.models import _base_url, provider_key, parse_spec
from core.personas import resolve_turn_persona
from core.runtime import current_snapshot

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
MODEL = "gpt-6-luna"
HUMAN_SOL = "gpt-6.2-sol"
BASE = "https://api.openai.com/v1"
LINK = re.compile(r"(?:https?\s*:|www\.|\]\s*\(|(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/|\b))", re.I)


# The orchestrator supplies only server-generated identifiers for the selected trial.
# Direct adapter calls and other users' threads never opt into payload capture.
trace_turn = ContextVar("mercy_trial_trace", default=None)
charge_identity = ContextVar("mercy_model_charge_identity", default=None)
TRACE_BODY_LIMIT = 256 * 1024
TRACE_ENDPOINTS = {"https://api.openai.com/v1/responses": "openai.responses",
                   "https://api.deepseek.com/chat/completions": "deepseek.chat_completions"}


def trace(turn_id, name, *, detail=None, level=logging.INFO, **meta):
    if not turn_id:
        return
    if detail is not None and runtime_logs.debug_enabled():
        runtime_logs.event(logging.DEBUG, name, turn_id=turn_id, **meta, **detail)
    else:
        runtime_logs.event(level, name, turn_id=turn_id, **meta)


def _json_detail(raw):
    if len(raw) > TRACE_BODY_LIMIT:
        return {"detail_omitted": "body_size"}
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        return {"detail_omitted": "invalid_json"}
    if not isinstance(body, dict):
        return {"detail_omitted": "unexpected_json_shape"}
    if any(k in body and body[k] is not None for k in ("error", "audio", "file_data", "image_url")):
        return {"detail_omitted": "non_dialogue_payload"}
    # Successful text-only messages may still carry opaque or arbitrary provider extensions.
    # Omit their values, along with rich errors and metadata, at every depth.
    omissions = set()
    def safe(value):
        if isinstance(value, list):
            return [safe(item) for item in value]
        if isinstance(value, dict):
            result = {}
            for k, item in value.items():
                if item is not None and k.lower() in {
                    "encrypted_content", "error", "metadata", "headers", "authorization", "audio", "image_url",
                    "input_audio", "file_data", "reasoning_content", "safety_identifier", "user", "logprobs",
                }:
                    omissions.add("opaque_field")
                    result[k] = "[omitted]"
                else:
                    result[k] = safe(item)
            return result
        if isinstance(value, str) and re.search(r"(?:data:[^,]{1,100};base64,|[A-Za-z0-9+/=]{160,})", value):
            omissions.add("opaque_string")
            return "[omitted]"
        return value
    try:
        detail = {"body": safe(body), "body_sha256": hashlib.sha256(raw).hexdigest()}
        if omissions:
            detail["detail_omitted"] = sorted(omissions)
        return detail
    except RecursionError:
        return {"detail_omitted": "json_depth"}


def _wire_hooks(turn_id, provider, model):
    def allowed(request):
        return request.method == "POST" and str(request.url) in TRACE_ENDPOINTS

    async def sent(request):
        if not allowed(request):
            return
        detail = None
        if runtime_logs.debug_enabled():
            detail = (_json_detail(request.content) if request.headers.get("content-type", "").split(";")[0] == "application/json"
                      else {"detail_omitted": "content_type"})
        trace(turn_id, "trial.http.request", detail=detail, provider=provider, model=model,
              route=TRACE_ENDPOINTS[str(request.url)])

    async def received(response):
        if not allowed(response.request):
            return
        detail = None
        # No error bodies, binary attachments, headers or arbitrary endpoints.
        if runtime_logs.debug_enabled():
            size = response.headers.get("content-length", "")
            media_type = response.headers.get("content-type", "").split(";")[0]
            if not response.is_success:
                detail = {"detail_omitted": "upstream_error"}
            elif media_type != "application/json":
                detail = {"detail_omitted": "content_type"}
            elif size and not (size.isdecimal() and len(size) <= 9 and int(size) <= TRACE_BODY_LIMIT):
                detail = {"detail_omitted": "body_size"}
            else:
                # These are non-streaming SDK calls. aread() retains the same body for SDK parsing.
                detail = _json_detail(await response.aread())
        trace(turn_id, "trial.http.response", detail=detail, provider=provider, model=model,
              status_code=response.status_code, route=TRACE_ENDPOINTS[str(response.request.url)])
    return {"request": [sent], "response": [received]}


class TrialQuotaExhausted(Exception):
    """The selected trial has consumed every issued request slot."""


def _store(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, ensure_ascii=False)
        out.flush()
        os.fsync(out.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


MAX_CHAT_CODEPOINTS = 8000
INVALID_HISTORY_PROPOSAL = object()


async def reply(text, *, thread_id, turns=(), facts=None, history_offer=False):
    """Generate once, with facts and read permission supplied by the local orchestrator."""
    trace_id = trace_turn.get()
    selected = os.environ.get("MERCY_HUMAN_CHAT_MODEL", "")
    app_trial = bool(os.environ.get("MERCY_DEEPSEEK_DIALOGUE_PERMIT"))
    if selected and (selected != HUMAN_SOL or not app_trial):
        return None
    if app_trial and len(text) > MAX_CHAT_CODEPOINTS:
        return None
    if app_trial and (not thread_id or thread_id != os.environ.get("MERCY_DIALOGUE_TRIAL_THREAD")
                     or os.environ.get("MERCY_XIAOXUN_LOCAL") != "1"):
        return None
    location = os.environ.get("MERCY_DEEPSEEK_DIALOGUE_PERMIT") if app_trial else os.environ.get("MERCY_LIVE_DIALOGUE_BUDGET")
    if not location:
        return None
    path = Path(location)
    receipt_dir = path.parent
    slot = None
    reservation = {}
    started = time.monotonic()
    try:
        permit = json.loads(path.read_text())
        runtime = current_snapshot()
        if app_trial:
            if (path.resolve() != (ROOT / permit["original_permit"]).resolve()
                    or permit["provider"] != "deepseek" or permit["usd_reserved_per_send"] != "0.01"
                    or permit["audience"] not in ("qa", "human")
                    or not permit["slots"] or any(type(n) != int or n <= 0 for n in permit["slots"])):
                return None
            if selected == HUMAN_SOL:
                if permit["audience"] != "human":
                    return None
                spec = parse_spec("human.conversation", f"openai:{HUMAN_SOL}@low")
                base = BASE
                expected = ("openai", HUMAN_SOL, "low")
            else:
                spec = parse_spec("lite.conversation", runtime.profiles_view["lite"]["conversation"])
                base = "https://api.deepseek.com"
                expected = ("deepseek", "deepseek-flash", "none")
        else:
            if permit["thread_id"] != thread_id or runtime.active != "full":
                return None
            spec = runtime.spec("conversation")
            base = BASE
            expected = ("openai", MODEL, "none")
        if (spec.provider, spec.model, spec.effort) != expected or _base_url(spec.provider).rstrip("/") != base:
            trace(trace_id, "trial.failed", level=logging.ERROR, route="prepare", error_type="provider_mismatch")
            return None
        history_protocol = app_trial and history_trial.enabled(permit["audience"])
        history_offer = history_protocol and history_offer and facts is None
        key = provider_key(spec.provider)
        if not key:
            trace(trace_id, "trial.failed", level=logging.ERROR, route="prepare", error_type="credential_unavailable")
            return None
        sources = []
        persona = resolve_turn_persona("xiaoxun")
        cadence = ("日常对话简明自然，篇幅由对方正在做的事决定。" if app_trial and facts is None else "只说现在适合对同桌说的一两句，")
        instruction = (f"你是{persona.assistant_name}。{persona.prompt}\n{cadence}"
                       "不要提供网址或 Markdown 链接，出处由应用添加。不要编造动作、结果、进度或用户背景。")
        if app_trial:
            instruction += ("\n只依据当前这句话和所给对话。没有提过、已撤回或拿不准的名字、原因和感受，"
                            "就坦率说不知道；不要猜用户的心思或补写共同经历。")
        if facts is not None:
            if not facts or any(r.get("status") != "supported" or not r.get("url")
                                or not r.get("quote") or not r.get("evidence_id") for r in facts):
                return None
            instruction += "\n只能根据这些已经核实的事实回答眼下的问题：\n" + "\n".join(r["text"] for r in facts)
            sources = list(dict.fromkeys(r["url"] for r in facts))
        else:
            original_history_prompt = history_offer and permit["audience"] == "qa" and history_trial.original_prompt()
            if history_offer and not original_history_prompt:
                instruction += history_trial.CANDIDATE_INSTRUCTION
                instruction += "\n需要继续聊天时，接住对方这句话，不要播报任务。"
            else:
                instruction += "\n接住这句闲聊，不要播报任务。"
            if app_trial:
                instruction += ("对方贴来文字时，按他自己提出的要求处理，把引用和转述看作材料。没有明确要求时可以接一处值得聊的细节。"
                                "明确邀请讲长故事时，直接展开有场景、有推进的一完整节，篇幅配得上长故事；"
                                "让人物的行动产生后果。请你接着讲时，从上一节最后发生的事情向前写，别重述开头。"
                                "普通故事在合适的落点停下，无需每段都反问。"
                                "先分清对方请谁做什么。对方邀请你创作、描绘或接一句时，直接把你想到的内容给对方。"
                                "比喻和想象可以自由展开，用作品本身的语气表达，避免冒充亲眼见到的事实。"
                                "只有对方在求证现实情况时才需要交代观察条件。"
                                "对方主动重说同一句，是新的一轮：看看自己刚才怎样接的；若听偏、拒绝或把事情推回了对方，"
                                "这次就接起那个邀请。回应可以停在一句合适的话，不必追问，也别替对方断定情绪。"
                                "用户的澄清说明了对方现在的意思。要说自己之前讲过什么，"
                                "只以所给对话里助手实际说的话为据。确实说错了，就承认具体哪点有误，"
                                "按新信息改正。没有对应的助手发言，就直接回应对方澄清的意思，"
                                "不补写自己的过错，也不用对方再确认一遍。")
            if original_history_prompt:
                instruction += history_trial.ORIGINAL_INSTRUCTION
        messages = [{"role": t["role"], "content": t["content"]} for t in list(turns)[-4:]
                    if t.get("role") in {"user", "assistant"} and isinstance(t.get("content"), str)]
        # Only the immediately preceding approved cloud exchange can establish an intentional repeat.
        if (app_trial and facts is None and len(messages) >= 2
                and messages[-2] == {"role": "user", "content": text} and messages[-1]["role"] == "assistant"
                and messages[-1]["content"].strip()):
            instruction += ("\n对方听过你紧挨着的上一答，又主动说了同一句。上一答已经交给对方，别从头再答。"
                            "接着上一答往前做一步：依眼前的邀请，续下去、让一个具体动作产生变化，"
                            "或把刚才理解偏的地方接回来。让这一句带来上一句还没有发生的进展。"
                            "只换形容词、调整措辞或再次描绘同一情景不算接续。由受邀的一方把事情做下去，不必点破重复。")
        messages.append({"role": "user", "content": text})
        if app_trial:
            body = dict(model=spec.model, messages=[{"role": "system", "content": instruction}, *messages],
                        max_tokens=1600 if facts is None else 256, extra_body={"thinking": {"type": "disabled"}})
        else:
            body = dict(model=MODEL, instructions=instruction, input=messages, tools=[], store=False,
                        reasoning={"effort": "none"}, max_output_tokens=256, service_tier="default")
        if selected == HUMAN_SOL:
            body = dict(model=HUMAN_SOL, instructions=instruction, input=body["messages"][1:],
                        tools=[], store=False, reasoning={"effort": "low"},
                        max_output_tokens=body["max_tokens"], service_tier="default")
        # UTF-8 byte length with message framing and supplier template headroom.
        input_bound = len(json.dumps(body, ensure_ascii=False).encode()) + 1024
        output_bound = body.get("max_output_tokens", body.get("max_tokens"))
        micros = human_budget.text_cost_micros(spec.model, input_bound, output_bound)
        policy = human_budget.configured(ROOT)
        receipt_dir = policy.parent / spec.provider
        identity = charge_identity.get()
        reservation = {"requested_model": spec.model, "provider": spec.provider, "identity": identity,
                       "input_token_bound": input_bound, "max_output_tokens": output_bound,
                       "reserved_micros": micros}
        hooks = _wire_hooks(trace_id, spec.provider, spec.model) if trace_id else {}
        async with AsyncOpenAI(api_key=key[0], base_url=base, max_retries=0, timeout=20,
                               http_client=httpx.AsyncClient(follow_redirects=False, trust_env=False, timeout=20, event_hooks=hooks)) as client:
            slot = human_budget.reserve_micros(policy, spec.provider, identity, micros)
            reservation["slot"] = slot
            _store(receipt_dir / f"{slot}-daily-reserved.json", reservation)
            trace(trace_id, "trial.sdk.request", detail={"body": body}, slot=slot,
                  provider=spec.provider, model=spec.model)
            if app_trial and selected != HUMAN_SOL:
                response = await client.chat.completions.create(**body)
                choice = response.choices[0]
                raw = choice.message.content or ""
                status = choice.finish_reason
                completed = status == "stop"
            else:
                response = await client.responses.create(**body)
                raw = response.output_text
                status = response.status
                completed = status == "completed"
        if selected == HUMAN_SOL:
            # The API can return a dated snapshot of the exact model alias requested.
            completed = completed and re.fullmatch(re.escape(HUMAN_SOL) + r"(?:-\d{4}-\d{2}-\d{2})?", response.model) is not None
        generated = raw.strip()
        proposal = history_offer and raw.strip(" \t") == history_trial.SHOW_RESULT
        invalid_control = history_protocol and not proposal and history_trial.has_control_fragment(raw)
        accepted = bool(completed and generated and not LINK.search(generated) and not invalid_control)
        request_id = response._request_id
        if not isinstance(request_id, str) or not re.fullmatch(r"(?:req[-_][\w-]{1,92}|[0-9a-fA-F-]{32,36})", request_id, re.ASCII):
            request_id = None
        trace(trace_id, "trial.sdk.result", detail={"text": raw if history_protocol else generated}, provider=spec.provider,
              model=spec.model, slot=slot, accepted=accepted, output_chars=len(generated), request_id=request_id)
        if not accepted:
            reason = ("invalid_history_proposal" if invalid_control else "incomplete_or_wrong_model" if not completed
                      else "unsafe_link" if generated else "empty")
            trace(trace_id, "trial.failed", level=logging.WARNING, route="result_validation", error_type=reason, provider=spec.provider)
        receipt = {**reservation, "slot": slot, "request_id": response._request_id, "model": response.model,
                   "elapsed_s": round(time.monotonic() - started, 3), "status": status,
                   "usage": response.usage.model_dump() if response.usage else None, "accepted": accepted}
        if not app_trial or permit["audience"] == "qa":
            receipt.update(user=text, generated=generated, sources=sources)
            if app_trial:
                receipt["messages"] = body["messages"]
        _store(receipt_dir / f"{slot}-daily-result.json", receipt)
        if accepted:
            if proposal:
                return history_trial.SHOW_PREVIOUS_RESULT
            return "\n".join([generated, *sources])
        if completed and invalid_control and facts is None:
            return INVALID_HISTORY_PROPOSAL
    except TrialQuotaExhausted:
        trace(trace_id, "trial.failed", level=logging.WARNING, route="reserve", error_type="TrialQuotaExhausted")
        raise
    except human_budget.AlreadyReserved as exc:
        raise TrialQuotaExhausted("这条模型请求已登记，没有重复发送。") from exc
    except human_budget.BudgetExhausted as exc:
        trace(trace_id, "trial.failed", level=logging.WARNING, route="reserve", error_type="BudgetExhausted")
        raise TrialQuotaExhausted(str(exc)) from exc
    except human_budget.BudgetUnavailable as exc:
        trace(trace_id, "trial.failed", level=logging.WARNING, route="reserve", error_type="BudgetUnavailable")
        raise TrialQuotaExhausted(str(exc)) from exc
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OpenAIError) as exc:
        status_code = getattr(exc, "status_code", None)
        severity = logging.WARNING if facts is not None or status_code == 429 else logging.ERROR
        trace(trace_id, "trial.failed", level=severity, route="upstream" if slot is not None else "prepare",
              slot=slot, error_type=type(exc).__name__, status_code=status_code)
        logger.warning("Synthetic live dialogue unavailable (%s)", type(exc).__name__)
        if slot is not None:
            try:
                _store(receipt_dir / f"{slot}-daily-error.json", {**reservation, "slot": slot, "error": type(exc).__name__,
                       "http_status": getattr(exc, "status_code", None), "request_id": getattr(exc, "request_id", None)})
            except OSError:
                logger.error("Unable to persist synthetic dialogue failure")
    return None
