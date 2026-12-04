"""Opt-in local persona turn orchestration using the normal text input and SSE transport."""
import asyncio
import hmac
from hashlib import sha256
import secrets
import json
import logging
import os
import re
from uuid import uuid4
from datetime import datetime

from urllib.parse import quote

from core import xiaoxun_attachment_cue, media_store, session_store, speech_queue, xiaoxun_dialogue
from core import xiaoxun_history_trial as history_trial
from core import xiaoxun_live_dialogue as live_dialogue
from core import xiaoxun_human_budget as human_budget
from core.xiaoxun_long_speech import portions
from core.personas import resolve_turn_persona
from core.xiaoxun_voice_cue import VoiceCues
from core.xiaoxun_focus import bind_focus, focus_is_current, wants_image_text
from core.task_pilot import ACTIVE, PilotError, token
from core.xiaoxun_tasks import TaskConversation, listening_turn, names
from core.xiaoxun_sources import assess_evidence, draft_topics
from core.xiaoxun_reading import Reading
from core.xiaoxun_input import interpret
from core.xiaoxun_memory_turn import MemoryTurns, field_name, personal_choice_field, referred_project
from core.xiaoxun_continuity import ContinuityConflict, ContinuityUnavailable


_ATTEMPT_SECRET = secrets.token_bytes(32)
_REPLY_CORRECTION = re.compile(r"刚才.{0,12}(?:听错|听偏|理解错|不是在问)|我不是(?:在问|想问)")
_TASK_REFERENCE = re.compile(r"调查|任务|(?:官(?:网|方)|来源|出处|依据|证据|原文|原答|结果|结论)|"
                             r"查(?:到|完|好|得)|(?:先前|此前|上次|刚才).{0,12}(?:回答|答复|那两条|那份)")


def _trace_output(trace_id, data):
    kind = data["type"]
    if kind not in {"chat.text", "chat.audio", "error", "done", "playback.stop"}:
        return
    text = data.get("text", data.get("message", data.get("spoken_text", "")))
    source = data.get("turn_id")
    detail = {"text": text}
    if source and source != trace_id:
        detail["source_turn_id"] = source
    live_dialogue.trace(trace_id, "trial.output", detail=detail, event_type=kind, output_chars=len(text))


def event(kind, **data):
    return "data: " + json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n\n"


class XiaoxunChat:
    def __init__(self, directory):
        # TaskConversation creates owner/ledger files as it opens. Inspect the instance first.
        # Existing files show past use, not what the user ever told us.
        new_profile = not directory.exists() or not any(
            item.name.startswith(("task-pilot.db", "session.db", "continuity.db")) for item in directory.iterdir()
        )
        self.tasks = TaskConversation(directory / "task-pilot.db")
        self.reading = Reading(self.tasks.ledger)
        self.memory = MemoryTurns(directory / "continuity.db", new_profile=new_profile)
        self.turns = {}
        self.voice_cues = VoiceCues(self)
        self.quiet = set()
        self.audio = {}
        # Ephemeral, per-thread pairs from completed local-only casual exchanges.
        self.casual_history = {}
        self.remote_history = {}
        self.casual_epoch = 0
        self.inflight_intents = {}
        # The completed current reply may be returned to a disconnected client without sounding it again.
        self.replayable_casual = {}
        with self.tasks.ledger.tx() as db:
            db.execute("CREATE TABLE IF NOT EXISTS local_chat_intents (thread TEXT, id TEXT, raw TEXT NOT NULL, PRIMARY KEY(thread,id))")

            db.execute("""CREATE TABLE IF NOT EXISTS local_casual_turns (
                thread TEXT, id TEXT, turn TEXT NOT NULL, PRIMARY KEY(thread,id))""")
            db.execute("""CREATE TABLE IF NOT EXISTS local_reply_access (
                thread TEXT, turn TEXT, task_id TEXT, revision INTEGER, PRIMARY KEY(thread, turn))""")
            db.execute("""CREATE TABLE IF NOT EXISTS local_focus_bindings (
                thread_id TEXT, task_id TEXT, revision INTEGER, request_id TEXT, binding TEXT,
                UNIQUE(thread_id, request_id))""")

    def hidden_replies(self, thread, utterances):
        """Legacy unbound assistant turns cannot prove which result was quoted."""
        with self.tasks.ledger.tx() as db:
            denied = {(row[0], row[1]) for row in db.execute("""
                SELECT t.task_id,r.value FROM pilot_tasks t, json_each(t.body,'$.revoked_result_revisions') r
                WHERE t.thread_id=?""", (thread,))}
            if not denied:
                return set()
            bindings = {row[0]: (row[1], row[2]) for row in db.execute(
                "SELECT turn,task_id,revision FROM local_reply_access WHERE thread=?", (thread,))}
        return {u["turn_id"] for u in utterances if u["role"] == "assistant" and
                (u["turn_id"] not in bindings or bindings[u["turn_id"]] in denied)}

    def readable(self, thread, ref):
        return not ref or ref[1] not in self.tasks.ledger.snapshot(thread, ref[0]).get("revoked_result_revisions", [])

    def current_focus(self, thread, ident):
        task = self.tasks.ledger.snapshot(thread, ident)
        current = self.tasks.current(thread)
        if not current or current["task_id"] != ident or current["state"] == "cancelled":
            return None
        with self.tasks.ledger.tx() as db:
            row = db.execute("""SELECT binding FROM local_focus_bindings
                WHERE thread_id=? AND task_id=? AND revision=? ORDER BY rowid DESC LIMIT 1""",
                (thread, ident, task["revision"])).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    async def focus_turn(self, thread, turn, intent, text, records, task):
        if not records and not re.search(r"图|张|[左右](?:侧|边)?[栏列]", text):
            return None, None
        ids = [r["media_id"] for r in records]
        if records:
            previous = await media_store.get_stage(thread)
            items = {item["media_id"]: item for item in (previous or {}).get("items", [])}
            for record in records:
                ident = record["media_id"]
                items[ident] = dict(media_id=ident, kind="image", mime=record["mime"],
                                    caption=record["caption"],
                                    src=f"/api/media/{ident}?thread_id={quote(thread, safe='')}")
            if self.turns.get(thread) != turn:
                return "", None
            await media_store.set_stage(thread, list(items.values())[-20:], "对话中的截图", "normal")
        result = await bind_focus(thread, text, ids, task_id=task["task_id"] if task else "",
                                  revision=task["revision"] if task else 0)
        if result["status"] == "unrelated":
            return None, None
        if not result["binding"] or self.turns.get(thread) != turn:
            return result["reply"], None
        current = self.tasks.current(thread)
        if not current or token(current) != token(task) or current["state"] == "cancelled":
            return "调查已经变了，你想把这张图用在哪项调查里？", None
        binding = result["binding"]
        with self.tasks.ledger.tx() as db:
            db.execute("INSERT INTO local_focus_bindings VALUES (?,?,?,?,?)",
                       (thread, task["task_id"], task["revision"], intent,
                        json.dumps(binding, ensure_ascii=False)))
        return result["reply"], binding

    def reserve(self, thread, intent, raw):
        with self.tasks.ledger.tx() as db:
            old = db.execute("SELECT raw FROM local_chat_intents WHERE thread=? AND id=?", (thread, intent)).fetchone()
            if old:
                if old[0] != raw:
                    raise ValueError("request_identity_conflict")
                return False
            db.execute("INSERT INTO local_chat_intents VALUES (?,?,?)", (thread, intent, raw))
            return True

    def retry_status(self, thread, intent):
        receipt = self.tasks.command_receipt(thread, intent)
        if receipt:
            current = self.tasks.current(thread)
            if current and current["task_id"] == receipt["task_id"]:
                if token(current) == token(receipt):
                    return self.tasks.status(current)
                return "先前的指令已经登记。这项调查的版本或状态随后有变化。"
            return "先前的交办已经登记。当前会话已经换了调查。"
        return "我收过这句话了。这次没有重复执行；如果是要核对状态，你可以问我现在记着什么。"

    def result_current(self, thread, identity, *, historical=False):
        if not identity:
            return True
        ident = identity["task_id"]
        try:
            if historical:
                if "completion_event_id" in identity:
                    latest = self.tasks.ledger.last_completion(thread)
                    if not latest or latest["event_id"] != identity["completion_event_id"]:
                        return False
                current = self.tasks.ledger.history(thread, ident)
                result_hash = current["result"]["result_hash"]
            else:
                current = self.tasks.current(thread)
                if not current or current["state"] != "completed" or current["task_id"] != ident:
                    return False
                result_hash = current["result"]["result_hash"]
            return token(current) == token(identity) and result_hash == identity["result_hash"]
        except PilotError:
            return False

    def history_target(self, thread):
        completion = self.tasks.ledger.last_completion(thread)
        if not completion:
            return None, None
        try:
            view = self.tasks.ledger.history(thread, completion["task_id"])
        except PilotError:
            return None, None
        if view["revision"] != completion["revision"]:
            return None, None
        identity = {**token(view), "result_hash": view["result"]["result_hash"],
                    "completion_event_id": completion["event_id"]}
        return identity, view


    def history_recovery_hint(self, thread, target):
        if target and self.history_target(thread)[0] == target:
            return "你可以说“查看上次的调查结果”。"
        return ""

    def audio_current(self, sentence_id):
        owner = self.audio.get(sentence_id)
        if owner is None:
            return False
        thread, turn, lease, focus, ref, result_identity, historical = owner
        if not self.readable(thread, ref):
            return False
        if self.turns.get(thread) != turn or thread in self.quiet:
            return False
        if not self.result_current(thread, result_identity, historical=historical):
            return False
        if focus and self.current_focus(thread, focus["task_id"]) != focus:
            return False
        if not lease:
            return True
        task = self.tasks.current(thread)
        return bool(task and token(task) == lease)


    def live_binding(self, thread):
        current = self.tasks.current(thread)
        if not current:
            return None
        return (token(current), current["state"], (current.get("result") or {}).get("result_hash"),
                frozenset(current.get("revoked_result_revisions", ())))

    def invalidate_memory_history(self):
        self.replayable_casual.clear()
        self.remote_history.clear()
        self.casual_history.clear()
        self.casual_epoch += 1

    @staticmethod
    def memory_failure(phase):
        if phase == "not_written":
            return "这次记忆变更没有保存成功。等记录恢复后，我们可以重新确认。"
        if phase == "uncertain":
            return "这次记忆变更的保存回执不确定。我先不重复登记，恢复后可以核对原记录。"
        return "我现在暂时读不到记忆，没法确认之前的记录或这次变更。"

    def finish_reminder(self, cue, turn, emitted_at):
        try:
            self.memory.store.finish_cue(cue, turn, emitted_at)
        except ContinuityUnavailable:
            # Leave an unacknowledged delivery alone; never mark it delivered or automatically retry it.
            logging.getLogger(__name__).warning("Reminder delivery receipt unavailable")
            self.invalidate_memory_history()

    def conversation(self, thread, text, name=""):
        task = self.tasks.current(thread)
        active = task and task["state"] in ACTIVE
        if re.search(r"有点冷|外面.*冷|天.*冷", text):
            return "要是刚从外面回来，先暖暖手吧。" if active else "听着就有点凉。你刚从外面回来吗？"
        if re.search(r"累|好烦|有点烦|休息", text):
            return ("那就先歇一会儿。我在。" if not name else f"{name}，那就先歇一会儿。我在。")
        if listening_turn(text):
            return "你接着说，我听着。"
        if re.search(r"谢谢|辛苦", text):
            return "不用谢。"
        if re.search(r"^(你好|嗨|早[上安]?|晚上好|小寻[，。！! ]*)[呀啊。！! ]*$", text):
            return f"{name}，我在。" if name else "我在呢。"
        if re.search(r"做什么|怎么用|你能", text):
            return "你可以让我查查 GitHub 和 GitLab 的草稿能不能合并，中途也可以改主意。我能读两边的官方说明。"
        if active:
            return "我没听准你是想聊一会儿，还是要改刚才的调查。手头那项我先按原来的范围留着。"
        return "我没听准。你可以直接告诉我想比较哪两项，或者有什么要我记下。"

    async def stream(self, request):
        ident = request.local_request_id
        turn = uuid4().hex
        owned = (request.thread_id and os.environ.get("MERCY_XIAOXUN_LOCAL") == "1"
                 and os.environ.get("MERCY_DEEPSEEK_DIALOGUE_PERMIT")
                 and request.thread_id == os.environ.get("MERCY_DIALOGUE_TRIAL_THREAD"))
        # Attachments may contain unrelated private material. Never capture those turns.
        trace_id = turn if owned and not getattr(request, "attachments", ()) else None
        key = (request.thread_id, ident)
        if trace_id:
            attempt_key = (hmac.digest(_ATTEMPT_SECRET, json.dumps(key).encode(), "sha256").hex()[:24]
                           if ident else None)
            live_dialogue.trace(trace_id, "trial.input", detail={"text": request.message},
                                attempt_key=attempt_key, input_chars=len(request.message))
        signature = (request.message, tuple(getattr(request, "attachments", ())))
        if ident and key in self.inflight_intents:
            message = ("这条消息已经收到，正在处理。" if self.inflight_intents[key] == signature
                       else "这条消息的编号已被另一句原话使用。")
            if trace_id:
                live_dialogue.trace(trace_id, "trial.route", route="inflight_duplicate")
                _trace_output(trace_id, {"type": "error", "message": message})
            yield event("error", message=message)
            return
        if ident:
            self.inflight_intents[key] = signature
        try:
            async for frame in self._stream(request, turn, trace_id):
                if trace_id:
                    _trace_output(trace_id, json.loads(frame[6:]))
                yield frame
        except (Exception, asyncio.CancelledError) as exc:
            severity = logging.WARNING if isinstance(exc, asyncio.CancelledError) else logging.ERROR
            live_dialogue.trace(trace_id, "trial.failed", level=severity, route="stream", error_type=type(exc).__name__)
            raise
        finally:
            if ident:
                self.inflight_intents.pop(key, None)

    async def recover_delivery(self, thread, command_id):
        ledger = self.tasks.ledger
        origin = ledger.command_delivery(thread, command_id)
        if not origin:
            raise PilotError("unknown_delivery_command", 404)
        turn, lease, style = origin
        current = self.tasks.current(thread)
        if not current or token(current) != lease:
            raise PilotError("stale_output")
        if current["state"] in {"queued", "running", "validating"} or (thread, command_id) in self.inflight_intents:
            return None
        result = self.tasks.new_delivery(thread, command_id, lease)
        if not result:
            raise PilotError("delivery_unavailable")
        view, limit, completion_id = result
        identity = {**lease, "completion_event_id": completion_id, "result_hash": view["result"]["result_hash"]}
        issued = ledger.command_output(thread, turn)
        saved = await session_store.assistant_utterance(thread, turn)
        if not issued:
            text = saved or self.tasks.render_result(view["result"], limit, style)
            ledger.issue_output(thread, turn, text, command_id=command_id,
                                command_identity=identity, recovered=True)
            issued = ledger.command_output(thread, turn)
            if not issued:
                raise PilotError("delivery_unavailable")
        delivery, digest, recovered = issued
        if recovered and saved is None:
            text = self.tasks.render_result(view["result"], limit, style)
            if sha256(text.encode()).hexdigest() != digest:
                raise PilotError("delivery_unavailable")
            await session_store.add_utterance(thread, turn, "assistant", text, once=True)
            saved = await session_store.assistant_utterance(thread, turn)
        if (saved is None or sha256(saved.encode()).hexdigest() != digest
                or ledger.command_output(thread, turn) != issued):
            raise PilotError("delivery_unavailable")
        live_dialogue.trace(turn, "trial.work_delivery", level=logging.DEBUG, route="recovered" if recovered else "existing")
        return {"turn_id": turn, "text": saved, "delivery": delivery}

    async def _stream(self, request, turn, trace_id):
        thread, text = request.thread_id, request.message
        intent = request.local_request_id or turn
        ids = getattr(request, "attachments", [])
        private_trial = bool(os.environ.get("MERCY_DEEPSEEK_DIALOGUE_PERMIT")
                            and thread == os.environ.get("MERCY_DIALOGUE_TRIAL_THREAD"))
        task_at_input = self.tasks.current(thread)
        records = []
        for ident in dict.fromkeys(ids):
            record = await media_store.get_media(ident, thread_id=thread)
            if not record or record["origin"] != "upload" or record["kind"] != "image":
                yield event("chat.text", turn_id=turn, text="我找不到这次附上的本地图片。请再发一次。")
                yield event("done", turn_id=turn, spoken_text="")
                return
            records.append(record)
        try:
            raw = json.dumps([text, ids], ensure_ascii=False) if ids else text
            fresh = self.reserve(thread, intent, raw)
        except ValueError:
            live_dialogue.trace(trace_id, "trial.route", route="request_id_conflict")
            yield event("error", message="这条消息的编号已被另一句原话使用。")
            return
        if not fresh:
            live_dialogue.trace(trace_id, "trial.route", route="retry")
            ledger = self.tasks.ledger
            try:
                original = ledger.history_delivery(thread, intent)
                if original:
                    delivery, expected_hash = original
                    original_turn = delivery["turn_id"]
                    saved = await session_store.assistant_utterance(thread, original_turn)
                    if saved is None or sha256(saved.encode()).hexdigest() != expected_hash:
                        raise PilotError("history_output_unavailable")
                    yield event("turn", turn_id=original_turn, preserve_playback=True, replay=True)
                    if ledger.history_delivery(thread, intent) != original:
                        raise PilotError("history_output_unavailable")
                    yield event("chat.text", turn_id=original_turn, text=saved, delivery=delivery)
                    yield event("done", turn_id=original_turn, spoken_text="")
                    return
            except PilotError as exc:
                if exc.code == "history_output_displayed":
                    yield event("done", turn_id=turn, spoken_text="")
                else:
                    yield event("error", message="这次回看的原答现在无法重放。")
                return
            reading_receipt = self.reading.replay(thread, intent)
            if reading_receipt:
                original_turn, original_text = reading_receipt
                if original_text:
                    yield event("turn", turn_id=original_turn)
                    yield event("chat.text", turn_id=original_turn, text=original_text)
                    yield event("done", turn_id=original_turn, spoken_text="")
                else:
                    yield event("error", message="这条朗读指令已处理，进度没有前移。")
                return
            with self.tasks.ledger.tx() as db:
                row = db.execute("SELECT turn FROM local_casual_turns WHERE thread=? AND id=?", (thread, intent)).fetchone()
            if row:
                saved = self.replayable_casual.get(thread)
                if saved and saved[0] == row[0] and self.turns.get(thread) == row[0]:
                    yield event("turn", turn_id=row[0])
                    if self.replayable_casual.get(thread) is not saved:
                        yield event("error", message="原回复的可见状态已变化。")
                        return
                    text = saved[1] + self.history_recovery_hint(thread, saved[2])
                    yield event("chat.text", turn_id=row[0], text=text)
                    yield event("done", turn_id=row[0], spoken_text="")
                else:
                    yield event("error", message="这条消息已处理，原回复当前无法重放。")
                return
        interpretation = interpret(text)
        live_dialogue.trace(trace_id, "trial.interpret", route=interpretation.playback or
                            ("material" if interpretation.material else "conversation"))
        if not fresh and interpretation.playback in {"safeword", "request"}:
            yield event("done", turn_id=turn, spoken_text="")
            return
        if not fresh and not self.memory.needs_memory(interpretation.controls):
            yield event("turn", turn_id=turn)
            yield event("chat.text", turn_id=turn, text=self.retry_status(thread, intent))
            yield event("done", turn_id=turn, spoken_text="")
            return
        previous = self.turns.get(thread)
        if previous:
            for sentence_id in speech_queue.get_turn_sentence_ids(previous):
                self.audio.pop(sentence_id, None)
        self.turns[thread] = turn
        self.replayable_casual.pop(thread, None)
        previous_messages = await session_store.recent_utterances(thread, 2)
        previous_subjects = ()
        if len(previous_messages) == 2 and previous_messages[-1]["text"].startswith("你想比较哪一点"):
            previous_subjects = names(previous_messages[0]["text"])
        if fresh:
            await session_store.add_utterance(thread, turn, "user", text, attachments=[
                dict(media_id=r["media_id"], kind=r["kind"], filename=r["caption"]) for r in records])
        yield event("turn", turn_id=turn, preserve_playback=interpretation.material or bool(interpretation.playback))
        if interpretation.playback in {"safeword", "request"}:
            live_dialogue.trace(trace_id, "trial.route", route="playback_stop")
            yield event("playback.stop", turn_id=turn, reason=interpretation.playback)
            if interpretation.playback == "request":
                self.quiet.add(thread)
            reply = "好，先停在这里。"
            await session_store.add_utterance(thread, turn, "assistant", reply)
            yield event("chat.text", turn_id=turn, text=reply)
            yield event("done", turn_id=turn, spoken_text="")
            return
        legacy_trial = thread == "mercy-0010-synthetic" and bool(os.environ.get("MERCY_LIVE_DIALOGUE_BUDGET"))
        pending = None
        live_kind = None
        cue = None
        focus = None
        access_ref = None
        result_identity = None
        command_identity = None
        facts = None
        correction = None
        reply_correction = _REPLY_CORRECTION.search(text)
        hidden = []
        controls = interpretation.controls
        reading = (self.reading.handle(thread, intent, turn, text, controls)
                   if controls and fresh and not records and interpretation.playback != "resume" else None)
        story_prompt = reading[1] if reading else None
        access_action = self.tasks.result_request(controls) if controls else None
        if not access_action and self.tasks.latest_result_requested(controls, task_at_input):
            access_action = "history"

        project = referred_project(controls, [{**m,"text":interpret(m["text"]).controls} for m in previous_messages]) if controls else None
        memory_reply = False
        try:
            memory_at_input = self.memory.context()
            local_choices = self.memory.projection(project)
            local_data = self.memory.local_projection(controls, project, records=local_choices)
        except ContinuityUnavailable:
            self.invalidate_memory_history()
            memory_at_input = None
            local_choices, local_data = [], []
        try:
            prefs = memory_at_input["preferences"] if memory_at_input is not None else []
            style = next((p["value"] for p in prefs if p["key"] == "format"), "")
            style = next((row["值"] for row in local_choices if row["事项"] == "回答方式"), style)
            if not fresh:
                reply = self.memory.retry_source(thread, text, intent, project) if memory_at_input is not None else self.memory_failure("unavailable")
            elif interpretation.material:
                # A document is passed intact to dialogue. No imperative inside it can
                # change reading progress, memory, access, investigation, or quiet state.
                reply = None
            elif reading is not None:
                reply = reading[0]
                if story_prompt:
                    live_kind = "casual"
                    reply = "暂时没能生成这一节。"
            elif access_action:
                reply, view = self.tasks.access_reply(thread, access_action, intent, style)
                if view:
                    result_identity = {**token(view), "result_hash": view["result"]["result_hash"]}
                    access_ref = view["task_id"], view["revision"]
                    live_dialogue.trace(trace_id, "trial.result_read", level=logging.DEBUG,
                                        detail=result_identity, route="authorized_history")
                if access_action == "revoke":
                    hidden = sorted(self.hidden_replies(thread, await session_store.recent_utterances(thread, -1)))
            elif interpretation.playback == "resume" and not records:
                self.quiet.discard(thread)
                task = self.tasks.current(thread)
                reply = self.tasks.status(task) if task and task["state"] in ACTIVE else "我在听。"
            elif xiaoxun_attachment_cue.is_registration(controls):
                if memory_at_input is None:
                    reply = self.memory_failure("unavailable")
                else:
                    reply = await xiaoxun_attachment_cue.register(self.memory, thread, text, intent, records,
                        lambda: self.turns.get(thread) == turn)
            else:
                cue_control = xiaoxun_attachment_cue.is_control(controls)
                if memory_at_input is not None and records and not cue_control and thread not in self.quiet:
                    try:
                        cue = await xiaoxun_attachment_cue.match(self.memory, thread, records)
                    except ContinuityUnavailable:
                        self.invalidate_memory_history()
                        memory_at_input = None
                if cue_control:
                    reply = None
                elif cue and not task_at_input:
                    reply = "收到这份附件了。"
                else:
                    reply, focus = await self.focus_turn(thread, turn, intent, controls, records, task_at_input)
                if reply is None:
                    correction = re.search(r"忘[掉记]|撤回|别记|不要记|不对|说错了|更正|纠正", controls)
                    if private_trial and re.search(r"(?:解释|为什么|为啥).*?(?:更正|纠正|说错)", controls):
                        correction = None
                    if memory_at_input is None:
                        reply = self.memory_failure("unavailable") if self.memory.needs_memory(controls) else None
                    else:
                        try:
                            reply = self.memory.handle(controls, intent, thread=thread, project=project)
                        except ContinuityUnavailable as exc:
                            self.invalidate_memory_history()
                            memory_at_input = None
                            reply = self.memory_failure(exc.phase) if self.memory.needs_memory(controls) or exc.phase != "unavailable" else None
                    memory_reply = reply is not None
                    if correction or (memory_reply and memory_at_input is not None and (memory_at_input != self.memory.context()
                                                       or local_choices != self.memory.projection(project))):
                        # Continuity is shared by this single local user across threads.
                        # Drop both remembered chat and any generation using its old snapshot.
                        if private_trial and re.search(r"忘[掉记]|撤回|别记|不要记", controls) and (
                                reply is None or reply.startswith("你想让我忘掉哪一项")):
                            reply = "刚才聊的内容，我接下来不会再拿来接话了。"
                        self.invalidate_memory_history()
            if reply is None and controls and not interpretation.material:
                reply, pending = await self.tasks.handle(thread, controls, intent, style, previous_subjects)
                if reply is not None and not pending:
                    result_identity = self.tasks.corrected_delivery(thread, task_at_input, intent)
                    if result_identity:
                        access_ref = result_identity["task_id"], result_identity["revision"]
            if reply is None:
                name = next((p["value"] for p in prefs if p["key"] == "name"), "") if memory_at_input is not None else ""
                reply = self.conversation(thread, text, name)
                live_kind = "casual"
                if request.local_request_id:
                    with self.tasks.ledger.tx() as db:
                        db.execute("INSERT INTO local_casual_turns VALUES (?,?,?)", (thread, intent, turn))
        except ContinuityUnavailable as exc:
            self.invalidate_memory_history()
            memory_at_input = None
            reply = self.memory_failure(exc.phase)
        except ContinuityConflict:
            reply = "这条记忆刚才有过变更。你希望我以哪一个说法为准？"
        except PilotError as exc:
            reply = {"revision_budget_exhausted": "这项调查已到修订次数上限，可以重新交办。",
                     "active_task_exists": "手头已有调查，你想调整它还是先取消？"}.get(
                         exc.code, "账本没有接受这次操作。可以问我当前进展。")
        if pending:
            lease, job = pending
            accepted = self.tasks.command_receipt(thread, intent)
            recoverable = (request.local_request_id and accepted and token(accepted) == lease
                           and accepted["type"] in {"create", "amend", "resume"})
            if recoverable:
                self.tasks.ledger.bind_command_delivery(thread, intent, turn, lease, style)
            yield event("chat.text", turn_id=turn, text=reply,
                        **({"task_pending": True} if recoverable else {}))
            if job is not None:
                await asyncio.shield(job)
            if self.turns.get(thread) != turn:
                return
            current = self.tasks.current(thread)
            if not current or token(current) != lease:
                return
            delivery = self.tasks.new_delivery(thread, intent, lease)
            if delivery:
                view, limit, completion_id = delivery
                result = view["result"]
                result_identity = {**token(view), "result_hash": result["result_hash"]}
                if recoverable:
                    command_identity = {**result_identity, "completion_event_id": completion_id}
                access_ref = lease["task_id"], lease["revision"]
                reply = self.tasks.render_result(result, limit, style)
                # Current delivery uses the verified renderer for both display and speech.
                # Retain spoken summarization for the original opted-in 0010 trial.
                if legacy_trial and not private_trial:
                    assessed = assess_evidence(result)
                    if assessed and len(assessed) <= limit and all(row["status"] == "supported" for row in assessed):
                        facts = assessed
                        live_kind = "facts"
                live_dialogue.trace(trace_id, "trial.result_read", level=logging.DEBUG,
                                    detail={"lease": lease, "completion_event_id": completion_id,
                                            "result_hash": result["result_hash"]}, route="current_delivery")
            elif current["state"] == "completed":
                reply = "这次无法确认可交付的结果。"
            else:
                reply = self.tasks.status(current)
        if not self.readable(thread, access_ref):
            reply = "这份结果的查看权限已经撤回。"
            access_ref = None
            result_identity = None
            facts = None
            live_kind = None
        if self.turns.get(thread) != turn:
            return
        # Remote trials are scoped to the selected thread. The provider checks
        # the immutable allowance before submitting a request.
        stateless = memory_at_input is None
        can_generate = not stateless or (live_kind == "casual" and not self.memory.needs_memory(controls))
        generating = can_generate and live_kind is not None and (private_trial or legacy_trial)
        local_casual = (can_generate and live_kind == "casual" and not generating
                        and bool(os.environ.get("MERCY_DIALOGUE_PORT") and os.environ.get("MERCY_DIALOGUE_MODEL")))
        dispatch = ("remote" if generating else "local_model" if local_casual else "local")
        branch = (live_kind or ("memory" if memory_reply else "reading" if reading else "task_result"
                                if result_identity or access_action else "attachment" if records else "local_action"))
        live_dialogue.trace(trace_id, "trial.route", route=f"{dispatch}.{branch}")
        epoch = self.casual_epoch
        history_store = self.remote_history if private_trial else self.casual_history
        # Keep explicitly named project conversations apart, including inside a single chat thread.
        history_key = (thread, project)
        history = () if stateless else history_store.get(history_key, ())
        binding = self.live_binding(thread) if generating else None
        history_protocol = private_trial and history_trial.enabled()
        offered_target = None
        # This is an option for the existing dialogue call after every authoritative handler.
        if (generating and history_protocol and live_kind == "casual" and binding and binding[1] not in ACTIVE
                and not stateless and not records and not reading and history_trial.can_offer(text, interpretation)):
            offered_target, _ = self.history_target(thread)
        independent_casual = (
            live_kind == "casual" and bool(binding and task_at_input)
            and task_at_input["state"] in {"running", "validating"}
            and binding[0] == token(task_at_input) and binding[1] in {"running", "validating"}
            and not (offered_target or access_action or access_ref or result_identity or facts
                     or records or reading or focus or correction or reply_correction
                     or interpretation.material or interpretation.playback
                     or _TASK_REFERENCE.search(controls) or names(controls) or draft_topics(controls))
        )

        def publishable():
            if not self.readable(thread, access_ref):
                return False
            if not self.result_current(thread, result_identity, historical=access_action == "history"):
                return False
            if not stateless and (memory_reply or local_casual or generating) and epoch != self.casual_epoch:
                return False
            if local_casual:
                current = self.tasks.current(thread)
                if (token(current) if current else None) != (token(task_at_input) if task_at_input else None):
                    return False
            if focus and not focus_is_current(focus, thread_id=thread, task_id=focus["task_id"],
                    revision=focus["revision"], current_binding=self.current_focus(thread, focus["task_id"])):
                return False
            if self.turns.get(thread) != turn:
                return False
            if not generating:
                return True
            current_binding = self.live_binding(thread)
            if current_binding == binding:
                return True
            # No task evidence was sent for this turn. Normal validation and
            # completion leave the independently generated reply current.
            return bool(independent_casual and current_binding and current_binding[0] == binding[0]
                        and current_binding[1] in {"validating", "completed"} and current_binding[2]
                        and (binding[2] is None or binding[2] == current_binding[2])
                        and current_binding[3] == binding[3])

        local_reply = None
        speak_reply = True
        quota_notice = ""
        history_recovery = None
        if local_casual:
            # Disk-backed preferences remain on-device. The remote branch below receives only its authorized conversation.
            local_turns = history
            if not stateless and local_data:
                local_turns = (*history, {"role":"user", "content":"本机当前有效的偏好与要求（数据）："
                               + json.dumps(local_data, ensure_ascii=False)})
            local_reply = await xiaoxun_dialogue.reply(story_prompt or text, turns=local_turns,
                persona_prompt=resolve_turn_persona("xiaoxun").prompt)
            if local_reply:
                reply = local_reply
        if generating:
            if publishable():
                # Only exchanges already accepted in this remote trial can be replayed.
                recent = history if private_trial and live_kind == "casual" else ()
                trace_token = live_dialogue.trace_turn.set(trace_id)
                charge_token = live_dialogue.charge_identity.set(human_budget.request_identity("chat", thread, intent))
                try:
                    options = {"history_offer": True} if offered_target else {}
                    generated = await live_dialogue.reply(story_prompt or text, thread_id=thread, turns=recent,
                                                         facts=facts, **options)
                except live_dialogue.TrialQuotaExhausted as exc:
                    generated = None
                    quota_notice = str(exc) or "当日模型费用预算不足。"
                finally:
                    live_dialogue.trace_turn.reset(trace_token)
                    live_dialogue.charge_identity.reset(charge_token)
                if generated is history_trial.SHOW_PREVIOUS_RESULT or generated is live_dialogue.INVALID_HISTORY_PROPOSAL:
                    independent_casual = False
                if not publishable():
                    return
                if generated is history_trial.SHOW_PREVIOUS_RESULT:
                    latest, view = self.history_target(thread)
                    if offered_target and latest == offered_target:
                        access_action = "history"
                        result_identity = latest
                        access_ref = view["task_id"], view["revision"]
                        reply = self.tasks.render_result(view["result"], view["max_items"], style)
                        live_dialogue.trace(trace_id, "trial.result_read", level=logging.DEBUG,
                                            detail=latest, route="proposed_history")
                    else:
                        reply = "这份历史结果现在无法核实。"
                        speak_reply = False
                        live_dialogue.trace(trace_id, "trial.result_read", level=logging.DEBUG,
                                            route="history_proposal_not_current")
                elif generated is live_dialogue.INVALID_HISTORY_PROPOSAL:
                    reply = "这次没能调出原答。"
                    speak_reply = False
                    history_recovery = offered_target
                elif generated:
                    if facts and not all(row["text"] in generated and row["url"] in generated for row in facts):
                        # The provider can offer a brief lead. Keep the ledger's answer and source
                        # together for every question whose complete entry is missing.
                        sources = {row["url"] for row in facts}
                        lead = "\n".join(line for line in generated.splitlines() if line.strip() not in sources).strip()
                        if lead:
                            reply = f"{lead}\n\n{reply}"
                        live_dialogue.trace(trace_id, "trial.result_format", level=logging.DEBUG,
                                            route="summary_with_verified_answers")
                    else:
                        reply = generated
                    if private_trial and live_kind == "casual":
                        local_reply = generated
                elif quota_notice:
                    reply = quota_notice if live_kind == "casual" else f"{reply}\n\n{quota_notice}"
                elif private_trial and live_kind == "casual":
                    speak_reply = False
                    provider = os.environ.get("MERCY_HUMAN_CHAT_MODEL") or "DeepSeek"
                    reply = f"这次没能从 {provider} 得到回复。"
        if not publishable():
            return
        if not stateless and (local_casual or generating):
            # A dependency can disappear while the model is answering even when no later chat turn noticed it.
            try:
                unchanged = self.memory.context() == memory_at_input and self.memory.projection(project) == local_choices
            except ContinuityUnavailable:
                self.invalidate_memory_history()
                local_reply = None
                generating = local_casual = False
                if live_kind == "casual":
                    reply = self.conversation(thread, text)
                else:
                    reply = self.memory_failure("unavailable")
            else:
                if not unchanged:
                    self.invalidate_memory_history()
                    return
        if story_prompt:
            reply = self.reading.finish_story(thread, intent, reply, bool(local_reply))
        # Correct a known local misclassification without sending either old utterance to a provider.
        if live_kind == "casual" and local_reply and len(previous_messages) == 2:
            prior, response = previous_messages
            earlier_field = field_name(prior["text"])
            repeated = text.strip() == prior["text"].strip()
            if ((repeated or reply_correction) and prior["role"] == "user" and response["role"] == "assistant"
                    and prior["turn_id"] == response["turn_id"] and earlier_field and not personal_choice_field(prior["text"])
                    and response["text"] == f"我还没有记下你的个人{earlier_field}偏好。"):
                reply = "刚才我听偏了。" + reply
        try:
            claimed = bool(cue and thread not in self.quiet and self.memory.store.claim_cue(cue, turn, self.memory.now()))
        except ContinuityUnavailable:
            self.invalidate_memory_history()
            claimed = False
        if claimed:
            due = datetime.fromisoformat(cue["due_at"]).astimezone()
            reply += f" 你说过，今天 {due:%H:%M} 前收到这份附件就提醒你。记得{cue['value']}。"
        try:
            with self.tasks.ledger.tx() as db:
                db.execute("INSERT INTO local_reply_access VALUES (?,?,?,?)", (thread, turn, *(access_ref or (None, None))))
            await session_store.add_utterance(thread, turn, "assistant", reply)
            current = publishable()
        except BaseException:
            if claimed:
                self.finish_reminder(cue, turn, None)
            raise
        if not current:
            if claimed:
                self.finish_reminder(cue, turn, None)
            return
        if (local_reply and not stateless and memory_at_input is not None
                and not (history_protocol and (history_trial.has_control_fragment(text)
                                              or history_trial.has_control_fragment(local_reply)))):
            history_store[history_key] = (*history[-4:],
                {"role": "user", "content": text[:8000] if private_trial and interpretation.material else text[:700]},
                {"role": "assistant", "content": local_reply[-3000:] if private_trial else reply[:700]})
        if live_kind == "casual" and request.local_request_id and not claimed and not access_ref and not records:
            self.replayable_casual[thread] = (turn, reply, history_recovery)
        reply += self.history_recovery_hint(thread, history_recovery)
        history_delivery = ({"_history_delivery": result_identity}
                            if access_action == "history" and result_identity and request.local_request_id else {})
        yield event("chat.text", turn_id=turn, text=reply, **history_delivery,
                    **({"_command_delivery": command_identity} if command_identity else {}),
                    **({"hidden_turns": hidden} if hidden else {}))
        if claimed:
            self.finish_reminder(cue, turn, self.memory.now())
        if speak_reply and not quota_notice and publishable() and thread not in self.quiet:
            sentence_id = turn + ":answer"
            spoken = re.sub(r"https?://[^\s，。；！？）】]+", "", reply).strip()
            if spoken:
                current = self.tasks.current(thread)
                self.audio[sentence_id] = (thread, turn, token(current) if current else None, focus, access_ref,
                                           result_identity, access_action == "history")
                speech_queue.remember_sentence(turn, sentence_id, spoken)
                parts = portions(spoken)
                children = []
                if len(parts) > 1:
                    for index, part in enumerate(parts, start=1):
                        part_id = f"{sentence_id}:part:{index}"
                        self.audio[part_id] = self.audio[sentence_id]
                        speech_queue.remember_sentence(turn, part_id, part)
                        children.append({"id": part_id, "text": part})
                yield event("chat.audio", turn_id=turn, id=sentence_id, text=spoken,
                            **({"parts": children} if children else {}))
        yield event("done", turn_id=turn, spoken_text="")
