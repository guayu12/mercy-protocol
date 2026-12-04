"""Opt-in, single-backend read-only task pilot. No model calls or tool writes.

SQLite is the control/dispatch/commit linearization point. Network work never
holds a transaction. Search excerpts are observations, not verified capabilities.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from typing import Literal
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.xiaoxun_sources import CONTEXT_CHANGED, DRAFT_ACCEPTANCE, is_draft_scope, validate_draft_questions


def enabled() -> bool:
    return os.environ.get("MERCY_TASK_PILOT", "0") == "1"


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Query(Contract):
    subject: str = Field(min_length=1, max_length=80)
    domain: str = Field(min_length=3, max_length=253)
    query: str = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def domain_name(self):
        if not re.fullmatch(r"[a-z0-9]+(?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9]+(?:[a-z0-9-]*[a-z0-9])?)+", self.domain):
            raise ValueError("domain must be a lowercase DNS name, without URL/path")
        return self


class TaskSpec(Contract):
    acceptance_kind: Literal["source_excerpt_collection_only", "official_draft_questions"] = "source_excerpt_collection_only"
    goal: str = Field(min_length=1, max_length=1000)
    queries: list[Query] = Field(min_length=1, max_length=5)
    max_items: int = Field(default=5, ge=1, le=5, strict=True)
    unknown_allowed: bool = True
    # These are executable pilot policy, not invented user quotations.
    constraints: list[Literal["official_sources_only", "no_register", "no_pay", "no_send", "no_login", "no_repository_mutation"]] = Field(
        default_factory=lambda: ["official_sources_only", "no_register", "no_pay", "no_send", "no_login", "no_repository_mutation"]
    )

    @model_validator(mode="after")
    def supported_scope(self):
        if self.acceptance_kind == DRAFT_ACCEPTANCE and not is_draft_scope([q.model_dump() for q in self.queries]):
            raise ValueError("official draft acceptance requires recognized questions on every official subject")
        subjects = [q.subject for q in self.queries]
        if len(set(subjects)) != len(subjects) or len(subjects) > self.max_items:
            raise ValueError("subjects must be unique and fit max_items")
        if not {"official_sources_only", "no_register", "no_pay", "no_send"} <= set(self.constraints):
            raise ValueError("pilot read-only constraints cannot be removed")
        for constraint in ("no_login", "no_repository_mutation"):
            if constraint not in self.constraints:
                self.constraints.append(constraint)
        return self


class TaskCommand(Contract):
    command_id: str = Field(min_length=1, max_length=128)
    action: Literal["create", "amend", "pause", "resume", "cancel", "status"]
    task_id: str | None = Field(default=None, max_length=128)
    expected_revision: int | None = Field(default=None, ge=1, strict=True)
    expected_control_version: int | None = Field(default=None, ge=1, strict=True)
    spec: TaskSpec | None = None

    @model_validator(mode="after")
    def fields_for_action(self):
        if self.action == "create":
            if self.spec is None or self.task_id is not None:
                raise ValueError("create needs spec, no task_id")
        elif not self.task_id:
            raise ValueError("task_id required")
        if self.action in {"amend", "pause", "resume", "cancel"}:
            if self.expected_revision is None or self.expected_control_version is None:
                raise ValueError("expected revision and control version required")
        if self.action == "amend" and self.spec is None:
            raise ValueError("amend needs replacement spec; protected constraints are inherited")
        if self.action not in {"create", "amend"} and self.spec is not None:
            raise ValueError("spec is only supported for create/amend")
        return self


class PilotError(Exception):
    def __init__(self, code: str, status: int = 409):
        self.code, self.status = code, status
        super().__init__(code)


ACTIVE = {"queued", "running", "validating", "paused", "waiting_resume", "blocked"}
EXECUTABLE = {"queued", "running", "validating"}


def token(task: dict) -> dict:
    return {k: task[k] for k in ("task_id", "revision", "run_epoch", "control_version")}


def valid(task: dict, lease: dict) -> bool:
    return token(task) == lease and task["state"] in EXECUTABLE


class TaskLedger:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.tx() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS pilot_tasks (
                    task_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pilot_events (
                    task_id TEXT NOT NULL, seq INTEGER NOT NULL, event_id TEXT UNIQUE NOT NULL,
                    body TEXT NOT NULL, PRIMARY KEY(task_id, seq));
                CREATE TABLE IF NOT EXISTS pilot_outputs (
                    output_id TEXT PRIMARY KEY, turn_id TEXT UNIQUE NOT NULL, task_id TEXT NOT NULL,
                    result_hash TEXT NOT NULL, body TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS pilot_outputs_result ON pilot_outputs(task_id,result_hash);
                CREATE TABLE IF NOT EXISTS pilot_history_deliveries (
                    thread_id TEXT NOT NULL, request_id TEXT NOT NULL, turn_id TEXT NOT NULL UNIQUE,
                    PRIMARY KEY(thread_id, request_id));
                CREATE TABLE IF NOT EXISTS pilot_command_deliveries (
                    thread_id TEXT NOT NULL, command_id TEXT NOT NULL, turn_id TEXT NOT NULL UNIQUE,
                    lease TEXT NOT NULL, style TEXT NOT NULL, PRIMARY KEY(thread_id, command_id));
                CREATE TABLE IF NOT EXISTS pilot_commands (
                    thread_id TEXT NOT NULL, command_id TEXT NOT NULL,
                    request_hash TEXT NOT NULL, response TEXT NOT NULL,
                    PRIMARY KEY(thread_id, command_id));
            """)

    @contextmanager
    def tx(self):
        db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _get(self, db, task_id, thread_id=None):
        row = db.execute("SELECT body FROM pilot_tasks WHERE task_id=?", (task_id,)).fetchone()
        if not row:
            raise PilotError("task_not_found", 404)
        task = json.loads(row["body"])
        if thread_id is not None and task["thread_id"] != thread_id:
            raise PilotError("task_not_found", 404)
        return task

    def _save(self, db, task):
        db.execute("INSERT INTO pilot_tasks VALUES (?, ?, ?) ON CONFLICT(task_id) DO UPDATE SET body=excluded.body",
                   (task["task_id"], task["thread_id"], canonical(task)))

    def _event(self, db, task, kind, data=None, lease=None):
        task["seq"] += 1
        event = {"event_id": uuid4().hex, **(lease or token(task)), "seq": task["seq"],
                 "type": kind, "state": task["state"], "at": time.time(), "data": data or {}}
        db.execute("INSERT INTO pilot_events VALUES (?, ?, ?, ?)",
                   (task["task_id"], event["seq"], event["event_id"], canonical(event)))
        return event

    def snapshot(self, thread_id, task_id):
        with self.tx() as db:
            return self._get(db, task_id, thread_id)

    def events(self, thread_id, task_id, after=0, *, public=False):
        with self.tx() as db:
            task = self._get(db, task_id, thread_id)
            if public and task.get("revoked_result_revisions"):
                raise PilotError("result_access_revoked", 403)
            return [json.loads(r[0]) for r in db.execute(
                "SELECT body FROM pilot_events WHERE task_id=? AND seq>? ORDER BY seq", (task_id, after))]

    def last_completion(self, thread_id, task_id=None):
        """Only a committed completion can provide historical viewing rights."""
        with self.tx() as db:
            if task_id:
                self._get(db, task_id, thread_id)
            return self._last_completion(db, thread_id, task_id)

    def _last_completion(self, db, thread_id, task_id):
        row = db.execute("""SELECT e.body FROM pilot_events e JOIN pilot_tasks t USING(task_id)
                WHERE t.thread_id=? AND (? IS NULL OR t.task_id=?)
                AND json_extract(e.body,'$.type')='completed' ORDER BY e.rowid DESC LIMIT 1""",
                (thread_id, task_id, task_id)).fetchone()
        return json.loads(row[0]) if row else None

    def revoke_result(self, thread_id, completion, command_id):
        with self.tx() as db:
            task = self._get(db, completion["task_id"], thread_id)
            revisions = task.setdefault("revoked_result_revisions", [])
            revision = completion["revision"]
            if revision not in revisions:
                revisions.append(revision)
                self._event(db, task, "result_access_revoked", {"result_revision": revision,
                                                                 "command_id": command_id})
                self._save(db, task)

    def history(self, thread_id, task_id):
        with self.tx() as db:
            task = self._get(db, task_id, thread_id)
            completion = self._last_completion(db, thread_id, task_id)
            if not completion:
                raise PilotError("no_completed_result", 404)
            return self._historical_view(db, task, completion)

    def _historical_view(self, db, task, completion):
        revision = completion["revision"]
        if revision in task.get("revoked_result_revisions", []):
            raise PilotError("result_access_revoked", 403)
        # Reconstruct from the original accepted lease and spec, including legacy databases.
        spec = next(s["spec"] for s in task["spec_history"] if s["revision"] == revision)
        update = task.get("evidence_update") or {}
        corrected = update.get("published_lease", update.get("collection_lease")) == token(completion)
        lease = update["lease"] if corrected else token(completion)
        historical = {**task, **lease, "state": "completed", "spec": spec}
        expected = self.build_result(historical)
        result = {"result_hash": digest(expected), **expected}
        accepted_hash = completion["data"]["result_hash"]
        if corrected:
            row = db.execute("""SELECT json_extract(body,'$.data.result_hash') FROM pilot_events
                WHERE task_id=? AND json_extract(body,'$.type')='source_review_finished'
                AND json_extract(body,'$.control_version')=? AND json_extract(body,'$.data.status')='changed'
                ORDER BY seq DESC LIMIT 1""", (task["task_id"], lease["control_version"])).fetchone()
            accepted_hash = row[0] if row else None
        historical["result"] = result
        validation = self._validation(historical, expected)
        if accepted_hash != result["result_hash"] or not all(validation["checks"].values()):
            raise PilotError("historical_result_unavailable", 409)
        return {**lease, "result": result, "validation": validation, "max_items": spec["max_items"]}

    def command(self, thread_id: str, command: TaskCommand, raw_text: str, *, prefix_lease=None):
        request_hash = digest({"command": command.model_dump(), "raw_text": raw_text})
        with self.tx() as db:
            if command.action == "status":
                return {"task_id": self._get(db, command.task_id, thread_id)["task_id"]}
            previous = db.execute("SELECT request_hash,response FROM pilot_commands WHERE thread_id=? AND command_id=?",
                                  (thread_id, command.command_id)).fetchone()
            if previous:
                if previous["request_hash"] != request_hash:
                    raise PilotError("command_id_conflict")
                return json.loads(previous["response"])
            source = {"id": command.command_id, "raw_text": raw_text, "kind": "user_command"}
            if prefix_lease is not None:
                current = self._get(db, command.task_id, thread_id)
                if command.action != "pause" or not valid(current, prefix_lease):
                    raise PilotError("stale_voice_capture")
                source["kind"] = "local_voice_prefix"
            application = None
            if command.action == "create":
                rows = db.execute("SELECT body FROM pilot_tasks WHERE thread_id=?", (thread_id,)).fetchall()
                if any(json.loads(r[0])["state"] in ACTIVE for r in rows):
                    raise PilotError("active_task_exists")
                spec = command.spec.model_dump()
                task = {"task_id": "t_" + uuid4().hex, "thread_id": thread_id,
                        "revision": 1, "run_epoch": 1, "control_version": 1, "seq": 0,
                        "state": "queued", "spec": spec, "sources": [source],
                        "spec_history": [{"revision": 1, "spec": spec, "source": source}],
                        "operations": {}, "result": None, "validation": None,
                        "policy": {"version": "pilot-excerpts-v1", "origin": "design_policy",
                                   "tools": ["tavily_raw"], "max_parallel": 2,
                                   "deadline_seconds": 30, "max_queries_per_revision": 5,
                                   "max_revisions": 5, "max_dispatches": 20}}
            else:
                task = self._get(db, command.task_id, thread_id)
                protective = command.action in {"pause", "cancel"}
                observed = {"revision": command.expected_revision, "control_version": command.expected_control_version}
                if protective:
                    # Identity/session were checked above; stale observations must not defeat protection.
                    if any(observed[k] > task[k] for k in observed):
                        raise PilotError("version_conflict")
                    before = {**token(task), "seq": task["seq"], "state": task["state"]}
                    noop = task["state"] in {"cancelled", "completed"} or (command.action == "pause" and task["state"] not in EXECUTABLE)
                    outcome = ("terminal_noop" if task["state"] in {"cancelled", "completed"} else "already_protected") if noop else "applied"
                    application = {"policy": "protective-current-v1", "observed": observed,
                                   "applied_from": before, "outcome": outcome}
                elif (task["revision"], task["control_version"]) != (command.expected_revision, command.expected_control_version):
                    raise PilotError("version_conflict")
                if task["state"] == "cancelled" and not protective:
                    raise PilotError("task_terminal")
                if command.action == "amend":
                    if task["state"] == "completed":
                        rows = db.execute("SELECT body FROM pilot_tasks WHERE thread_id=? AND task_id<>?",
                                          (thread_id, task["task_id"])).fetchall()
                        if any(json.loads(r[0])["state"] in ACTIVE for r in rows):
                            raise PilotError("active_task_exists")
                    if task["revision"] >= task["policy"]["max_revisions"]:
                        raise PilotError("revision_budget_exhausted")
                    spec = command.spec.model_dump()
                    old_scope = {(q["subject"], q["domain"]) for q in task["spec"]["queries"]}
                    if not {(q["subject"], q["domain"]) for q in spec["queries"]} <= old_scope:
                        raise PilotError("scope_expansion_not_supported")
                    if spec["max_items"] > task["spec"]["max_items"] or (spec["unknown_allowed"] and not task["spec"]["unknown_allowed"]):
                        raise PilotError("acceptance_relaxation_not_supported")
                    if task["spec"]["acceptance_kind"] == DRAFT_ACCEPTANCE and spec["acceptance_kind"] != DRAFT_ACCEPTANCE:
                        raise PilotError("acceptance_relaxation_not_supported")
                    # Unmodified execution prohibitions are never lost by replacement.
                    spec["constraints"] = list(dict.fromkeys(task["spec"]["constraints"] + spec["constraints"]))
                    task["revision"] += 1
                    task["spec"] = spec
                    task["spec_history"].append({"revision": task["revision"], "spec": spec, "source": source})
                    task["state"] = "queued"
                elif command.action == "pause":
                    if application["outcome"] == "applied":
                        task["state"] = "paused"
                elif command.action == "resume":
                    if task["state"] not in {"paused", "waiting_resume"}:
                        raise PilotError("not_resumable")
                    task["state"] = "queued"
                elif command.action == "cancel":
                    if application["outcome"] == "applied":
                        task["state"] = "cancelled"
                task["sources"].append(source)
                if application is None or application["outcome"] == "applied":
                    task["control_version"] += 1
                    task["run_epoch"] += 1
                    # Historical authority remains attached to its committed revision.
                    task["result"] = task["validation"] = None
            if command.action in {"cancel", "pause"}:
                for review in task.get("source_reviews", []):
                    if review["status"] == "pending":
                        review["status"] = "cancelled"
                        self._event(db, task, "source_review_cancelled", {"id":review["id"], "source":source})
            data = {"source": source, "in_flight": self._pending(task)}
            if application is not None:
                data["control_application"] = application
            receipt = self._event(db, task, command.action, data)
            self._save(db, task)
            response = {"task_id": task["task_id"], "command_receipt": receipt}
            db.execute("INSERT INTO pilot_commands VALUES (?, ?, ?, ?)",
                       (thread_id, command.command_id, request_hash, canonical(response)))
            return response

    @staticmethod
    def _pending(task):
        return [op_id for op_id, op in task["operations"].items() if op["status"] == "dispatched"]

    def recover(self):
        """Called once by the sole backend owner, before accepting requests.

        Never auto-replay queries. A lost read response is unknown, not success.
        """
        with self.tx() as db:
            for row in db.execute("SELECT body FROM pilot_tasks").fetchall():
                task = json.loads(row[0])
                for review in task.get("source_reviews", []):
                    if review["status"] == "pending":
                        review["status"] = "interrupted"
                        self._event(db, task, "source_review_interrupted", {"id":review["id"]})
                lost = self._pending(task)
                for op_id in lost:
                    task["operations"][op_id]["status"] = "response_unknown_after_restart"
                if lost:
                    self._event(db, task, "read_response_unknown", {"operations": lost, "replayed_tools": 0})
                if task["state"] in EXECUTABLE:
                    task["run_epoch"] += 1
                    task["control_version"] += 1
                    task["state"] = "waiting_resume"
                    task["result"] = task["validation"] = None
                    self._event(db, task, "recovery", {"replayed_tools": 0})
                self._save(db, task)

    def dispatch(self, lease, index):
        with self.tx() as db:
            task = self._get(db, lease["task_id"])
            if not valid(task, lease):
                return None
            op_id = f"{task['task_id']}:{task['revision']}:{task['run_epoch']}:{index}"
            if op_id in task["operations"]:
                return None
            reviews = task.get("source_reviews", [])
            if len(task["operations"]) + sum(r["pages"] for r in reviews) >= task["policy"]["max_dispatches"]:
                task["state"] = "blocked"
                self._event(db, task, "budget_exhausted")
                self._save(db, task)
                return None
            query = task["spec"]["queries"][index]
            task["operations"][op_id] = {"lease": lease, "query": query, "status": "dispatched", "index": index}
            task["state"] = "running"
            self._event(db, task, "tool_dispatched", {"operation_id": op_id, "query": query, "class": "read"})
            self._save(db, task)
            return op_id

    def observe(self, lease, op_id, observation):
        with self.tx() as db:
            task = self._get(db, lease["task_id"])
            op = task["operations"].get(op_id)
            if not op or op["lease"] != lease:
                raise PilotError("unknown_operation")
            if op["status"] == "observed":
                if op["observation"] != observation:
                    raise PilotError("observation_conflict")
                return False
            current = valid(task, lease)
            op.update(status="observed", observation=observation)
            self._event(db, task, "tool_observed" if current else "stale_observation",
                        {"operation_id": op_id, "observation": observation,
                         "disposition": "current" if current else "archive_only", "class": "read",
                         "external_write_effects": "none_by_tool_allowlist"}, lease=lease)
            self._save(db, task)
            return current

    def build_result(self, task):
        claims, evidence, unknowns = [], [], []
        update = task.get("evidence_update") or {}
        if update.get("lease") != token(task):
            update = {}
        collection = update.get("collection_lease", token(task))
        withdrawn = set(update.get("withdrawn_refs", []))
        for i, query in enumerate(task["spec"]["queries"]):
            ops = [o for o in task["operations"].values() if o["lease"] == collection and o["index"] == i]
            if len(ops) != 1 or ops[0]["status"] != "observed":
                raise PilotError("observations_incomplete")
            observation = ops[0]["observation"]
            if observation.get("error"):
                raise PilotError("tool_failed")
            subject = query["subject"]
            items = [item for item in observation["evidence"] if item["evidence_id"] not in withdrawn]
            evidence.extend(items)
            # Only verbatim observations are published; no model-authored capability claims.
            text = f"{subject}：检索摘录「{items[0]['excerpt']}」" if items else f"{subject}：本次检索未取得匹配域名的资料。"
            unknown = f"{subject}：尚未核验来源全文；摘要不足以确认所问事项，实际操作或表现未测试。"
            unknowns.append(unknown)
            claims.append({"subject": subject, "kind": "search_excerpt" if items else "unknown",
                           "text": text, "evidence_refs": [e["evidence_id"] for e in items],
                           "search_scope": query, "unknown": unknown})
        result = {"claims": claims, "evidence": evidence, "unknowns": unknowns,
                  "completion_scope": "source_excerpt_collection_only", "lease": token(task)}
        if task["spec"]["acceptance_kind"] == DRAFT_ACCEPTANCE:
            verification = validate_draft_questions(result)
            result["question_validation"] = verification
            if update:
                result["withdrawals"] = update["withdrawals"]
            result["completion_scope"] = {"full": "official_draft_questions_answered",
                                          "partial": "official_draft_questions_partially_answered",
                                          "collection_only": "source_excerpt_collection_only"}[verification["status"]]
            unknowns.clear()
            for claim in claims:
                missing = [row["question"] for row in verification["questions"]
                           if row["subject"] == claim["subject"] and row["status"] == "unknown"]
                claim["unknown"] = "缺少匹配的官方段落：" + "、".join(missing) if missing else ""
                if missing:
                    unknowns.append(f"{claim['subject']}：{claim['unknown']}")
        return result

    def candidate(self, lease):
        with self.tx() as db:
            task = self._get(db, lease["task_id"])
            if not valid(task, lease):
                return None
            try:
                result = self.build_result(task)
            except PilotError as e:
                task["state"] = "blocked"
                self._event(db, task, "blocked", {"reason": e.code})
                self._save(db, task)
                return None
            task["state"] = "validating"
            task["result"] = {"result_hash": digest(result), **result}
            self._event(db, task, "result_candidate", task["result"])
            self._save(db, task)
            return task["result"]

    def _validation(self, task, expected):
        lease = token(task)
        result_hash = digest(expected)
        checks = {"current_scope": True, "max_items": len(expected["claims"]) <= task["spec"]["max_items"],
                  "verbatim_evidence": task["result"] == {"result_hash": result_hash, **expected},
                  "snapshot_integrity": all(
                      e["snapshot_hash"] == digest(e["snapshot"])
                      and e["excerpt"] == e["snapshot"]["content"][:500]
                      for e in expected["evidence"]),
                  "unknown_policy": task["spec"]["unknown_allowed"], "read_only": True}
        validation = {"validator_id": "deterministic-excerpt-validator-v1", "lease": lease,
                      "result_hash": result_hash, "checks": checks,
                      "evidence_hashes": [e["snapshot_hash"] for e in expected["evidence"]],
                      "semantic_capability_validation": "not_performed"}
        if "question_validation" in expected:
            verification = expected["question_validation"]
            checks["unknown_policy"] = task["spec"]["unknown_allowed"] or verification["status"] == "full"
            validation["semantic_capability_validation"] = verification["status"]
            validation["question_validator_id"] = verification["validator_id"]
        return validation

    def validate(self, lease):
        with self.tx() as db:
            task = self._get(db, lease["task_id"])
            if not valid(task, lease) or task["state"] != "validating" or not task["result"]:
                return None
            expected = self.build_result(task)
            validation = self._validation(task, expected)
            task["validation"] = validation
            if not all(validation["checks"].values()):
                task["state"] = "blocked"
            self._event(db, task, "validation", validation)
            self._save(db, task)
            return validation

    def complete(self, lease):
        with self.tx() as db:
            task = self._get(db, lease["task_id"])
            return self._complete(db, task, lease)

    def _complete(self, db, task, lease):
        # Registration, final review, validation and publication use the same write lock.
        if any(r["status"] == "pending" and r["lease"] == lease for r in task.get("source_reviews", [])):
            return False
        if not valid(task, lease) or task["state"] != "validating":
            return False
        result, validation = task["result"], task["validation"]
        expected = self.build_result(task)
        if (not result or not validation or validation["lease"] != lease
                or not all(validation["checks"].values())
                or validation["result_hash"] != digest(expected)
                or result != {"result_hash": digest(expected), **expected}):
            raise PilotError("validation_mismatch")
        if "question_validation" in expected and validation != self._validation(task, expected):
            raise PilotError("validation_mismatch")
        task["state"] = "completed"
        self._event(db, task, "completed", {"result_hash": result["result_hash"],
                                            "completion_scope": result["completion_scope"]})
        self._save(db, task)
        return True

    def _latest_id(self, db, thread):
        row = db.execute("SELECT task_id FROM pilot_tasks WHERE thread_id=? ORDER BY rowid DESC LIMIT 1",
                         (thread,)).fetchone()
        return row[0] if row else None

    def begin_source_review(self, thread, ident, request_id):
        with self.tx() as db:
            task = self._get(db, ident, thread)
            if (self._latest_id(db, thread) != ident or task["state"] not in {"validating", "completed"}
                    or task["revision"] in task.get("revoked_result_revisions", [])):
                return "ineligible", []
            result = task["result"] or {}
            questions = [row for row in result.get("question_validation", {}).get("questions", [])
                         if row["status"] == "supported"]
            if not questions:
                return "ineligible", []
            expected = self.build_result(task)
            if result != {"result_hash":digest(expected), **expected}:
                raise PilotError("presentation_mismatch")
            # A validating candidate may be registered before its validation transaction.
            validation = self._validation(task, expected)
            if ((task["state"] == "completed" or task["validation"] is not None) and task["validation"] != validation
                    or not all(validation["checks"].values())):
                raise PilotError("presentation_mismatch")
            reviews = task.setdefault("source_reviews", [])
            if any(r["id"] == request_id or r["status"] == "pending" and r["lease"] == token(task) for r in reviews):
                return "already_requested", []
            pages = len({q["url"].partition("#")[0] for q in questions})
            revision = task["revision"]
            used = sum(op["lease"]["revision"] == revision for op in task["operations"].values())
            used += sum(r["pages"] for r in reviews if r["lease"]["revision"] == revision)
            if (used + pages > task["policy"]["max_queries_per_revision"]
                    or len(task["operations"]) + sum(r["pages"] for r in reviews) + pages > task["policy"]["max_dispatches"]):
                return "budget", []
            review = dict(id=request_id, lease=token(task), result_hash=result["result_hash"],
                          pages=pages, status="pending")
            reviews.append(review)
            self._event(db, task, "source_review_started", review)
            self._save(db, task)
            return "started", questions

    def review_is_active(self, thread, ident, request_id):
        with self.tx() as db:
            task = self._get(db, ident, thread)
            return (self._latest_id(db, thread) == ident and task["state"] in {"validating", "completed"}
                    and any(r["id"] == request_id and r["lease"] == token(task) and r["status"] == "pending"
                            for r in task.get("source_reviews", [])))

    def finish_source_review(self, thread, ident, request_id, observations):
        with self.tx() as db:
            task = self._get(db, ident, thread)
            review = next((r for r in task.get("source_reviews", []) if r["id"] == request_id), None)
            if not review or review["status"] not in {"pending", "cancelled"}:
                return "stale"
            result = task["result"] or {}
            current = (self._latest_id(db, thread) == ident and token(task) == review["lease"]
                       and result.get("result_hash") == review["result_hash"] and review["status"] == "pending")
            if not current:
                if review.get("late_observed"):
                    return "stale"
                review["late_observed"] = True
                if review["status"] == "pending":
                    review["status"] = "stale"
                self._event(db, task, "stale_source_review", {"id":request_id, "observations":observations}, lease=review["lease"])
                self._save(db, task)
                return "stale"
            supported = {q["evidence_id"]: q for q in result["question_validation"]["questions"] if q["status"] == "supported"}
            changed = []
            context_changed = set()
            seen = set()
            for ob in observations:
                ref = ob["evidence_id"]
                target = supported.get(ref)
                if (target is None or ref in seen or ob["url"] != target["url"]
                        or ob["previous_sha256"] != target["sha256"]):
                    raise PilotError("invalid_source_review")
                seen.add(ref)
                if ob["outcome"] == "changed":
                    if not ob.get("section_sha256") or not ob.get("page_sha256"):
                        raise PilotError("invalid_source_review")
                    changed.append(ref)
                    if ob.get("reason") == CONTEXT_CHANGED:
                        context_changed.add(ref)
            event = {"id":request_id, "observations":observations, "previous_lease":review["lease"],
                     "previous_result_hash":review["result_hash"]}
            if changed:
                reason = "pinned_paragraph_absent_from_observed_section"
                if context_changed:
                    reason = CONTEXT_CHANGED if len(context_changed) == len(changed) else "pinned_evidence_changed"
                event.update(previous_result=result, previous_validation=task["validation"], reason=reason,
                             withdrawn_refs=changed)
                prior = task.get("evidence_update", {})
                if prior.get("lease") != token(task):
                    prior = {}
                collection = prior.get("collection_lease", token(task))
                correction_of = []
                for output in self._outputs(db, ident, result["result_hash"]):
                    affected = [ref for ref in changed if ref in output["evidence_refs"]]
                    if affected:
                        correction_of.append({"output_id":output["output_id"], "turn_id":output["turn_id"],
                            "result_hash":output["result_hash"], "evidence_refs":affected, "facts":output["facts"],
                            "spoken_evidence_refs":[r for r in affected if r in output.get("spoken_evidence_refs", [])],
                            "questions":[{"subject":supported[r]["subject"], "question":supported[r]["question"]} for r in affected]})
                event["correction_of"] = correction_of
                task["control_version"] += 1
                task["evidence_update"] = {"lease":token(task), "collection_lease":collection, "correction_of":correction_of,
                    "withdrawn_refs":sorted(set(prior.get("withdrawn_refs", [])) | set(changed)),
                    "withdrawals":[*prior.get("withdrawals", []), *[
                        {**{key:supported[ref][key] for key in ("subject","question","url","sha256","evidence_id")},
                         **({"reason": CONTEXT_CHANGED} if ref in context_changed else {}),
                         **({"before_publication": True} if task["state"] == "validating" else {})}
                        for ref in changed]]}
                if task["state"] == "completed":
                    # Prepublication corrections can advance the collection lease before the first completion.
                    task["evidence_update"]["published_lease"] = token(self._last_completion(db, thread, ident))
                rebuilt = self.build_result(task)
                task["result"] = {"result_hash":digest(rebuilt), **rebuilt}
                task["validation"] = self._validation(task, rebuilt)
                if not all(task["validation"]["checks"].values()):
                    task["state"] = "blocked"
                event.update(result_hash=task["result"]["result_hash"], validation=task["validation"])
                status = "changed"
            else:
                status = ("unchanged" if seen == set(supported) and
                          all(ob["outcome"] == "unchanged" for ob in observations) else "inconclusive")
            review["status"] = status
            self._event(db, task, "source_review_finished", {**event, "status":status})
            if task["state"] == "validating" and task["validation"] is not None:
                self._complete(db, task, token(task))
            self._save(db, task)
            return status

    def fail(self, lease, reason):
        with self.tx() as db:
            task = self._get(db, lease["task_id"])
            if valid(task, lease):
                task["state"] = "blocked"
                self._event(db, task, "blocked", {"reason": reason})
                self._save(db, task)

    @staticmethod
    def _output_identity(output):
        return {key: output[key] for key in ("output_id", "turn_id", "thread_id", "task_id",
                                              "revision", "control_version", "run_epoch", "result_hash")}

    @staticmethod
    def _outputs(db, ident, result_hash):
        return [json.loads(row[0]) for row in db.execute(
            "SELECT body FROM pilot_outputs WHERE task_id=? AND result_hash=? ORDER BY rowid",
            (ident, result_hash))]

    def bind_command_delivery(self, thread, command_id, turn, lease, style):
        with self.tx() as db:
            db.execute("INSERT INTO pilot_command_deliveries VALUES (?,?,?,?,?)",
                       (thread, command_id, turn, canonical(lease), style))

    def command_delivery(self, thread, command_id):
        with self.tx() as db:
            row = db.execute("SELECT turn_id,lease,style FROM pilot_command_deliveries WHERE thread_id=? AND command_id=?",
                             (thread, command_id)).fetchone()
        return (row[0], json.loads(row[1]), row[2]) if row else None

    def command_output(self, thread, turn):
        """Read an issued work output only while its evidence and permission remain current."""
        with self.tx() as db:
            output = self._current_output(db, thread, turn)
            if not output or "command_id" not in output:
                return None
            return self._display_delivery(db, output), output["text_sha256"], output.get("recovered", False)

    def recovered_session_turns(self, thread):
        with self.tx() as db:
            rows = db.execute("""
                SELECT o.body FROM pilot_outputs o JOIN pilot_command_deliveries d ON o.turn_id=d.turn_id
                 WHERE d.thread_id=? AND json_extract(o.body, '$.recovered')=1
            """, (thread,))
            current, hidden = set(), set()
            for (body,) in rows:
                output = json.loads(body)
                task = self._get(db, output["task_id"], thread)
                if (task["state"] == "completed" and token(task) == token(output)
                        and task["revision"] not in task.get("revoked_result_revisions", [])
                        and task["result"]["result_hash"] == output["result_hash"]):
                    current.add(output["turn_id"])
                else:
                    hidden.add(output["turn_id"])
            return current, hidden

    def _display_delivery(self, db, output):
        task = self._get(db, output["task_id"], output["thread_id"])
        update = task.get("evidence_update", {})
        corrections = update.get("correction_of", []) if update.get("lease") == token(task) else []
        return {**self._output_identity(output), "receipt_key": output["display_key"],
                "corrections": corrections}

    def issue_output(self, thread, turn, text, *, history_request=None, history_identity=None,
                     command_id=None, command_identity=None, recovered=False):
        """Bind the final, persisted App reply only when it renders accepted task evidence."""
        with self.tx() as db:
            binding = db.execute("SELECT task_id,revision FROM local_reply_access WHERE thread=? AND turn=?",
                                 (thread, turn)).fetchone()
            if command_id is not None:
                origin = db.execute("SELECT lease FROM pilot_command_deliveries WHERE thread_id=? AND command_id=? AND turn_id=?",
                                    (thread, command_id, turn)).fetchone()
                if not origin or json.loads(origin[0]) != token(command_identity):
                    return None
                task = self._get(db, command_identity["task_id"], thread)
                completion = self._last_completion(db, thread, task["task_id"])
                if (self._latest_id(db, thread) != task["task_id"] or token(task) != token(command_identity)
                        or not completion or completion["event_id"] != command_identity["completion_event_id"]
                        or not task["result"] or task["result"]["result_hash"] != command_identity["result_hash"]):
                    return None
                if recovered and not binding:
                    db.execute("INSERT INTO local_reply_access VALUES (?,?,?,?)",
                               (thread, turn, task["task_id"], task["revision"]))
                    binding = (task["task_id"], task["revision"])
                existing = self._current_output(db, thread, turn)
                if existing:
                    if existing.get("command_id") != command_id:
                        return None
                    return self._display_delivery(db, existing)
            if not binding or not binding[0]:
                return None
            task = self._get(db, binding[0], thread)
            if (task["state"] != "completed" or task["revision"] != binding[1]
                    or binding[1] in task.get("revoked_result_revisions", [])):
                return None
            result = task["result"] or {}
            completion = None
            if history_request is not None:
                completion = self._last_completion(db, thread, None)
                if (not completion or completion["task_id"] != task["task_id"]
                        or self._latest_id(db, thread) != task["task_id"]
                        or completion["event_id"] != history_identity.get("completion_event_id", completion["event_id"])
                        or token(task) != token(history_identity)
                        or result["result_hash"] != history_identity["result_hash"]):
                    return None
            questions = result.get("question_validation", {}).get("questions", [])
            refs = [q["evidence_id"] for q in questions if q["status"] == "supported"
                    and q["url"] and q["url"] in text]
            if not completion and not refs and not (result.get("withdrawals") and "之前那条回答我收回" in text):
                return None
            update = task.get("evidence_update", {})
            corrections = update.get("correction_of", []) if update.get("lease") == token(task) else []
            output = {**token(task), "thread_id":thread, "turn_id":turn, "output_id":uuid4().hex,
                      "correction_of":[c["output_id"] for c in corrections],
                      "result_hash":result["result_hash"], "text_sha256":hashlib.sha256(text.encode()).hexdigest(), "evidence_refs":refs,
                      "display_key":uuid4().hex, "facts":{}}
            if completion:
                output["completion_event_id"] = completion["event_id"]
                db.execute("INSERT INTO pilot_history_deliveries VALUES (?,?,?)", (thread, history_request, turn))
            if command_id is not None:
                output.update(command_id=command_id, completion_event_id=command_identity["completion_event_id"],
                              recovered=recovered)
            db.execute("INSERT INTO pilot_outputs VALUES (?,?,?,?,?)", (output["output_id"], turn,
                       task["task_id"], result["result_hash"], canonical(output)))
            return {**self._output_identity(output), "receipt_key":output["display_key"],
                    "corrections":corrections}

    def history_delivery(self, thread, request_id):
        """Return the original presentation identity and text digest for an unconfirmed retry."""
        with self.tx() as db:
            row = db.execute("SELECT turn_id FROM pilot_history_deliveries WHERE thread_id=? AND request_id=?",
                             (thread, request_id)).fetchone()
            if not row:
                return None
            output = self._current_output(db, thread, row[0])
            if not output:
                raise PilotError("history_output_unavailable")
            if "displayed" in output["facts"]:
                raise PilotError("history_output_displayed")
            task = self._get(db, output["task_id"], thread)
            update = task.get("evidence_update", {})
            corrections = update.get("correction_of", []) if update.get("lease") == token(task) else []
            return {**self._output_identity(output), "receipt_key": output["display_key"],
                    "corrections": corrections}, output["text_sha256"]

    def _current_output(self, db, thread, turn):
        row = db.execute("SELECT body FROM pilot_outputs WHERE turn_id=?", (turn,)).fetchone()
        if not row:
            return None
        output = json.loads(row[0])
        task = self._get(db, output["task_id"], thread)
        if (task["state"] != "completed" or token(task) != token(output)
                or task["result"]["result_hash"] != output["result_hash"]
                or task["revision"] in task.get("revoked_result_revisions", [])
                or self._latest_id(db, thread) != task["task_id"]):
            raise PilotError("stale_output")
        if "completion_event_id" in output:
            latest = self._last_completion(db, thread, None)
            if not latest or latest["event_id"] != output["completion_event_id"]:
                raise PilotError("stale_output")
        return output

    def _save_output(self, db, output):
        db.execute("UPDATE pilot_outputs SET body=? WHERE output_id=?", (canonical(output), output["output_id"]))

    def bind_audio(self, thread, turn, sentence_id, spoken, audio_hash, duration_ms):
        with self.tx() as db:
            output = self._current_output(db, thread, turn)
            if not output:
                return None
            if output.get("audio_sha256") != audio_hash:
                task = self._get(db, output["task_id"], thread)
                questions = task["result"].get("question_validation", {}).get("questions", [])
                output.update(audio_sha256=audio_hash, audio_key=uuid4().hex, duration_ms=duration_ms,
                              spoken_sha256=hashlib.sha256(spoken.encode()).hexdigest(), sentence_id=sentence_id,
                              spoken_evidence_refs=[q["evidence_id"] for q in questions
                                  if q["evidence_id"] in output["evidence_refs"] and q["text"] in spoken])
                self._save_output(db, output)
            return {**self._output_identity(output), "audio_sha256":audio_hash, "sentence_id":sentence_id}

    def playback_key(self, thread, turn):
        with self.tx() as db:
            output = self._current_output(db, thread, turn)
            return output.get("audio_key") if output else None

    def acknowledge_output(self, receipt, *, superseded=False):
        with self.tx() as db:
            output = self._current_output(db, receipt["thread_id"], receipt["turn_id"])
            if superseded and (not output or "completion_event_id" not in output
                                    or receipt["stage"] != "displayed"):
                raise PilotError("superseded_turn")
            if not output or any(receipt[k] != v for k,v in self._output_identity(output).items()):
                raise PilotError("output_identity_mismatch")
            stage = receipt["stage"]
            fact = {"at":time.time()}
            if stage == "displayed":
                key = output["display_key"]
            elif stage in {"audio_progress", "audio_ended"}:
                key = output.get("audio_key")
                pos = receipt["position_ms"]
                duration = output.get("duration_ms", 0)
                if (not key or receipt["audio_sha256"] != output["audio_sha256"]
                        or receipt["sentence_id"] != output["sentence_id"]
                        or not pos or pos > duration + 100
                        or stage == "audio_ended" and abs(pos-duration) > 100):
                    raise PilotError("invalid_media_receipt")
                fact.update(position_ms=pos, duration_ms=duration, audio_sha256=output["audio_sha256"],
                            sentence_id=output["sentence_id"])
            else:
                raise PilotError("invalid_delivery_stage")
            if receipt["receipt_key"] != key:
                raise PilotError("invalid_delivery_key", 403)
            if stage not in output["facts"]:
                output["facts"][stage] = fact
                self._save_output(db, output)

    def present(self, thread_id, task_id, *, include_result=True):
        """Recheck at presentation; do not use cached candidate/event text."""
        with self.tx() as db:
            task = self._get(db, task_id, thread_id)
            if include_result and task["revision"] in task.get("revoked_result_revisions", []):
                raise PilotError("result_access_revoked", 403)
            completed = task["state"] == "completed"
            draft_contract = task["spec"]["acceptance_kind"] == DRAFT_ACCEPTANCE
            committed = task["result"] if completed else None
            result = committed if include_result else None
            if completed and (include_result or draft_contract):
                expected = self.build_result(task)
                if committed != {"result_hash": digest(expected), **expected}:
                    raise PilotError("presentation_mismatch")
                if "question_validation" in expected and task["validation"] != self._validation(task, expected):
                    raise PilotError("presentation_mismatch")
            outcome = {}
            if completed and draft_contract:
                outcome["answer_status"] = task["validation"]["semantic_capability_validation"]
            outputs = self._outputs(db, task_id, result["result_hash"]) if result else []
            delivery = [{**self._output_identity(o), "evidence_refs":o["evidence_refs"], "facts":o["facts"],
                         "correction_of":o["correction_of"], "text_sha256":o["text_sha256"]}
                        for o in outputs]
            update = task.get("evidence_update", {})
            return {**token(task), **outcome, "seq": task["seq"], "state": task["state"],
                    "goal": task["spec"]["goal"], "constraints": task["spec"]["constraints"],
                    "acceptance_kind": task["spec"]["acceptance_kind"],
                    "presentation_requires_client_version_gate": True,
                    "delivery_kind": "result_snapshot" if include_result else "control_status_only",
                    "in_flight_reads": self._pending(task), "result": result,
                    # Preserve the exact hashed bytes across Python/JS numeric encodings.
                    "result_canonical": canonical({k: v for k, v in result.items() if k != "result_hash"}) if result else None,
                    "validation": task["validation"] if result else None,
                    "delivery_facts":delivery,
                    "corrections":update.get("correction_of", []) if result and update.get("lease") == token(task) else [],
                    "displayed":True if any("displayed" in o["facts"] for o in outputs) else None,
                    "spoken":True if any("audio_ended" in o["facts"] for o in outputs) else None}


def normalize(raw, query, op_id):
    """Accept only exact authorized hosts, bounded plain excerpts, no answer field."""
    if not isinstance(raw, dict) or raw.get("error"):
        return {"error": "search_failed", "evidence": []}
    evidence = []
    for i, row in enumerate(raw.get("results", [])[:3]):
        if not isinstance(row, dict):
            continue
        url, excerpt = row.get("url"), row.get("content")
        if not isinstance(url, str) or not isinstance(excerpt, str) or not excerpt.strip():
            continue
        try:
            parsed = urlsplit(url)
            if (parsed.scheme != "https" or parsed.hostname != query["domain"]
                    or parsed.username or parsed.password or parsed.port not in (None, 443)):
                continue
        except ValueError:
            continue
        snapshot = {"url": url[:2048], "content": excerpt[:12000]}
        evidence.append({"evidence_id": f"{op_id}:E{i}", "url": snapshot["url"],
                         "locator": f"search.results[{i}].content[0:500]",
                         "excerpt": snapshot["content"][:500], "snapshot": snapshot,
                         "snapshot_hash": digest(snapshot), "observed_at": time.time(),
                         "source_kind": "search_provider_excerpt"})
    return {"evidence": evidence}


async def existing_search(query):
    from core.agent.search import tavily_raw
    return await tavily_raw(f"site:{query['domain']} {query['subject']} {query['query']}", {})


def _claim_owner(path: Path) -> sqlite3.Connection:
    # Keep the reservation in a separate SQLite file so ledger reads and writes
    # continue normally. SQLite releases it on close or process termination.
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_nlink > 1:
        raise PilotError("task_database_alias")
    owner_path = path.with_name(path.name + ".owner.sqlite3")
    if owner_path.is_symlink() or (owner_path.exists() and owner_path.stat().st_nlink > 1):
        raise PilotError("task_owner_file_alias")
    owner = sqlite3.connect(owner_path, timeout=0, isolation_level=None, check_same_thread=False)
    try:
        owner.execute("BEGIN IMMEDIATE")
    except sqlite3.Error as error:
        owner.close()
        # Python 3.10 does not expose sqlite_errorname.
        name = getattr(error, "sqlite_errorname", None)
        if name in {"SQLITE_BUSY", "SQLITE_LOCKED"} or (
            name is None and str(error) in {"database is locked", "database table is locked"}
        ):
            raise PilotError("task_owner_busy") from error
        raise
    return owner


class TaskPilot:
    def __init__(self, path, search=None, timeout=30):
        path = Path(path).resolve()
        self._owner = _claim_owner(path)
        try:
            self.ledger = TaskLedger(path)
        except BaseException:
            self._owner.close()
            raise
        self._closing = False
        self.search = search or existing_search
        self.timeout = timeout
        self.jobs = {}
        self.slots = asyncio.Semaphore(2)

    async def submit(self, thread_id, command, raw_text):
        if self._closing:
            raise PilotError("task_owner_closed", 503)
        response = self.ledger.command(thread_id, command, raw_text)
        task = self.ledger.snapshot(thread_id, response["task_id"])
        lease = token(task)
        key = canonical(lease)
        if task["state"] == "queued" and key not in self.jobs:
            job = asyncio.create_task(self.run(lease, task["spec"]))
            self.jobs[key] = job
            def finished(done):
                self.jobs.pop(key, None)
                if not done.cancelled() and done.exception() is not None:
                    self.ledger.fail(lease, "worker_failed")
            job.add_done_callback(finished)
        return response

    async def run(self, lease, spec):
        if self._closing:
            raise PilotError("task_owner_closed", 503)
        deadline = asyncio.get_running_loop().time() + self.timeout

        async def read(index, query):
            async with self.slots:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    self.ledger.fail(lease, "deadline_exceeded")
                    return
                op_id = self.ledger.dispatch(lease, index)
                if op_id is None:
                    return
                try:
                    raw = await asyncio.wait_for(self.search(query), timeout=remaining)
                    observation = normalize(raw, query, op_id)
                except asyncio.CancelledError:
                    raise  # persisted dispatched read will be reconciled on recovery
                except Exception:
                    observation = {"error": "search_failed_or_timed_out", "evidence": []}
                self.ledger.observe(lease, op_id, observation)
        await asyncio.gather(*(read(i, q) for i, q in enumerate(spec["queries"])))
        if self.ledger.candidate(lease) is not None:
            await asyncio.to_thread(self.ledger.validate, lease)
            await asyncio.to_thread(self.ledger.complete, lease)

    async def close(self):
        self._closing = True
        jobs = list(self.jobs.values())
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        self.jobs.clear()
        self._owner.close()
