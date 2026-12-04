"""Versioned, explicit user preferences and promises for the local Xiaoxun persona.

The caller owns the trusted scope, source event and the version observed when an
intent was formed. Old semantic-search hits do not enter this read path.
"""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path


class ContinuityConflict(ValueError):
    """A stale intent, conflicting replay, or invalid state transition."""


class ContinuityUnavailable(Exception):
    """phase distinguishes unreadable state, rejected writes and unconfirmed commit."""
    def __init__(self, phase):
        self.phase = phase
        super().__init__(phase)


_ACTIONS = {
    "preference": {"set", "forget"},
    "commitment": {"set", "complete", "cancel", "forget"},
}


class ContinuityStore:
    def __init__(self, path: Path | str, *, new_profile=True):
        self.path = Path(path)
        self._allow_create = new_profile
        self._ready = False
        try:
            self._initialize()
        except sqlite3.Error:
            # The task and chat stores can still start. Actual memory access will retry locally.
            pass

    def _initialize(self):
        # Use SQLite's no-create mode for resumes, including subsequent retries after a failed cold start.
        mode = "rwc" if self._allow_create else "rw"
        with closing(sqlite3.connect(self.path.absolute().as_uri() + "?mode=" + mode, uri=True, timeout=1)) as db:
            if not self._allow_create:
                columns = {row[1] for row in db.execute("PRAGMA table_info(xiaoxun_continuity)")}
                if not {"scope", "kind", "key", "version", "state", "value", "source_id", "source_text"} <= columns:
                    raise sqlite3.OperationalError("existing continuity store could not be identified")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS xiaoxun_continuity (
                    scope TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
                    version INTEGER NOT NULL, state TEXT NOT NULL, value TEXT NOT NULL,
                    source_id TEXT NOT NULL, source_text TEXT NOT NULL, due_at TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (scope, kind, key)
                );
                CREATE TABLE IF NOT EXISTS xiaoxun_attachment_cues (
                    scope TEXT NOT NULL, key TEXT NOT NULL, media_id TEXT NOT NULL,
                    sha256 TEXT NOT NULL, window_start TEXT NOT NULL,
                    claimed_version INTEGER, claimed_turn TEXT, emitted_at TEXT,
                    PRIMARY KEY (scope, key)
                );
                CREATE TABLE IF NOT EXISTS xiaoxun_continuity_receipts (
                    scope TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
                    source_id TEXT NOT NULL, digest TEXT NOT NULL,
                    PRIMARY KEY (scope, kind, key, source_id)
                );
            """)

        self._allow_create = False
        self._ready = True

    def _connect(self):
        if not self._ready:
            self._initialize()
        # A missing live database must not produce an empty replacement profile.
        db = sqlite3.connect(self.path.resolve().as_uri() + "?mode=rw", uri=True, timeout=1)
        db.row_factory = sqlite3.Row
        return db

    @contextmanager
    def _access(self, write=False):
        try:
            db = self._connect()
        except sqlite3.Error as exc:
            raise ContinuityUnavailable("not_written" if write else "unavailable") from exc
        try:
            try:
                yield db
            except sqlite3.Error as exc:
                if write:
                    try:
                        db.rollback()
                    except sqlite3.Error:
                        raise ContinuityUnavailable("uncertain") from exc
                raise ContinuityUnavailable("not_written" if write else "unavailable") from exc
            if write:
                try:
                    db.commit()
                except sqlite3.Error as exc:
                    raise ContinuityUnavailable("uncertain") from exc
        finally:
            db.close()

    def source_status(self, scopes, source_id):
        with self._access() as db:
            placeholders = ",".join("?" for _ in scopes)
            return [dict(row) for row in db.execute(f"""
                SELECT c.kind,c.state,c.source_id FROM xiaoxun_continuity_receipts r
                JOIN xiaoxun_continuity c USING(scope,kind,key)
                WHERE r.source_id=? AND r.scope IN ({placeholders})""", (source_id,*scopes))]

    def version(self, scope: str, kind: str, key: str) -> int:
        with self._access() as db:
            row = db.execute(
                "SELECT version FROM xiaoxun_continuity WHERE scope=? AND kind=? AND key=?",
                (scope, kind, key),
            ).fetchone()
        return row["version"] if row else 0

    def context(self, scope: str) -> dict:
        """Retrieve only active preferences and open promises for generation."""
        with self._access() as db:
            rows = db.execute(
                "SELECT * FROM xiaoxun_continuity WHERE scope=? AND state='active' "
                "ORDER BY kind, due_at IS NULL, due_at, key", (scope,)
            ).fetchall()
        return {
            "preferences": [dict(row) for row in rows if row["kind"] == "preference"],
            "commitments": [dict(row) for row in rows if row["kind"] == "commitment"],
        }

    def apply(self, scope: str, kind: str, key: str, *, action: str, value: str = "",
              source_id: str, source_text: str, expected_version: int,
              due_at: str | None = None, attachment: tuple[str, str] | None = None) -> dict:
        """Commit an explicit change. Identical retries return current state, even after forget."""
        if action not in _ACTIONS.get(kind, set()):
            raise ValueError("unsupported continuity action")
        if not all(isinstance(s, str) and s.strip() for s in (scope, key, source_id, source_text)):
            raise ValueError("missing continuity identity or source")
        if type(expected_version) is not int or expected_version < 0:
            raise ValueError("invalid continuity version")
        if action == "set" and not value.strip():
            raise ValueError("missing continuity value")
        if attachment and (not due_at or kind != "commitment" or action != "set"):
            raise ValueError("an attachment reminder needs an explicit deadline")
        window_start = None
        if due_at is not None:
            if kind != "commitment" or action != "set":
                raise ValueError("only open commitments have a due time")
            deadline = datetime.fromisoformat(due_at)
            if deadline.tzinfo is None:
                raise ValueError("commitment due time needs an explicit timezone")
            window_start = deadline.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc).isoformat()
            due_at = deadline.astimezone(timezone.utc).isoformat()

        identity = (scope, kind, key)
        digest = hashlib.sha256(json.dumps(
            [source_text, action, value, expected_version, due_at] + ([attachment] if attachment else []), ensure_ascii=False
        ).encode()).hexdigest()
        select = "SELECT * FROM xiaoxun_continuity WHERE scope=? AND kind=? AND key=?"
        with self._access(write=True) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(select, identity).fetchone()
            receipt = db.execute(
                "SELECT digest FROM xiaoxun_continuity_receipts "
                "WHERE scope=? AND kind=? AND key=? AND source_id=?", (*identity, source_id)
            ).fetchone()
            if receipt:
                if receipt["digest"] != digest:
                    raise ContinuityConflict("source event reused with different intent")
                return {**dict(row), "duplicate": True}
            version = row["version"] if row else 0
            if version != expected_version:
                raise ContinuityConflict("stale continuity version")
            if action in {"complete", "cancel"} and (not row or row["state"] != "active"):
                raise ContinuityConflict("no open commitment")
            state = {"set": "active", "forget": "forgotten", "complete": "completed", "cancel": "cancelled"}[action]
            # Erase previous content and quoted source at the authoritative read/write layer.
            # The tombstone still invalidates late work and is safe to replay.
            content = value if action == "set" else ""
            source = "" if action == "forget" else source_text
            db.execute("""
                INSERT INTO xiaoxun_continuity
                    (scope,kind,key,version,state,value,source_id,source_text,due_at,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(scope,kind,key) DO UPDATE SET
                    version=excluded.version,state=excluded.state,value=excluded.value,
                    source_id=excluded.source_id,source_text=excluded.source_text,
                    due_at=excluded.due_at,updated_at=excluded.updated_at
            """, (*identity, version + 1, state, content, source_id, source, due_at,
                  datetime.now(timezone.utc).isoformat()))
            if attachment:
                db.execute("""INSERT INTO xiaoxun_attachment_cues(scope,key,media_id,sha256,window_start)
                    VALUES(?,?,?,?,?)""", (scope, key, *attachment, window_start))
            elif kind == "commitment" and action == "set" and window_start:
                db.execute("UPDATE xiaoxun_attachment_cues SET window_start=? WHERE scope=? AND key=?",
                           (window_start, scope, key))
            elif kind == "commitment" and action in {"forget", "cancel", "complete"}:
                db.execute("DELETE FROM xiaoxun_attachment_cues WHERE scope=? AND key=?", (scope, key))
            db.execute(
                "INSERT INTO xiaoxun_continuity_receipts (scope,kind,key,source_id,digest) "
                "VALUES (?,?,?,?,?)", (*identity, source_id, digest)
            )
            return {**dict(db.execute(select, identity).fetchone()), "duplicate": False}

    def attachment_candidates(self, scope: str, now: datetime) -> list[dict]:
        stamp = now.astimezone(timezone.utc).isoformat()
        with self._access() as db:
            return [dict(row) for row in db.execute("""
                SELECT c.scope,c.key,c.value,c.version,c.due_at,a.sha256 FROM xiaoxun_continuity c
                JOIN xiaoxun_attachment_cues a ON a.scope=c.scope AND a.key=c.key
                WHERE c.scope=? AND c.kind='commitment' AND c.state='active'
                AND a.window_start<=? AND c.due_at>? AND a.claimed_version IS NOT c.version
                ORDER BY c.due_at,c.key""", (scope, stamp, stamp))]

    def claim_cue(self, cue, turn, now):
        stamp = now.astimezone(timezone.utc).isoformat()
        with self._access(write=True) as db:
            return db.execute("""UPDATE xiaoxun_attachment_cues
                SET claimed_version=?,claimed_turn=?,emitted_at=NULL WHERE scope=? AND key=?
                AND claimed_version IS NOT ? AND window_start<=? AND EXISTS (
                SELECT 1 FROM xiaoxun_continuity WHERE scope=? AND kind='commitment'
                AND key=? AND version=? AND state='active' AND due_at>?)""",
                (cue["version"],turn,cue["scope"],cue["key"],cue["version"],stamp,
                 cue["scope"],cue["key"],cue["version"],stamp)).rowcount == 1

    def finish_cue(self, cue, turn, emitted_at):
        with self._access(write=True) as db:
            if emitted_at is None:
                db.execute("""UPDATE xiaoxun_attachment_cues SET claimed_version=NULL,claimed_turn=NULL
                    WHERE scope=? AND key=? AND claimed_turn=? AND emitted_at IS NULL""",
                    (cue["scope"],cue["key"],turn))
            else:
                db.execute("""UPDATE xiaoxun_attachment_cues SET emitted_at=?
                    WHERE scope=? AND key=? AND claimed_turn=?""",
                    (emitted_at.astimezone(timezone.utc).isoformat(),cue["scope"],cue["key"],turn))
