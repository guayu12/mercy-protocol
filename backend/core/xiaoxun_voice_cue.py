"""Short-lived capture identity. A recognized protection is owned solely by TaskLedger."""
from dataclasses import dataclass
import re
from time import monotonic
from uuid import uuid4

from core.task_pilot import EXECUTABLE, PilotError, TaskCommand, token


# An active TaskPilot investigation authorizes reads. A request to withhold sending targets a different action.
_READ_STOP = re.compile(
    r"(?:(?:嗯+|那个|那個|小寻|小尋|我先说一句|我先說一句|等一下|等会儿|等等|我想了想|我改主意了|还是|還是|你|这件事|這件事)[\s，,。.!！、…]*)*"
    r"(?:先别|先別|暂时别|暫時別)(?:继续查|繼續查|查)(?:了)?[\s，,。.!！…]*"
)


def stop_prefix(text):
    return bool(_READ_STOP.fullmatch(text.strip()))


@dataclass
class Capture:
    ident: str
    turn: str | None
    lease: dict
    expires: float
    consumed: bool = False
    samples: int = 0


class VoiceCues:
    def __init__(self, companion):
        self.companion = companion
        self.captures = {}

    def open(self, thread):
        now = monotonic()
        self.captures = {key: c for key, c in self.captures.items() if c.expires > now and key != thread}
        task = self.companion.tasks.current(thread)
        if not task or task["state"] not in EXECUTABLE:
            return None
        c = Capture(uuid4().hex, self.companion.turns.get(thread), token(task), now + 15)
        self.captures[thread] = c
        return c.ident

    def close(self, thread, ident):
        c = self.captures.get(thread)
        if c and c.ident == ident:
            del self.captures[thread]

    def current(self, thread, ident):
        c = self.captures.get(thread)
        if c and c.ident == ident and c.expires > monotonic() and self.companion.turns.get(thread) == c.turn:
            return c
        return None

    def reserve_sample(self, thread, ident):
        capture = self.current(thread, ident)
        if not capture or capture.consumed or capture.samples >= 2:
            return False
        capture.samples += 1
        return True

    def accept(self, thread, ident, text):
        c = self.current(thread, ident)
        if not c or c.consumed or not stop_prefix(text):
            return False
        c.consumed = True
        lease = c.lease
        command = TaskCommand(command_id="voice-"+ident, action="pause", task_id=lease["task_id"],
                              expected_revision=lease["revision"], expected_control_version=lease["control_version"])
        try:
            self.companion.tasks.ledger.command(thread, command, text, prefix_lease=lease)
        except PilotError as exc:
            if exc.code == "stale_voice_capture":
                return False
            raise
        return True
