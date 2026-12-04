import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.task_pilot import PilotError, TaskCommand, TaskLedger, TaskPilot, TaskSpec


CHILD = """
import asyncio, sys
from core.task_pilot import TaskPilot
pilot = TaskPilot(sys.argv[1])
pilot.ledger.recover()
print('ready', flush=True)
input()
asyncio.run(pilot.close())
"""


@pytest.mark.parametrize("termination", ["normal", "hard_exit"])
def test_subprocess_owner_can_only_be_replaced_after_exit(tmp_path, termination):
    path = tmp_path / "nested" / "tasks.db"
    backend = Path(__file__).resolve().parents[1]
    owner = subprocess.Popen(
        [sys.executable, "-B", "-c", CHILD, str(path)], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, text=True, cwd=backend,
        env={**os.environ, "PYTHONPATH": str(backend)},
    )
    try:
        assert owner.stdout.readline().strip() == "ready"
        ledger = TaskLedger(path)
        spec = TaskSpec(goal="只查官方", queries=[{"subject":"A","domain":"a.example","query":"测试"}])
        command = TaskCommand(command_id="once", action="create", spec=spec)
        task_id = ledger.command("test", command, "核对 A")["task_id"]
        before = ledger.snapshot("test", task_id)
        assert before["state"] == "queued"
        with pytest.raises(PilotError, match="task_owner_busy"):
            TaskPilot(path)
        assert ledger.snapshot("test", task_id) == before
        if termination == "normal":
            owner.communicate("\n",timeout=5)
            assert owner.returncode == 0
        else:
            owner.kill()
            owner.wait(timeout=5)
            assert owner.returncode != 0
        successor = TaskPilot(path)
        successor.ledger.recover()
        assert successor.ledger.snapshot("test", task_id)["state"] == "waiting_resume"
        asyncio.run(successor.close())
        with pytest.raises(PilotError, match="task_owner_closed"):
            asyncio.run(successor.submit("test",command,"迟到"))
        asyncio.run(successor.close())
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=5)
