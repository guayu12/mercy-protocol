from concurrent.futures import ThreadPoolExecutor

import pytest

from core.xiaoxun_continuity import ContinuityConflict, ContinuityStore


def test_preference_correct_forget_and_late_arrivals(tmp_path):
    db = tmp_path / "continuity.db"
    s = ContinuityStore(db)
    key = ("local:xiaoxun", "preference", "verbosity")

    def write(source, version, action, value):
        return s.apply(*key, source_id=source, expected_version=version, action=action,
                       value=value, source_text="用户原话 " + value)

    write("turn-1", 0, "set", "喜欢详细")
    write("turn-2", 1, "set", "请简短")
    s = ContinuityStore(db)
    prefs = s.context(key[0])["preferences"]
    assert [(p["value"], p["source_text"]) for p in prefs] == [("请简短", "用户原话 请简短")]
    assert s.context("other-user:xiaoxun")["preferences"] == []
    write("turn-3", 2, "forget", "")
    assert s.context(key[0])["preferences"] == []
    replay = write("turn-1", 0, "set", "喜欢详细")
    assert replay["duplicate"] and replay["state"] == "forgotten"
    assert replay["value"] == replay["source_text"] == ""
    with pytest.raises(ContinuityConflict, match="stale"):
        write("late-output", 2, "set", "请简短")
    with pytest.raises(ContinuityConflict, match="reused"):
        write("turn-3", 3, "set", "新请求")
    assert write("turn-4", 3, "set", "重新记住")["version"] == 4


def test_commitment_due_defer_reopen_and_cancel(tmp_path):
    path = tmp_path / "state.db"
    s = ContinuityStore(path)
    key = ("local:xiaoxun", "commitment", "read-results")
    args = dict(source_text="下次回来接着读", value="接着读", expected_version=0,
                source_id="turn1", action="set", due_at="2026-12-04T09:00:00+08:00")
    first = s.apply(*key, **args)
    assert first["due_at"] == "2026-12-04T01:00:00+00:00"
    s = ContinuityStore(path)
    assert s.context(key[0])["commitments"][0]["source_id"] == "turn1"
    assert s.apply(*key, **args)["duplicate"]
    update = dict(args, source_id="turn2", expected_version=1, due_at="2026-12-06T09:00:00+08:00")
    assert s.apply(*key, **update)["version"] == 2
    assert len(s.context(key[0])["commitments"]) == 1
    with pytest.raises(ContinuityConflict):
        s.apply(*key, action="complete", source_id="late", source_text="完成", expected_version=1)
    s.apply(*key, action="cancel", source_id="turn3", source_text="不用再看", expected_version=2)
    assert s.context(key[0])["commitments"] == []
    with pytest.raises(ContinuityConflict):
        s.apply(*key, action="complete", source_id="late2", source_text="完成", expected_version=3)
    with pytest.raises(ValueError, match="timezone"):
        s.apply(*key, **dict(update, due_at="2026-12-04"))


def test_racing_writers_commit_only_one_change(tmp_path):
    s = ContinuityStore(tmp_path / "state.db")
    def attempt(i):
        try:
            s.apply("me", "preference", "tone", source_id=str(i), source_text="我的口味",
                    action="set", value=str(i), expected_version=0)
            return True
        except ContinuityConflict:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, [1, 2])) == [False, True]
    assert s.version("me", "preference", "tone") == 1
