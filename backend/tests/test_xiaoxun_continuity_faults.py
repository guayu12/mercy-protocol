import sqlite3

import pytest

from core.xiaoxun_continuity import ContinuityStore, ContinuityUnavailable


def save(store, ident):
    return store.apply("personal", "commitment", ident, action="set", value="复核清单",
                       source_id=ident, source_text="明天复核清单。", expected_version=0)


def test_missing_live_file_does_not_create_an_empty_profile(tmp_path):
    path = tmp_path / "continuity.db"
    store = ContinuityStore(path)
    save(store, "first")
    backup = path.with_suffix(".saved")
    path.rename(backup)
    with pytest.raises(ContinuityUnavailable) as exc:
        store.context("personal")
    assert exc.value.phase == "unavailable"
    assert not path.exists()
    backup.rename(path)
    assert store.context("personal")["commitments"][0]["source_id"] == "first"


def test_rejected_transaction_has_no_receipt(tmp_path):
    store = ContinuityStore(tmp_path / "continuity.db")
    with sqlite3.connect(store.path) as db:
        db.execute("""CREATE TRIGGER deny BEFORE INSERT ON xiaoxun_continuity_receipts
                      BEGIN SELECT RAISE(ABORT, 'fixture refused receipt'); END""")
    with pytest.raises(ContinuityUnavailable) as exc:
        save(store, "rejected")
    assert exc.value.phase == "not_written"
    assert store.source_status(["personal"], "rejected") == []
    assert store.context("personal")["commitments"] == []


def test_loss_after_real_commit_reports_unknown_then_reconciles(tmp_path, monkeypatch):
    store = ContinuityStore(tmp_path / "continuity.db")

    class LostAck(sqlite3.Connection):
        def commit(self):
            super().commit()
            raise sqlite3.OperationalError("lost acknowledgement")

    def open_test_connection():
        db = sqlite3.connect(store.path, factory=LostAck)
        db.row_factory = sqlite3.Row
        return db

    with monkeypatch.context() as m:
        m.setattr(store, "_connect", open_test_connection)
        with pytest.raises(ContinuityUnavailable) as exc:
            save(store, "uncertain")
    assert exc.value.phase == "uncertain"
    assert store.source_status(["personal"], "uncertain") == [
        {"kind": "commitment", "state": "active", "source_id": "uncertain"}
    ]
    assert save(store, "uncertain")["duplicate"]
    assert len(store.context("personal")["commitments"]) == 1
