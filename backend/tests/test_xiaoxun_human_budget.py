from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
import time

from datetime import datetime

import pytest

from core import xiaoxun_human_budget as budget


def issue(directory, legacy_cents=248):
    path = directory / "policy.json"
    path.write_text(json.dumps({"version": 1, **budget.FLOORS, "legacy_cents": legacy_cents}))
    budget.initialize(path)
    budget.prepare_daily(path, [], manifest_sha256="a" * 64)
    return path


def test_cost_rounds_up_for_standard_cache_writes_and_long_context():
    assert budget.openai_reservation_cents(1, 1) == 1
    assert budget.openai_reservation_cents(1_998, 1) == 1
    assert budget.openai_reservation_cents(1_999, 1) == 2
    assert budget.openai_reservation_cents(272_000, 100) == 137
    assert budget.openai_reservation_cents(272_001, 100) == 273


@pytest.mark.parametrize("in_tokens,out_tokens", [
    (True, 1), (1, False), (-1, 20), (0, 20), (922_001, 1), (1, 128_001), (1.1, 10),
])
def test_invalid_request_never_occupies_slot(tmp_path, in_tokens, out_tokens):
    path = issue(tmp_path)
    with pytest.raises(budget.BudgetUnavailable):
        budget.text_cost_micros("gpt-6.2-sol", in_tokens, out_tokens)
    assert budget.status(path)["openai"] == 0


def test_same_book_across_providers_and_reopen(tmp_path):
    path = issue(tmp_path)
    assert budget.reserve(path, "stepfun", "signal") == 1
    assert budget.reserve_micros(path, "openai", "answer", budget.text_cost_micros("gpt-6.2-sol", 8_000, 1_000)) == 2
    assert budget.reserve(path, "deepseek", "dialogue") == 3
    with pytest.raises(budget.AlreadyReserved):
        budget.reserve(path, "stepfun", "signal")
    with pytest.raises(budget.BudgetUnavailable):
        budget.reserve(path, "openai")
    totals = budget.status(path)
    assert (totals["stepfun"], totals["deepseek"], totals["openai"], totals["reserved_micros"]) == (1, 1, 1, 90_000)


def test_daily_policy_accepts_501st_openai_and_2001st_deepseek(tmp_path):
    path = issue(tmp_path)
    for provider, n in (("openai", 501), ("deepseek", 2001)):
        for slot in range(n):
            budget.reserve_micros(path, provider, f"request:{slot}", 15)
    assert budget.status(path)["openai"] == 501
    assert budget.status(path)["deepseek"] == 2001


def test_pacific_boundaries_use_real_23_and_25_hour_dates():
    bounds = [budget._windows(datetime.fromisoformat(day).timestamp()) for day in
              ("2026-03-08T08:00:00+00:00", "2026-11-01T07:00:00+00:00",
               "2026-12-04T07:59:59+00:00", "2026-12-04T08:00:00+00:00")]
    assert [(end-start)/3600 for _,start,end in bounds[:2]] == [23, 25]
    assert [day for day, _, _ in bounds[2:]] == ["2026-12-03", "2026-12-04"]


def test_shared_money_race_serializes_different_providers(tmp_path):
    path = issue(tmp_path)
    budget.reserve_micros(path, "deepseek", "baseline", budget.MICROS_LIMIT-30_000)

    def compete(index):
        try:
            return budget.reserve_micros(path, "openai", str(index), 30_000) if index % 2 else budget.reserve(path, "stepfun", str(index))
        except budget.BudgetExhausted:
            return None

    with ThreadPoolExecutor(8) as workers:
        results = list(workers.map(compete, range(12)))
    assert sum(slot is not None for slot in results) == 1
    assert budget.status(path)["reserved_cents"] == 3_000


def test_fixed_and_variable_rows_with_invalid_fees_fail_closed(tmp_path):
    path = issue(tmp_path)
    with sqlite3.connect(path.with_name("budget.sqlite3")) as con:
        con.executemany("INSERT INTO reservations(provider,cents,created) VALUES (?,?,?)",
                        [("openai", 0, time.time()), ("openai", 2, time.time())])
    with pytest.raises(budget.BudgetUnavailable):
        budget.reserve_micros(path, "openai", "valid", 15)
