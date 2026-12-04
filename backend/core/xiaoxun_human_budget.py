"""Shared model reservations, grouped by America/Los_Angeles calendar day."""
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from threading import Lock
import time
from zoneinfo import ZoneInfo
from uuid import uuid4

POLICY = Path("docs/tasks/MERCY-0048/coord/human-budget/policy.json")
ORIGINAL = {
    "deepseek": Path("docs/tasks/MERCY-0013/app-author/quota-human/permit.json"),
    "stepfun": Path("docs/tasks/MERCY-0026/author/quota-human/permit.json"),
}
# These original human slots, and only these, are included in the protected baseline.
LEGACY_SLOTS = {"deepseek": {14, 15, 16, *range(31, 48), *range(67, 147)},
                "stepfun": {24, *range(48, 67)}}
COST = {"deepseek": 1, "stepfun": 3}
LEGACY_COUNT_CEILING = 2000
CENTS_LIMIT = 3000
MICROS_PER_CENT = 10_000
MICROS_LIMIT = CENTS_LIMIT * MICROS_PER_CENT
PACIFIC = ZoneInfo("America/Los_Angeles")
TEXT_RATES = {
    "deepseek-flash": (1_000_000, 384_000, (3, 12), (3, 12)),
    "deepseek-v4-pro": (1_000_000, 384_000, (14, 40), (14, 40)),
    "gpt-6.1-terra": (922_000, 128_000, (25, 50), (50, 100)),
    "gpt-6.2-sol": (922_000, 128_000, (50, 100), (100, 150)),
    "gpt-6.2-astra": (922_000, 128_000, (200, 400), (400, 600)),
    "gpt-6-luna": (922_000, 128_000, (3, 5), (5, 8)),
    "gemini-3.8-flash": (1_048_576, 65_536, (15, 75), (15, 75)),
}
# Historic grants remain executable by older binaries. Existing reservations are non-refundable.
FLOORS = {"legacy_deepseek": 127, "legacy_stepfun": 27, "legacy_cents": 248}


class BudgetUnavailable(Exception):
    pass


class AlreadyReserved(Exception):
    pass


class BudgetExhausted(Exception):
    pass


class RequestCharges:
    """Different child sends of one client turn retain distinct business identities."""
    def __init__(self, thread, request_id):
        self.identity = request_identity("app", thread, request_id)
        self.counts = {}
        self.lock = Lock()

    def next(self, provider, body):
        digest = hashlib.sha256(body).hexdigest()
        key = provider, digest
        with self.lock:
            occurrence = self.counts.get(key, 0) + 1
            self.counts[key] = occurrence
        return f"{self.identity}:{digest}:{occurrence}"


sdk_scope = ContextVar("mercy_sdk_scope", default=None)


def sdk_identity(provider, body):
    scope = sdk_scope.get()
    return scope.next(provider, body) if scope else "sdk:" + uuid4().hex


def configured(root):
    setting = os.environ.get("MERCY_HUMAN_BUDGET_POLICY")
    path = Path(setting).resolve() if setting else root / POLICY
    if path != root / POLICY:
        raise BudgetUnavailable("每日模型费用账本与启动配置不匹配。")
    return path


def _policy(path):
    values = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(values, dict) or set(values) != {*FLOORS, "version"} or type(values["version"]) is not int or values["version"] != 1:
        raise BudgetUnavailable("真人预算策略无效。")
    for key, floor in FLOORS.items():
        maximum = CENTS_LIMIT if key == "legacy_cents" else LEGACY_COUNT_CEILING
        if type(values[key]) is not int or not floor <= values[key] <= maximum:
            raise BudgetUnavailable("历史许可预留无效。")
    return json.dumps(values, sort_keys=True), values


def initialize(path):
    """Explicit one-time issue. A lost database cannot be reissued by restarting the App."""
    path = Path(path)
    frozen, _ = _policy(path)
    db = path.with_name("budget.sqlite3")
    if db.exists():
        raise FileExistsError(db)
    marker = path.with_name("budget.issued")
    with marker.open("x", encoding="utf8") as issued:
        issued.write(frozen)
        issued.flush()
        os.fsync(issued.fileno())
    for provider in (*COST, "openai"):
        (path.parent / provider).mkdir(exist_ok=True)
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("CREATE TABLE policy(frozen TEXT NOT NULL)")
        con.execute("INSERT INTO policy VALUES (?)", (frozen,))
        con.execute("""CREATE TABLE reservations(
            id INTEGER PRIMARY KEY, provider TEXT NOT NULL, cents INTEGER NOT NULL,
            identity TEXT, created REAL NOT NULL, UNIQUE(provider, identity))""")
        con.execute("CREATE INDEX reservations_created ON reservations(created)")


def _windows(instant):
    midnight = datetime.fromtimestamp(instant, PACIFIC).replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.date().isoformat(), midnight.timestamp(), (midnight + timedelta(days=1)).timestamp()


def prepare_daily(path, legacy, *, manifest_sha256):
    """Import verified, disjoint old receipts once, after stopping the old senders."""
    if (not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64
            or any(c not in "0123456789abcdef" for c in manifest_sha256)):
        raise BudgetUnavailable("旧账导入缺少有效清单哈希。")
    with _connection(path, True) as (con, _):
        con.execute("CREATE TABLE IF NOT EXISTS daily_model_policy (manifest_sha256 TEXT NOT NULL)")
        saved = con.execute("SELECT manifest_sha256 FROM daily_model_policy").fetchall()
        if saved:
            if saved == [(manifest_sha256,)]:
                return
            raise BudgetUnavailable("每日模型账本已采用另一份旧账清单。")
        con.execute("ALTER TABLE reservations ADD COLUMN cost_micros INTEGER")
        con.execute("CREATE INDEX IF NOT EXISTS reservations_created ON reservations(created)")
        for row in legacy:
            provider, identity, when, micros = (row[key] for key in ("provider", "identity", "created", "cost_micros"))
            _check_charge(provider, micros)
            if (not isinstance(identity, str) or not identity or type(when) not in (int, float)
                    or not math.isfinite(when) or not 1 <= when <= time.time()):
                raise BudgetUnavailable("历史模型回执缺少可信的请求标识或日期。")
            _insert(con, provider, "legacy:" + identity, micros, when)
        con.execute("INSERT INTO daily_model_policy VALUES (?)", (manifest_sha256,))


@contextmanager
def _connection(path, write):
    path = Path(path)
    try:
        frozen, values = _policy(path)
        if path.with_name("budget.issued").read_text(encoding="utf8") != frozen:
            raise BudgetUnavailable("真人预算签发记录不匹配。")
        uri = path.with_name("budget.sqlite3").resolve().as_uri() + ("?mode=rw" if write else "?mode=ro")
        with closing(sqlite3.connect(uri, uri=True, timeout=4)) as con, con:
            con.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if con.execute("SELECT frozen FROM policy").fetchall() != [(frozen,)]:
                raise BudgetUnavailable("真人预算账本与许可不匹配。")
            yield con, values
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise BudgetUnavailable("暂时无法核实每日模型费用账本。") from exc


def _totals(con, values):
    out = {"deepseek": values["legacy_deepseek"], "stepfun": values["legacy_stepfun"],
           "openai": 0, "reserved_cents": values["legacy_cents"]}
    rows = con.execute("""
        SELECT provider, COUNT(*), SUM(cents), MIN(cents), MAX(cents),
               MIN(typeof(cents) = 'integer')
        FROM reservations GROUP BY provider
    """)
    for provider, count, cents, smallest, largest, integers in rows:
        if not integers or smallest < 1 or largest > CENTS_LIMIT:
            raise BudgetUnavailable("真人预算账目无效。")
        if provider not in {"deepseek", "stepfun", "openai", "gemini"}:
            raise BudgetUnavailable("真人预算账目无效。")
        out[provider] = out.get(provider, 0) + count
        out["reserved_cents"] += cents
    return out


def cumulative_status(path):
    with _connection(path, False) as (con, values):
        return _totals(con, values)


def _daily_totals(con, now):
    if len(con.execute("SELECT manifest_sha256 FROM daily_model_policy").fetchall()) != 1:
        raise BudgetUnavailable("每日模型费用账本尚未完成迁移。")
    day, start, end = _windows(now)
    totals = {"day": day, "timezone": PACIFIC.key, "reserved_micros": 0, "limit_micros": MICROS_LIMIT,
              "deepseek": 0, "stepfun": 0, "openai": 0, "gemini": 0}
    rows = con.execute("""SELECT provider, COUNT(*), SUM(COALESCE(cost_micros,cents*10000)),
                          MIN(COALESCE(cost_micros,cents*10000))
                          FROM reservations WHERE created>=? AND created<? GROUP BY provider""", (start, end))
    for provider, count, micros, minimum in rows:
        if provider not in {"deepseek", "stepfun", "openai", "gemini"} or minimum <= 0:
            raise BudgetUnavailable("每日模型账目无效。")
        totals[provider] = count
        totals["reserved_micros"] += micros
    totals["reserved_cents"] = (totals["reserved_micros"] + MICROS_PER_CENT - 1) // MICROS_PER_CENT
    return totals


def status(path):
    with _connection(path, False) as (con, _):
        return _daily_totals(con, time.time())


def _check_charge(provider, micros):
    if provider not in {"deepseek", "stepfun", "openai", "gemini"} or type(micros) is not int or micros <= 0:
        raise BudgetUnavailable("供应商或费用上界无效。")


def _insert(con, provider, identity, micros, created):
    cents = (micros + MICROS_PER_CENT - 1) // MICROS_PER_CENT
    return con.execute("""INSERT INTO reservations(provider,cents,identity,created,cost_micros)
                          VALUES (?,?,?,?,?)""", (provider, cents, identity, created, micros)).lastrowid


def reserve_micros(path, provider, identity, micros):
    _check_charge(provider, micros)
    with _connection(path, True) as (con, _):
        # Sample time within the same writer lock that owns today's remaining balance.
        now = time.time()
        totals = _daily_totals(con, now)
        return _allocate(con, totals, provider, identity, micros, now)


def _allocate(con, totals, provider, identity, micros, now):
    if identity is not None:
        # A former shared StepFun reservation stored its bare sentence hash.
        # Original permit imports carry the legacy prefix on the same speech identity.
        aliases = (identity, identity, identity)
        if provider == "stepfun" and identity.startswith("speech:"):
            aliases = (identity, identity.removeprefix("speech:"), "legacy:" + identity)
        if con.execute("SELECT 1 FROM reservations WHERE provider=? AND identity IN (?,?,?)",
                       (provider, *aliases)).fetchone():
            raise AlreadyReserved("此模型请求已登记，没有重复发送。")
    if totals["reserved_micros"] + micros > MICROS_LIMIT:
        raise BudgetExhausted("当日模型费用预算不足（美国太平洋时间每日 US$30）。")
    return _insert(con, provider, identity, micros, now)


def reserve(path, provider, identity=None):
    if provider not in COST:
        raise BudgetUnavailable("此接口仅接受固定费率的供应商。")
    return reserve_micros(path, provider, identity, COST[provider] * MICROS_PER_CENT)


def openai_reservation_cents(input_token_bound, max_output_tokens):
    """Standard GPT-6.2 Sol, text only. Bound cache writes as well as ordinary input."""
    if (type(input_token_bound) is not int or not 1 <= input_token_bound <= 922_000
            or type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 128_000):
        raise BudgetUnavailable("OpenAI 文本请求缺少有效 token 上界。")
    # USD per million tokens: highest Standard input/cache-write price and maximum output.
    # https://developers.openai.com/api/docs/models/gpt-6.2-sol
    input_rate, output_rate = (10, 15) if input_token_bound > 272_000 else (5, 10)
    weighted_tokens = input_token_bound * input_rate + max_output_tokens * output_rate
    return (weighted_tokens + 9_999) // 10_000


def text_cost_micros(model, input_token_bound, max_output_tokens):
    # Peak, un-cached inputs for DeepSeek; highest Standard cache-write rates for OpenAI.
    if model not in TEXT_RATES:
        raise BudgetUnavailable("当前模型缺少已核实的费用上界。")
    max_input, max_output, short_rates, long_rates = TEXT_RATES[model]
    if (type(input_token_bound) is not int or type(max_output_tokens) is not int
            or not 1 <= input_token_bound <= max_input or not 1 <= max_output_tokens <= max_output):
        raise BudgetUnavailable("模型请求缺少有效的输入或输出计费上界。")
    input_rate, output_rate = long_rates if input_token_bound > 272_000 else short_rates
    return (input_token_bound * input_rate + max_output_tokens * output_rate + 9) // 10


def request_identity(kind, thread, request_id):
    return kind + ":" + hashlib.sha256(json.dumps([thread, request_id]).encode()).hexdigest()


def stepfun_speech_cost_micros(text):
    # CNY 95 per million units, using a conservative CNY 5 per USD. UTF-8 bytes
    # bound the documented 1/2.5/3 units per character across all scripts.
    return 19 * len(text.encode("utf-8"))


def budget_error(error):
    while error is not None:
        if isinstance(error, (AlreadyReserved, BudgetExhausted, BudgetUnavailable)):
            return error
        error = error.__cause__
    return None
