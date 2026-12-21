"""Optional local cost accounting for experiments sharing one spending plan.

Holds survive ambiguous failures, timeouts and process exits. Estimates rely
on the operator's bounds for the pinned endpoint. No rate applies by default.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import time
from typing import Mapping

from .provider_recovery import interrupt


def _money(value, *, scale=1_000_000_000):
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise ValueError("A cost bound must be finite and nonnegative")
    return int((amount * scale).to_integral_value(rounding=ROUND_CEILING))


@dataclass(frozen=True)
class Hold:
    ledger: Path
    number: int
    rate: dict

    def record_capacity_refusal(self, status: int, request_id: str) -> bool:
        """A confirmed pre-generation refusal has no bill or generated response.

        Keep the reservation and the reason it no longer counts against the
        plan. Never reconcile another attempt or count a decline as a reply.
        """
        digest = sha256(request_id.encode()).hexdigest()
        with closing(sqlite3.connect(self.ledger, timeout=30)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS capacity_refusals (
                id INTEGER PRIMARY KEY REFERENCES calls(id), status INTEGER, id_sha256 TEXT UNIQUE)""")
            result = db.execute(
                "UPDATE calls SET accounted_nusd=0 WHERE id=? AND settled=0 AND response_id IS NULL "
                "AND accounted_nusd=reserved_nusd AND reported_nusd IS NULL "
                "AND NOT EXISTS (SELECT 1 FROM capacity_refusals WHERE id_sha256=?)",
                (self.number, digest))
            if not result.rowcount:
                return False
            db.execute("INSERT INTO capacity_refusals VALUES (?, ?, ?)", (self.number, status, digest))
            return True

    def settle(self, response: Mapping):
        """Count the larger of the reported price and the token estimate."""
        usage = response.get("usage")
        if not isinstance(usage, Mapping):
            return
        counts = (usage.get("input_tokens"), usage.get("output_tokens"))
        if any(type(n) is not int or n < 0 for n in counts) or not sum(counts):
            return
        # The Claude adapter includes cache reads and writes in input_tokens.
        # Use the full input price for reads. Unknown cache-write or server
        # tool charges retain the entire reservation.
        if usage.get("cache_creation_input_tokens"):
            return
        server_usage = usage.get("server_tool_use")
        if server_usage is not None:
            if not isinstance(server_usage, Mapping) or any(server_usage.values()):
                return
        estimated = sum(n * _money(self.rate[key], scale=1000) for n, key in
                        zip(counts, ("input_per_million", "output_per_million")))
        actual = usage.get("cost")
        if actual is not None:
            try:
                reported = _money(actual)
            except (ArithmeticError, ValueError):
                return
        else:
            reported = None
        charged = max(estimated, reported or 0)
        with closing(sqlite3.connect(self.ledger, timeout=30)) as database, database:
            database.execute("UPDATE calls SET response_id=?, input_tokens=?, output_tokens=?, "
                             "reported_nusd=?, accounted_nusd=?, settled=1 "
                             "WHERE id=? AND settled=0 AND accounted_nusd=reserved_nusd",
                             (str(response.get("id") or ""), *counts, reported, charged, self.number))


def _plan_path() -> Path | None:
    name = os.environ.get("ASO_EVAL_BUDGET_FILE")
    if not name:
        return None
    path = Path(name).expanduser()
    if not path.is_absolute():
        raise ValueError("Use an absolute path for ASO_EVAL_BUDGET_FILE")
    return path.resolve()


class _PendingSettlement(Exception):
    """A pending charge could leave room for another call."""


_live_plans: ContextVar[frozenset[Path]] = ContextVar("active_evaluation_plans", default=frozenset())


def _claim_after_settlement(path: Path, provider: str, model: str, marker) -> Hold:
    """Recheck on a ledger change or when the last active worker exits."""
    import fcntl

    # A worker can exit without a final ledger write. The exclusive probe
    # distinguishes unknown bills left behind from calls still in progress.
    # No transaction is held while waiting. Recheck once immediately in case
    # the ledger changed between the first rejected claim and opening it here.
    previous = None
    with closing(sqlite3.connect(path.with_suffix(path.suffix + ".sqlite3"), timeout=30)) as watch:
        while True:
            try:
                fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                version = watch.execute("PRAGMA data_version").fetchone()
                if version != previous:
                    previous = version
                    try:
                        return _claim(path, provider, model, pending=True)
                    except _PendingSettlement:
                        pass
                time.sleep(0.1)
            else:
                return _claim(path, provider, model)


@contextmanager
def generation_budget(provider: str, model: str):
    """Hold an admission through settlement. Only a temporarily full plan waits."""
    path = _plan_path()
    if path is None:
        yield None
        return
    if path in _live_plans.get():
        # A nested request cannot wait for its caller to finish.
        yield _claim(path, provider, model)
        return
    if not path.is_file():
        raise FileNotFoundError(path)
    import fcntl

    # One worker at a time can seek a reservation. New requests cannot take
    # capacity from the worker waiting for an earlier bill to settle. The
    # admission lock is released before dispatch, so funded calls still run
    # in parallel. Settlement never requires the admission lock.
    with path.with_suffix(path.suffix + ".inflight").open("a+b") as marker:
        with path.with_suffix(path.suffix + ".admission").open("a+b") as admission:
            fcntl.flock(admission, fcntl.LOCK_EX)
            try:
                hold = _claim(path, provider, model, pending=True)
            except _PendingSettlement:
                hold = _claim_after_settlement(path, provider, model, marker)
            # Publish activity before another worker probes for a quiet plan.
            fcntl.flock(marker, fcntl.LOCK_SH)
        token = _live_plans.set(_live_plans.get() | {path})
        try:
            yield hold
        finally:
            _live_plans.reset(token)


def reserve(provider: str, model: str) -> Hold | None:
    """Reserve one whole generation immediately without changing its token allowance."""
    path = _plan_path()
    return _claim(path, provider, model) if path else None


def _claim(path: Path, provider: str, model: str, *, pending=False) -> Hold:
    content = path.read_bytes()
    plan = json.loads(content)
    route = provider + "/" + model
    rate = plan["rates"].get(route)
    if not rate:
        interrupt("unpriced_model", "No experiment cost bound is configured for this model.")
    ceiling = _money(plan["maximum_usd"])
    amount = 0
    for field in ("input", "output"):
        tokens = rate["maximum_" + field + "_tokens"]
        price = _money(rate[field + "_per_million"], scale=1000)
        if type(tokens) is not int or tokens <= 0 or price <= 0:
            raise ValueError("Expected positive token bounds and prices for this provider")
        amount += tokens * price
    ledger = path.with_suffix(path.suffix + ".sqlite3")
    signature = sha256(content).hexdigest()
    with closing(sqlite3.connect(ledger, timeout=30)) as database, database:
        database.execute("BEGIN IMMEDIATE")
        database.execute("""CREATE TABLE IF NOT EXISTS calls (
            id INTEGER PRIMARY KEY, started_utc TEXT DEFAULT CURRENT_TIMESTAMP, plan TEXT, route TEXT,
            reserved_nusd INTEGER, accounted_nusd INTEGER, settled INTEGER DEFAULT 0,
            response_id TEXT, input_tokens INTEGER, output_tokens INTEGER, reported_nusd INTEGER)""")
        spent, previous, over = database.execute(
            "SELECT COALESCE(SUM(accounted_nusd),0),MIN(plan),MAX(accounted_nusd-reserved_nusd) FROM calls").fetchone()
        if previous and previous != signature:
            interrupt("spending_plan_changed", "The experiment spending plan differs from the ledger.")
        if over is not None and over > 0:
            interrupt("pricing_mismatch", "An experiment call exceeded its reservation. Verify the pricing plan.")
        if spent + amount > ceiling:
            if pending and amount <= ceiling:
                billed = database.execute(
                    "SELECT COALESCE(SUM(accounted_nusd),0) FROM calls WHERE settled=1"
                ).fetchone()[0]
                if billed + amount <= ceiling:
                    raise _PendingSettlement
            interrupt("spending_limit", "The remaining experiment budget cannot cover another full generation.")
        cursor = database.execute(
            "INSERT INTO calls(plan,route,reserved_nusd,accounted_nusd) VALUES (?,?,?,?)",
            (signature, route, amount, amount))
        return Hold(ledger, cursor.lastrowid, rate)
