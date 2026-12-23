"""Validate a dedicated, non-renewing project key and reuse one local CLI spending plan."""
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sqlite3


CEILING = Decimal("50")
MODEL = "deepseek/deepseek-v4.1-flash-1017"
ENDPOINT = "pearl-research/fp4"
ROUTE = "openrouter/" + MODEL
RATE = dict(maximum_input_tokens=1048576, maximum_output_tokens=943718,
            input_per_million=0.05, output_per_million=0.30)
RESERVE = sum(Decimal(str(RATE[side + "_per_million"])) * RATE["maximum_" + side + "_tokens"]
              for side in ("input", "output")) / 1_000_000


def validate_catalog(model):
    endpoint, = [row for row in model["endpoints"] if row["tag"] == ENDPOINT]
    prices = endpoint["pricing"]
    if (endpoint["model_id"] != MODEL or endpoint["context_length"] != RATE["maximum_input_tokens"]
            or endpoint["max_completion_tokens"] != RATE["maximum_output_tokens"]
            or Decimal(prices["prompt"]) * 1_000_000 != Decimal(str(RATE["input_per_million"]))
            or Decimal(prices["completion"]) * 1_000_000 != Decimal(str(RATE["output_per_million"]))
            or not 0 <= Decimal(prices.get("input_cache_read", "0")) <= Decimal(prices["prompt"])
            or any(Decimal(str(v)) for k, v in prices.items() if k not in
                   {"prompt", "completion", "input_cache_read"})):
        raise ValueError("Verify the provider route and spending plan before enabling requests.")


class ProjectKeyError(ValueError):
    """Only fixed operator instructions are safe to display in the terminal."""

    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


def validate_key(info):
    def amount(v):
        if type(v) not in (int, float, Decimal) or not Decimal(str(v)).is_finite():
            raise ProjectKeyError("unverified_balance", "OpenRouter did not return a verifiable balance or limit.")
        return Decimal(str(v))

    if (info.get("is_management_key") is not False
            or info.get("is_provisioning_key") is True or info.get("is_free_tier") is True
            or amount(info.get("byok_usage", 0)) != 0):
        raise ProjectKeyError("key_type", "Use a dedicated OpenRouter inference key for this paid pilot.")
    if info.get("limit") is None or amount(info["limit"]) != CEILING:
        raise ProjectKeyError("wrong_limit", "Set the pilot key's spending limit to $50 at "
                              "https://openrouter.ai/settings/keys.")
    if info.get("limit_reset", "unknown") is not None:
        raise ProjectKeyError("reset_policy", "The pilot requires a lifetime limit. Turn off the key's automatic "
                              "reset at https://openrouter.ai/settings/keys.")
    return min(amount(info.get("limit_remaining")), CEILING - amount(info.get("usage"))) >= RESERVE


PLAN = json.dumps({"maximum_usd": int(CEILING), "rates": {ROUTE: RATE}}, sort_keys=True).encode()


def initialize(directory: Path):
    plan = directory / "plan.json"
    if not plan.exists():
        if any(directory.iterdir()):
            raise ValueError("A new plan needs an empty budget directory.")
        with plan.open("xb") as file:
            file.write(PLAN)
    if plan.is_symlink() or plan.read_bytes() != PLAN:
        raise ValueError("The pilot plan has changed. Preserve its original ledger.")
    return plan


def available(plan: Path):
    if plan.is_symlink() or plan.read_bytes() != PLAN:
        raise ValueError("The spending plan has changed.")
    ledger = plan.with_suffix(".json.sqlite3")
    if ledger.is_symlink():
        raise ValueError("A local, regular ledger is required.")
    if not ledger.exists():
        return True
    with closing(sqlite3.connect(ledger.as_uri() + "?mode=ro", uri=True)) as db:
        spent, low, high, over = db.execute(
            "SELECT sum(accounted_nusd), min(plan), max(plan), max(accounted_nusd-reserved_nusd) FROM calls"
        ).fetchone()
    if low != high or high != sha256(PLAN).hexdigest() or over > 0:
        raise ValueError("Verify the local cost history.")
    return CEILING - Decimal(spent) / 10**9 >= RESERVE
