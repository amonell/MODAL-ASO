from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Importing a submodule initializes aso_agents.__init__, so seed the selected
# test credential before package imports that may read configuration.
_PROVIDER_HINT = str(os.environ.get("ASO_LLM_PROVIDER") or "openrouter").strip().lower()
_CREDENTIAL_HINT = f"{_PROVIDER_HINT.upper()}_API_KEY"
os.environ.setdefault(_CREDENTIAL_HINT, "test-only")

from aso_agents.llm_provider import selected_provider_name

from aso_agents.pipeline import references as pipeline_references
from aso_agents.pipeline import request_tools as pipeline_request_tools
from aso_agents.pipeline import screening as pipeline_screening
from aso_agents.pipeline import tiling as pipeline_tiling


_TEST_CREDENTIAL_NAMES = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
os.environ.setdefault(_TEST_CREDENTIAL_NAMES[selected_provider_name()], "test-only")


@pytest.fixture(autouse=True)
def _isolate_provider_transport(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never send an SDK request from an ordinary test, even with keys in the shell."""
    import httpx

    smoke = request.node.get_closest_marker("provider_smoke")
    if smoke and os.environ.get(smoke.args[0]) == "1":
        return

    def block(*args, **kwargs):
        # pytest.fail also escapes SDK retries and broad application fallbacks.
        # Omit credentials, URLs and payloads from the failure message.
        pytest.fail("Unmocked HTTPX request in an offline test. Use httpx.MockTransport.", pytrace=False)

    async def block_async(*args, **kwargs):
        block()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", block)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", block_async)


@pytest.fixture(autouse=True)
def _offline_safeguard_review(monkeypatch):
    """Ordinary tests exercise the declared fallback; review tests supply responses."""
    from aso_agents import safeguard_review
    def unavailable(*args, **kwargs):
        raise ConnectionError('No provider configured for this unit test')
    monkeypatch.setattr(safeguard_review, '_review_batch', unavailable)
    from aso_agents import shortlist_review
    monkeypatch.setattr(shortlist_review, '_model_call', unavailable)


@pytest.fixture(autouse=True)
def _stub_runtime_binaries(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    if request.node.get_closest_marker("real_bowtie_runtime") or request.node.get_closest_marker("real_runtime"):
        return

    def _ready() -> bool:
        return True

    def _ensure_bowtie(**_kwargs: object) -> dict[str, object]:
        return {
            "status": "ok",
            "installed": False,
            "binaries": {"bowtie": "/usr/bin/bowtie", "bowtie-build": "/usr/bin/bowtie-build"},
        }

    def _ensure_snakemake(**_kwargs: object) -> dict[str, object]:
        return {
            "status": "ok",
            "installed": False,
            "argv": ["/usr/bin/snakemake"],
            "executable": "/usr/bin/snakemake",
        }

    def _ensure_tiling(**_kwargs: object) -> dict[str, object]:
        return {"status": "ok", "installed": False, "missing": [], "tools": {}}

    def _ensure_runtime(**_kwargs: object) -> dict[str, object]:
        return {
            "status": "ok",
            "missing": [],
            "bowtie": _ensure_bowtie(),
            "snakemake": _ensure_snakemake(),
            "tiling_cli": _ensure_tiling(),
        }

    monkeypatch.setattr("aso_agents.runtime_binaries.bowtie_1_ready", _ready)
    monkeypatch.setattr("aso_agents.runtime_binaries.ensure_bowtie_1", _ensure_bowtie)
    monkeypatch.setattr("aso_agents.runtime_binaries.snakemake_ready", _ready)
    monkeypatch.setattr("aso_agents.runtime_binaries.ensure_snakemake", _ensure_snakemake)
    monkeypatch.setattr("aso_agents.runtime_binaries.tiling_cli_tools_ready", _ready)
    monkeypatch.setattr("aso_agents.runtime_binaries.tiling_cli_missing", lambda: [])
    monkeypatch.setattr("aso_agents.runtime_binaries.ensure_tiling_cli_tools", _ensure_tiling)
    monkeypatch.setattr("aso_agents.runtime_binaries.ensure_run_runtime", _ensure_runtime)
    pipeline_tools = sys.modules.get("aso_agents.pipeline_tools")
    if pipeline_tools is not None:
        monkeypatch.setattr(pipeline_screening, "_run_evaluation_screening_scope_sync", lambda payload: {
            "input_sha256": payload["input_sha256"], "decision": "unspecified",
            "evidence_ref": None, "evidence_quote": None,
            "reason": "External intent classification is stubbed in unit tests."})
        monkeypatch.setattr(pipeline_references, "bowtie_1_ready", _ready)
        monkeypatch.setattr(pipeline_references, "ensure_bowtie_1", _ensure_bowtie)
        monkeypatch.setattr(pipeline_references, "snakemake_ready", _ready)
        monkeypatch.setattr(pipeline_tiling, "ensure_snakemake", _ensure_snakemake)
        monkeypatch.setattr(pipeline_references, "tiling_cli_tools_ready", _ready)
        monkeypatch.setattr(pipeline_references, "tiling_cli_missing", lambda: [])
        monkeypatch.setattr(pipeline_references, "ensure_run_runtime", _ensure_runtime)
        monkeypatch.setattr(pipeline_tiling, "bind_snakemake_command", lambda command: str(command or ""))
        # Existing unit tests isolate external model calls. Contract-review
        # integration tests supply their own reviewer or use real_runtime
        # with a mocked provider; live qualification is separate.
        monkeypatch.setattr(pipeline_request_tools, "_run_analysis_contract_review_sync",
                            lambda payload: {"program_sha256": payload["program_sha256"],
                                "checks": [{"requirement_quote": payload.get("request_text") or "Unit test",
                                    "obligation": "Isolated model-review boundary",
                                    "status": "unverified", "implementation_evidence": "External model review is stubbed in this unit test.",
                                    "problem": None, "suggested_fix": None}]})
