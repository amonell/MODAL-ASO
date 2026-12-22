#!/usr/bin/env python3
"""Compatibility entry point for aso_agents/resources/scripts/download_ensembl_reference_assets.py."""

from pathlib import Path
import sys


_root = str(Path(__file__).resolve().parents[1])
if _root not in sys.path:
    sys.path.insert(0, _root)

from aso_agents.resources.scripts import download_ensembl_reference_assets as _script  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(_script.main())
else:
    sys.modules[__name__] = _script
