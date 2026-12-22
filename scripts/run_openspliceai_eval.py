#!/usr/bin/env python3
"""Compatibility entry point for aso_agents/resources/scripts/run_openspliceai_eval.py."""

from importlib.machinery import SourceFileLoader
from pathlib import Path
import sys


# The separate model interpreter may lack every dependency of aso_agents.
# Load the bundled worker in this module, retaining its script and import APIs.
_worker = Path(__file__).resolve().parents[1] / "aso_agents/resources/scripts/run_openspliceai_eval.py"
SourceFileLoader(__name__, str(_worker)).exec_module(sys.modules[__name__])
