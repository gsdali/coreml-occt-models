"""Shared helpers for the four bridges.

Kept intentionally small — no numpy / PIL dependency required for the
stdin/stdout protocol handling. Individual bridges lazily import
coremltools, numpy, PIL when they actually need to do inference.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def artefacts_dir() -> Path:
    """Resolve where the .mlpackage files live. Override with COREML_OCCT_ARTEFACTS."""
    override = os.environ.get("COREML_OCCT_ARTEFACTS")
    if override:
        return Path(override).resolve()
    return REPO_ROOT / "artefacts"


def read_request() -> dict[str, Any]:
    """Read one JSON request. Supports either a full-stdin blob or a single line."""
    data = sys.stdin.read()
    if not data.strip():
        raise SystemExit("empty stdin; expected a JSON request")
    return json.loads(data)


def write_response(obj: Any) -> None:
    json.dump(obj, sys.stdout)
    sys.stdout.write("\n")
    sys.stdout.flush()


def fail(message: str, **extra: Any) -> None:
    write_response({"ok": False, "error": message, **extra})
    raise SystemExit(1)
