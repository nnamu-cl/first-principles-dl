"""Phase gating for CI.

Locally, every test runs (you WANT to see the red ones for the phase you are on).
In CI (env CI=true), only phases listed in progress.txt are enforced; the rest are skipped,
so the README badge reflects what you have actually finished.
"""
import os
from pathlib import Path

import pytest

PROGRESS = Path(__file__).resolve().parents[1] / "progress.txt"


def _done_phases() -> set[str]:
    if not PROGRESS.exists():
        return set()
    return {l.split("#")[0].strip() for l in PROGRESS.read_text().splitlines() if l.split("#")[0].strip()}


def pytest_collection_modifyitems(config, items):
    if os.environ.get("CI", "").lower() != "true":
        return
    done = _done_phases()
    for item in items:
        phases = {m.name for m in item.iter_markers() if m.name.startswith("phase")}
        if phases and not phases & done:
            item.add_marker(pytest.mark.skip(reason=f"{sorted(phases)} not yet listed in progress.txt"))
