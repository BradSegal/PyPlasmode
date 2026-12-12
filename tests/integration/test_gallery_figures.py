"""The gallery figures are drawn from the committed source tables."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ("signal-shapes", "correlated-recovery", "outcome-families")


def test_figures_are_drawn_from_the_committed_tables(tmp_path: Path) -> None:
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("matplotlib is not installed")
    # Run as a user would: importing Matplotlib here would turn deprecation warnings raised
    # inside its own dependencies into failures of this suite.
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "gallery_figures.py"),
            "--tables",
            str(ROOT / "docs" / "assets" / "patterns"),
            "--output",
            str(tmp_path),
        ],
        env={**os.environ, "MPLBACKEND": "Agg"},
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )
    for name in FIGURES:
        for suffix in (".svg", ".pdf", ".png"):
            assert (tmp_path / f"{name}{suffix}").stat().st_size > 0
        # Lettering is saved as outlines, so the figure needs no font where it is shown.
        assert "<text" not in (tmp_path / f"{name}.svg").read_text(encoding="utf-8")
