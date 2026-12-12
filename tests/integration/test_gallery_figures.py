"""The gallery figures are drawn from the committed source tables."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ("signal-shapes", "correlated-recovery", "outcome-families")


def test_figures_are_drawn_from_the_committed_tables(tmp_path, monkeypatch):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    path = ROOT / "examples" / "gallery_figures.py"
    specification = importlib.util.spec_from_file_location("gallery_figures", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    tables = ROOT / "docs" / "assets" / "patterns"
    monkeypatch.setattr(
        sys, "argv", [str(path), "--tables", str(tables), "--output", str(tmp_path)]
    )
    module.main()
    for name in FIGURES:
        for suffix in (".svg", ".pdf", ".png"):
            assert (tmp_path / f"{name}{suffix}").stat().st_size > 0
        # Lettering is saved as outlines, so the figure needs no font where it is shown.
        assert "<text" not in (tmp_path / f"{name}.svg").read_text(encoding="utf-8")
