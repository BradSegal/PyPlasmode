"""Run the public tutorial blocks as a reader would, with their shared setup."""

import re
from pathlib import Path

import pytest
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline


@pytest.mark.integration
@pytest.mark.filterwarnings("ignore:.*:FutureWarning:sklearn.*")
@pytest.mark.parametrize(
    "page",
    [
        "README",
        "tutorial",
        "outcomes",
        "temporal",
        "treatment-effects",
        "structures-and-extensions",
        "evaluation",
        "metrics",
        "calibration",
        "truths",
        "methods",
    ],
)
def test_documented_workflow(page: str) -> None:
    """Keep executable documentation aligned with the installed public API."""
    root = Path(__file__).parents[2]
    source = root / "README.md" if page == "README" else root / "docs" / f"{page}.md"
    namespace: dict[str, object] = {}
    blocks = re.findall(r"```python\n(.*?)```", source.read_text(encoding="utf-8"), re.DOTALL)
    assert blocks
    for block in blocks:
        exec(compile(block, str(source), "exec"), namespace)
    if page == "tutorial":
        assert isinstance(namespace["model"], GridSearchCV)
        assert isinstance(namespace["model"].estimator, Pipeline)
        assert namespace["matched"].chance_adjusted_recovery == 0.5
        assert namespace["exact"].recall == 1.0
    elif page == "outcomes":
        assert namespace["binary"].values.shape == (10_000,)
        assert namespace["survival"].time.shape == (10_000,)
    elif page == "temporal":
        assert namespace["temporal"].probabilities.shape == (6_000,)
        assert namespace["study"].X.shape == (1_500, 4)
    elif page == "treatment-effects":
        assert namespace["binary_law"].individual_effects.shape == (5_000,)
        assert namespace["cont_study"].outcome.treated.shape == (2_000,)
    elif page == "methods":
        assert namespace["study_1"].outcome.calibration == namespace["study_2"].outcome.calibration
    elif page == "structures-and-extensions":
        assert namespace["alignment"].unmapped == ("G",)
    elif page == "evaluation":
        assert namespace["result"].at_depth[0].recall == 0.5
        assert namespace["region_result"].at_depth[0].node_coverage == 0.5
        assert namespace["region_result"].at_depth[0].weighted_edge_coverage == pytest.approx(0.6)
    elif page == "README":
        assert namespace["recovery"].at_depth[0].recall == 1.0
        rates = namespace["temporal"].probabilities.reshape(2, 100).mean(axis=1)
        assert rates == pytest.approx([0.15, 0.25])
        assert namespace["study"].X.shape == (60, 2)
        assert namespace["treated"].individual_effects.mean() == pytest.approx(-0.05)
        assert namespace["paired_study"].outcome.treated.shape == (60,)
