"""Statistical validation for fixed-law population calibration and weighted draws."""

import numpy as np
import pytest
import statsmodels.api as sm

import pyplasmode as ppm
from pyplasmode.outcomes import BinaryOutcomeLaw

pytestmark = pytest.mark.statistical


def test_fixed_population_law_matches_statsmodels_logit_reference_and_stays_fixed() -> None:
    rng = np.random.default_rng(201)
    population = ppm.Population(rng.normal(size=(40_000, 4)), ("A", "B", "C", "D"))
    law = ppm.calibrate_population(
        population,
        truth=ppm.SparseTruth(features=("A", "B")),
        outcome=ppm.BinaryOutcome(probability=0.18, odds_ratio=2.2),
        seed=5,
    )
    assert isinstance(law.outcome_law, BinaryOutcomeLaw)
    expected_intercept = float(law.calibration["intercept"])

    draws = [ppm.draw_plasmode(law, sample_size=40_000, seed=seed) for seed in (10, 11)]
    assert draws[0].outcome.calibration == draws[1].outcome.calibration == law.calibration

    first = draws[0]
    assert isinstance(first.outcome, ppm.BinaryGeneratedOutcome)
    fitted = sm.Logit(first.outcome.values, sm.add_constant(first.truth.signal)).fit(disp=False)
    assert fitted.params[0] == pytest.approx(expected_intercept, abs=0.05)
    assert np.exp(fitted.params[1]) == pytest.approx(2.2, rel=0.08)


def test_fixed_population_law_null_control_recovers_unit_odds_ratio() -> None:
    rng = np.random.default_rng(202)
    population = ppm.Population(rng.normal(size=(30_000, 3)), ("A", "B", "C"))
    law = ppm.calibrate_population(
        population,
        truth=ppm.NullTruth(),
        outcome=ppm.BinaryOutcome(probability=0.22, odds_ratio=1.0),
        seed=1,
    )
    study = ppm.draw_plasmode(law, sample_size=30_000, seed=2)
    assert isinstance(study.outcome, ppm.BinaryGeneratedOutcome)
    fitted = sm.Logit(study.outcome.values, sm.add_constant(study.X[:, 0])).fit(disp=False)
    assert float(study.outcome.values.mean()) == pytest.approx(0.22, abs=0.01)
    assert np.exp(fitted.params[1]) == pytest.approx(1.0, abs=0.08)


def test_weighted_draw_from_fixed_law_matches_analytical_weighted_prevalence() -> None:
    rng = np.random.default_rng(203)
    population = ppm.Population(rng.normal(size=(25_000, 3)), ("A", "B", "C"))
    law = ppm.calibrate_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        outcome=ppm.BinaryOutcome(probability=0.15, odds_ratio=2.5),
        seed=3,
    )
    assert isinstance(law.outcome_law, BinaryOutcomeLaw)
    weights = np.exp(0.7 * population.X[:, 0])
    analytical_rate = float(np.sum(weights * law.outcome_law.probabilities) / np.sum(weights))

    study = ppm.draw_plasmode(law, sample_size=50_000, seed=4, weights=weights)
    assert isinstance(study.outcome, ppm.BinaryGeneratedOutcome)
    assert float(study.outcome.values.mean()) == pytest.approx(analytical_rate, abs=0.01)
    assert analytical_rate > 0.20


def test_static_table_case_mix_shift_via_weighted_draws_matches_exact_rates() -> None:
    population = ppm.Population(np.array([[-1.0], [1.0]]), ("x",))
    law = ppm.calibrate_population(
        population,
        truth=ppm.SparseTruth(features=("x",)),
        outcome=ppm.BinaryOutcome(probability=0.5, odds_ratio=3.0),
        seed=0,
    )
    assert isinstance(law.outcome_law, BinaryOutcomeLaw)
    np.testing.assert_allclose(law.outcome_law.probabilities, [0.25, 0.75], atol=1e-12)

    early = ppm.draw_plasmode(law, sample_size=50_000, weights=(3.0, 1.0), seed=1)
    late = ppm.draw_plasmode(law, sample_size=50_000, weights=(1.0, 3.0), seed=1)
    assert isinstance(early.outcome, ppm.BinaryGeneratedOutcome)
    assert isinstance(late.outcome, ppm.BinaryGeneratedOutcome)
    assert float(early.outcome.values.mean()) == pytest.approx(0.375, abs=0.01)
    assert float(late.outcome.values.mean()) == pytest.approx(0.625, abs=0.01)
