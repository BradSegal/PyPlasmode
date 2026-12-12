"""Statistical reference checks and null controls for time-varying outcome laws."""

import numpy as np
import pytest
import statsmodels.api as sm
from scipy.special import expit

import pyplasmode as ppm

pytestmark = pytest.mark.statistical


def test_temporal_drift_periods_recover_reference_logit_parameters_and_transport() -> None:
    rng = np.random.default_rng(301)
    n_per_period = 25_000
    x_2023 = rng.normal(size=(n_per_period, 4))
    x_2024 = rng.normal(size=(n_per_period, 4))
    x_2024[:, 0] += 0.8  # covariate shift on A
    x_2025 = rng.normal(size=(n_per_period, 4))
    population = ppm.Population(np.vstack((x_2023, x_2024, x_2025)), ("A", "B", "C", "D"))
    times = np.concatenate(
        (
            rng.uniform(0.0, 364.0, size=n_per_period),
            rng.uniform(365.0, 729.0, size=n_per_period),
            rng.uniform(730.0, 1095.0, size=n_per_period),
        )
    )
    periods = ppm.assign_periods(
        times, boundaries=(0.0, 365.0, 730.0, 1095.0), labels=("2023", "2024", "2025")
    )

    temporal = ppm.calibrate_temporal_population(
        population,
        periods=periods,
        truth=ppm.SparseTruth(features=("A", "B")),
        period_specs=(
            ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(probability=0.15, odds_ratio=2.4)),
            ppm.PeriodSpec("2024"),  # pure covariate shift: transported from 2023
            ppm.PeriodSpec(
                "2025",
                outcome=ppm.BinaryOutcome(probability=0.25, odds_ratio=1.5),
                truth=ppm.SparseTruth(features=("C", "D")),
            ),
        ),
        seed=7,
    )

    # Analytical reference check on transported 2024 prevalence.
    p23 = temporal.period("2023")
    p24 = temporal.period("2024")
    alpha_23 = float(p23.calibration["intercept"])
    beta_23 = float(p23.calibration["signal_coefficient"])
    expected_2024_rate = float(np.mean(expit(alpha_23 + beta_23 * p24.truth.signal)))
    assert float(temporal.probabilities[p24.row_indices].mean()) == pytest.approx(
        expected_2024_rate, abs=1e-12
    )

    study = ppm.draw_temporal_plasmode(
        temporal,
        indices=np.arange(population.sample_count),
        seed=13,
    )
    assert isinstance(study.outcome, ppm.BinaryGeneratedOutcome)
    period_array = np.asarray(study.periods)

    for label, expected_or, expected_rate in (
        ("2023", 2.4, 0.15),
        ("2024", 2.4, expected_2024_rate),
        ("2025", 1.5, 0.25),
    ):
        mask = period_array == label
        y = study.outcome.values[mask]
        z = study.signal[mask]
        assert float(y.mean()) == pytest.approx(expected_rate, abs=0.01)
        fitted = sm.Logit(y, sm.add_constant(z)).fit(disp=False)
        assert np.exp(fitted.params[1]) == pytest.approx(expected_or, rel=0.08)

    # In 2025, signal shifted from (A, B) to (C, D): A should show no effect.
    mask_2025 = period_array == "2025"
    fitted_2025 = sm.Logit(
        study.outcome.values[mask_2025], sm.add_constant(study.X[mask_2025])
    ).fit(disp=False)
    assert abs(fitted_2025.params[1]) < 0.08  # A
    assert abs(fitted_2025.params[2]) < 0.08  # B
    assert fitted_2025.params[3] > 0.20  # C
    assert fitted_2025.params[4] > 0.20  # D


def test_temporal_null_signal_recovers_pure_rate_shift_with_zero_feature_slope() -> None:
    rng = np.random.default_rng(302)
    population = ppm.Population(rng.normal(size=(40_000, 3)), ("A", "B", "C"))
    periods = ("early",) * 20_000 + ("late",) * 20_000
    temporal = ppm.calibrate_temporal_population(
        population,
        periods=periods,
        truth=ppm.NullTruth(),
        period_specs=(
            ppm.PeriodSpec("early", outcome=ppm.BinaryOutcome(probability=0.12, odds_ratio=1.0)),
            ppm.PeriodSpec("late", outcome=ppm.BinaryOutcome(probability=0.28, odds_ratio=1.0)),
        ),
        seed=0,
    )
    study = ppm.draw_temporal_plasmode(
        temporal,
        indices=np.arange(population.sample_count),
        seed=1,
    )
    assert isinstance(study.outcome, ppm.BinaryGeneratedOutcome)
    for label, rate in (("early", 0.12), ("late", 0.28)):
        mask = np.asarray(study.periods) == label
        assert float(study.outcome.values[mask].mean()) == pytest.approx(rate, abs=0.01)
        fitted = sm.Logit(study.outcome.values[mask], sm.add_constant(study.X[mask, 0])).fit(
            disp=False
        )
        assert abs(fitted.params[1]) < 0.08
