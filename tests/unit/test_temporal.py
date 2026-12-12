"""Contracts for time-varying outcome laws, period assignment and covariate-shift transport."""

from dataclasses import asdict

import numpy as np
import pytest
from scipy.special import expit

import pyplasmode as ppm

pytestmark = pytest.mark.unit


def _temporal_population() -> tuple[ppm.Population, tuple[str, ...]]:
    rng = np.random.default_rng(21)
    x0 = rng.normal(loc=0.0, scale=1.0, size=(150, 4))
    x1 = rng.normal(loc=0.0, scale=1.0, size=(150, 4))
    x1[:, 0] += 1.0  # covariate shift in the second period
    x2 = rng.normal(loc=0.0, scale=1.0, size=(150, 4))
    population = ppm.Population(np.vstack((x0, x1, x2)), ("A", "B", "C", "D"))
    periods = ("2023",) * 150 + ("2024",) * 150 + ("2025",) * 150
    return population, periods


def test_assign_periods_uses_half_open_intervals_and_closed_final_endpoint() -> None:
    times = np.array([0.0, 99.5, 100.0, 200.0, 300.0])
    labels = ppm.assign_periods(
        times, boundaries=(0.0, 100.0, 200.0, 300.0), labels=("p1", "p2", "p3")
    )
    assert labels == ("p1", "p1", "p2", "p3", "p3")

    single = ppm.assign_periods([1.0, 5.0], boundaries=(0.0, 10.0), labels=("all",))
    assert single == ("all", "all")

    with pytest.raises(ValueError, match="outside period boundaries"):
        ppm.assign_periods([-0.1, 5.0], boundaries=(0.0, 10.0), labels=("all",))
    with pytest.raises(ValueError, match="strictly increasing"):
        ppm.assign_periods([1.0], boundaries=(0.0, 0.0, 10.0), labels=("a", "b"))
    with pytest.raises(ValueError, match="labels length"):
        ppm.assign_periods([1.0], boundaries=(0.0, 10.0), labels=("a", "b"))


def test_temporal_law_supports_rate_shift_link_weakening_signal_shift_and_transport() -> None:
    population, periods = _temporal_population()
    temporal = ppm.calibrate_temporal_population(
        population,
        periods=periods,
        truth=ppm.SparseTruth(features=("A", "B")),
        period_specs=(
            ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(probability=0.15, odds_ratio=2.5)),
            ppm.PeriodSpec("2024"),  # pure covariate shift: transported from 2023
            ppm.PeriodSpec(
                "2025",
                outcome=ppm.BinaryOutcome(probability=0.25, odds_ratio=1.4),
                truth=ppm.SparseTruth(features=("C", "D")),
            ),
        ),
        seed=7,
    )

    assert temporal.period_names == ("2023", "2024", "2025")
    assert temporal.sample_count == 450
    assert not temporal.probabilities.flags.writeable
    assert not temporal.period("2023").transported
    assert temporal.period("2024").transported
    assert not temporal.period("2025").transported

    # Period 2023 and 2025 match their calibrated targets exactly.
    p23 = temporal.period("2023")
    p24 = temporal.period("2024")
    p25 = temporal.period("2025")
    assert float(temporal.probabilities[p23.row_indices].mean()) == pytest.approx(0.15, abs=1e-10)
    assert float(temporal.probabilities[p25.row_indices].mean()) == pytest.approx(0.25, abs=1e-10)
    assert p25.truth.direct_features == ("C", "D")
    assert p25.calibration["odds_ratio"] == pytest.approx(1.4)

    # Period 2024 carried forward 2023's exact intercept and slope onto shifted features.
    assert p24.calibration.parameters == p23.calibration.parameters
    assert float(temporal.probabilities[p24.row_indices].mean()) > 0.15
    alpha = float(p23.calibration["intercept"])
    beta = float(p23.calibration["signal_coefficient"])
    np.testing.assert_allclose(
        temporal.probabilities[p24.row_indices],
        expit(alpha + beta * temporal.signal[p24.row_indices]),
        rtol=1e-12,
        atol=1e-12,
    )
    assert asdict(temporal)["seed"] == 7


def test_transport_gives_identical_truth_for_identical_patient_across_periods() -> None:
    rng = np.random.default_rng(99)
    base_x = rng.normal(size=(80, 3))
    shifted_x = base_x.copy()
    shifted_x[1:, 0] += 1.5  # row 0 is identical in both periods
    population = ppm.Population(np.vstack((base_x, shifted_x)), ("A", "B", "C"))
    periods = ("early",) * 80 + ("late",) * 80

    temporal = ppm.calibrate_temporal_population(
        population,
        periods=periods,
        truth=ppm.SparseTruth(features=("A", "B"), weights=(2.0, -1.0)),
        period_specs=(
            ppm.PeriodSpec("early", outcome=ppm.BinaryOutcome(0.2, odds_ratio=2.0)),
            ppm.PeriodSpec("late"),
        ),
        seed=1,
    )
    assert temporal.signal[0] == pytest.approx(temporal.signal[80], abs=1e-14)
    assert temporal.probabilities[0] == pytest.approx(temporal.probabilities[80], abs=1e-14)


def test_temporal_law_freezes_automatic_baseline_truth_across_periods() -> None:
    population, periods = _temporal_population()
    temporal = ppm.calibrate_temporal_population(
        population,
        periods=periods,
        truth=ppm.SparseTruth(count=2, weights=ppm.SampledWeights(0.5, 1.5, signs="random")),
        period_specs=(
            ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(0.15, odds_ratio=2.0)),
            ppm.PeriodSpec("2024", outcome=ppm.BinaryOutcome(0.20, odds_ratio=1.5)),
            ppm.PeriodSpec("2025"),
        ),
        seed=12,
    )
    first = temporal.period("2023").truth
    second = temporal.period("2024").truth
    third = temporal.period("2025").truth
    assert first.direct_features == second.direct_features == third.direct_features
    assert first.weights == second.weights == third.weights


@pytest.mark.parametrize("family", ["binary", "continuous", "count", "ordinal", "survival"])
def test_temporal_law_and_draws_compose_for_every_outcome_family(family: str) -> None:
    population, periods = _temporal_population()
    specs_by_family: dict[str, tuple[ppm.PeriodSpec, ...]] = {
        "binary": (
            ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(0.15, odds_ratio=2.0)),
            ppm.PeriodSpec("2024"),
            ppm.PeriodSpec("2025", outcome=ppm.BinaryOutcome(0.25, odds_ratio=1.4)),
        ),
        "continuous": (
            ppm.PeriodSpec("2023", outcome=ppm.ContinuousOutcome(10.0, 2.0, effect=1.0)),
            ppm.PeriodSpec("2024"),
            ppm.PeriodSpec("2025", outcome=ppm.ContinuousOutcome(12.0, 2.5, effect=0.5)),
        ),
        "count": (
            ppm.PeriodSpec("2023", outcome=ppm.CountOutcome(2.0, 1.5, variance_to_mean=1.5)),
            ppm.PeriodSpec("2024"),
            ppm.PeriodSpec("2025", outcome=ppm.CountOutcome(3.0, 1.2, variance_to_mean=1.0)),
        ),
        "ordinal": (
            ppm.PeriodSpec(
                "2023", outcome=ppm.OrdinalOutcome(("low", "mid", "high"), (0.3, 0.4, 0.3), 1.8)
            ),
            ppm.PeriodSpec("2024"),
            ppm.PeriodSpec(
                "2025", outcome=ppm.OrdinalOutcome(("low", "mid", "high"), (0.2, 0.5, 0.3), 1.3)
            ),
        ),
        "survival": (
            ppm.PeriodSpec(
                "2023", outcome=ppm.TimeToEventOutcome({ppm.years(5): 0.15}, hazard_ratio=1.8)
            ),
            ppm.PeriodSpec("2024"),
            ppm.PeriodSpec(
                "2025", outcome=ppm.TimeToEventOutcome({ppm.years(5): 0.25}, hazard_ratio=1.3)
            ),
        ),
    }
    temporal = ppm.calibrate_temporal_population(
        population,
        periods=periods,
        truth=ppm.SparseTruth(features=("A", "B")),
        period_specs=specs_by_family[family],
        seed=4,
    )
    study = ppm.draw_temporal_plasmode(
        temporal,
        sample_sizes={"2023": 40, "2024": 30, "2025": 50},
        seed=8,
    )
    assert study.X.shape == (120, 4)
    assert study.periods[:40] == ("2023",) * 40
    assert study.periods[40:70] == ("2024",) * 30
    assert study.periods[70:] == ("2025",) * 50
    assert study.calibration_for("2025") == temporal.period_calibrations["2025"]
    assert asdict(study)["seed"] == 8

    indexed = ppm.draw_temporal_plasmode(temporal, indices=[0, 150, 300], seed=9)
    assert indexed.periods == ("2023", "2024", "2025")
    assert indexed.sampling_method == "without_replacement"

    pooled = ppm.draw_temporal_plasmode(temporal, sample_size=60, seed=10)
    assert pooled.X.shape == (60, 4)


def test_temporal_null_case_has_zero_signal_and_exact_period_rates() -> None:
    population, periods = _temporal_population()
    temporal = ppm.calibrate_temporal_population(
        population,
        periods=periods,
        truth=ppm.NullTruth(),
        period_specs=(
            ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(0.10, odds_ratio=1.0)),
            ppm.PeriodSpec("2024"),
            ppm.PeriodSpec("2025", outcome=ppm.BinaryOutcome(0.30, odds_ratio=1.0)),
        ),
        seed=0,
    )
    np.testing.assert_array_equal(temporal.signal, 0.0)
    np.testing.assert_allclose(temporal.probabilities[:150], 0.10)
    np.testing.assert_allclose(temporal.probabilities[150:300], 0.10)
    np.testing.assert_allclose(temporal.probabilities[300:], 0.30)


def test_temporal_contracts_reject_invalid_specs_and_transport_violations() -> None:
    population, periods = _temporal_population()
    with pytest.raises(ppm.OutcomeSpecificationError, match="must also specify an outcome"):
        ppm.PeriodSpec("2024", truth=ppm.SparseTruth(features=("A",)))
    with pytest.raises(ppm.OutcomeSpecificationError, match="first PeriodSpec"):
        ppm.calibrate_temporal_population(
            population,
            periods=periods,
            truth=ppm.SparseTruth(features=("A",)),
            period_specs=(ppm.PeriodSpec("2023"), ppm.PeriodSpec("2024"), ppm.PeriodSpec("2025")),
            seed=0,
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="one outcome family"):
        ppm.calibrate_temporal_population(
            population,
            periods=periods,
            truth=ppm.SparseTruth(features=("A",)),
            period_specs=(
                ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(0.2, odds_ratio=2.0)),
                ppm.PeriodSpec("2024", outcome=ppm.ContinuousOutcome(0.0, 1.0, effect=0.5)),
                ppm.PeriodSpec("2025"),
            ),
            seed=0,
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="identical categories"):
        ppm.calibrate_temporal_population(
            population,
            periods=periods,
            truth=ppm.SparseTruth(features=("A",)),
            period_specs=(
                ppm.PeriodSpec("2023", outcome=ppm.OrdinalOutcome(("a", "b"), (0.5, 0.5), 1.5)),
                ppm.PeriodSpec("2024", outcome=ppm.OrdinalOutcome(("x", "y"), (0.5, 0.5), 1.5)),
                ppm.PeriodSpec("2025"),
            ),
            seed=0,
        )
    with pytest.raises(ValueError, match="built-in truth"):
        ppm.calibrate_temporal_population(
            population,
            periods=periods,
            truth=ppm.CustomTruth(
                lambda X, ids, rng: ppm.CustomSignal(X[:, 0], direct_features=(ids[0],))
            ),
            period_specs=(
                ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(0.2, odds_ratio=2.0)),
                ppm.PeriodSpec("2024"),
                ppm.PeriodSpec("2025"),
            ),
            seed=0,
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="scalar exposure"):
        ppm.calibrate_temporal_population(
            population,
            periods=periods,
            truth=ppm.SparseTruth(features=("A",)),
            period_specs=(
                ppm.PeriodSpec(
                    "2023",
                    outcome=ppm.CountOutcome(2.0, 1.5, exposure=tuple(np.ones(150))),
                ),
                ppm.PeriodSpec("2024"),
                ppm.PeriodSpec("2025"),
            ),
            seed=0,
        )
    with pytest.raises(ValueError, match="absent from period_specs"):
        ppm.calibrate_temporal_population(
            population,
            periods=periods,
            truth=ppm.SparseTruth(features=("A",)),
            period_specs=(
                ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(0.2, odds_ratio=2.0)),
                ppm.PeriodSpec("2024"),
            ),
            seed=0,
        )
    with pytest.raises(TypeError, match="binary temporal"):
        cont = ppm.calibrate_temporal_population(
            population,
            periods=periods,
            truth=ppm.SparseTruth(features=("A",)),
            period_specs=(
                ppm.PeriodSpec("2023", outcome=ppm.ContinuousOutcome(0.0, 1.0, effect=0.5)),
                ppm.PeriodSpec("2024"),
                ppm.PeriodSpec("2025"),
            ),
            seed=0,
        )
        _ = cont.probabilities


@pytest.mark.parametrize(
    "truth",
    [
        ppm.CorrelatedTruth(("g1", "g2"), sentinels=("A", "C"), weights=ppm.SampledWeights()),
        ppm.CorrelatedTruth(("g1", "g2"), signal_form="group_means", weights=(2.0, -1.0)),
        ppm.ModuleTruth("mod", weights=ppm.SampledWeights(0.5, 1.5)),
        ppm.InteractionTruth(("A", "B"), operation="product"),
        ppm.InteractionTruth(("A", "B"), operation="threshold", threshold=0.0),
    ],
)
def test_transport_preserves_signal_for_every_builtin_truth_structure(truth: ppm.TruthSpec) -> None:
    rng = np.random.default_rng(71)
    base_x = rng.normal(size=(120, 4))
    population = ppm.Population(np.vstack((base_x, base_x)), ("A", "B", "C", "D"))
    periods = ("p0",) * 120 + ("p1",) * 120
    sets = ppm.FeatureSets(
        (
            ppm.FeatureSet("g1", ("A", "B")),
            ppm.FeatureSet("g2", ("C", "D")),
            ppm.FeatureSet("mod", ("A", "B", "C")),
        )
    )
    temporal = ppm.calibrate_temporal_population(
        population,
        periods=periods,
        truth=truth,
        period_specs=(
            ppm.PeriodSpec("p0", outcome=ppm.BinaryOutcome(0.2, odds_ratio=2.0)),
            ppm.PeriodSpec("p1"),
        ),
        seed=5,
        feature_sets=sets,
    )
    np.testing.assert_allclose(temporal.signal[:120], temporal.signal[120:], atol=1e-13)
    np.testing.assert_allclose(
        temporal.probabilities[:120], temporal.probabilities[120:], atol=1e-13
    )


def test_temporal_weighted_per_period_draw_and_non_logit_binary_transport() -> None:
    population, periods = _temporal_population()
    temporal = ppm.calibrate_temporal_population(
        population,
        periods=periods,
        truth=ppm.SparseTruth(features=("A",)),
        period_specs=(
            ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(0.25, risk_difference=0.02)),
            ppm.PeriodSpec("2024"),
            ppm.PeriodSpec("2025", outcome=ppm.BinaryOutcome(0.20, risk_ratio=1.15)),
        ),
        seed=4,
    )
    weights = np.ones(population.sample_count)
    weights[:100] = 0.0
    study = ppm.draw_temporal_plasmode(
        temporal,
        sample_sizes={"2023": 20, "2025": 25},
        seed=6,
        weights=weights,
    )
    assert study.X.shape == (45, 4)
    assert np.all(study.source_indices[:20] >= 100)
    assert study.outcome.calibration.family == "temporal_binary"
