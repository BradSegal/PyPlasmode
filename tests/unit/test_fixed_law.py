"""Contracts for calibrating an outcome or population law once and drawing repeated studies."""

from dataclasses import asdict

import numpy as np
import pytest

import pyplasmode as ppm
from pyplasmode.generate import CalibratedPopulation
from pyplasmode.outcomes import (
    BinaryOutcomeLaw,
    ContinuousOutcomeLaw,
    CountOutcomeLaw,
    OrdinalOutcomeLaw,
    OutcomeLaw,
    SurvivalOutcomeLaw,
)
from pyplasmode.temporal import CalibratedPeriod, CalibratedTemporalPopulation, TemporalPlasmode
from pyplasmode.treatment import (
    BinaryPotentialOutcomes,
    BinaryPotentialOutcomesLaw,
    CalibratedTreatmentPopulation,
    ContinuousPotentialOutcomes,
    ContinuousPotentialOutcomesLaw,
    GeneratedPotentialOutcomes,
    PotentialOutcomeCoupling,
    PotentialOutcomesLaw,
    TreatmentPlasmode,
)

pytestmark = pytest.mark.unit


def _population(rows: int = 300) -> ppm.Population:
    rng = np.random.default_rng(14)
    X = rng.normal(size=(rows, 4))
    X[2, 0] = np.nan
    return ppm.Population(X, ("A", "B", "C", "D"))


def test_calibrate_outcome_matches_generate_outcome_calibration_for_all_families() -> None:
    signal = np.random.default_rng(5).normal(size=500)
    specs: tuple[ppm.OutcomeSpec, ...] = (
        ppm.BinaryOutcome(0.2, odds_ratio=2.0),
        ppm.BinaryOutcome(0.2, target_auc=0.75),
        ppm.ContinuousOutcome(10.0, 3.0, variance_explained=0.25),
        ppm.CountOutcome(2.0, rate_ratio=1.5, variance_to_mean=2.0),
        ppm.OrdinalOutcome(("low", "mid", "high"), (0.2, 0.5, 0.3), 1.6),
        ppm.TimeToEventOutcome(
            {ppm.years(5): 0.10, ppm.years(10): 0.25},
            target_auc=0.72,
            censoring_risks={ppm.years(5): 0.04, ppm.years(10): 0.08},
        ),
    )
    for spec in specs:
        law = ppm.calibrate_outcome(spec, signal)
        generated = ppm.generate_outcome(spec, signal, np.random.default_rng(11))
        assert law.calibration.family == generated.calibration.family
        assert law.calibration.parameters == generated.calibration.parameters
        assert law.calibration.oracle_auc == generated.calibration.oracle_auc
        assert law.calibration.checks == ()
        drawn = ppm.draw_outcome(law, np.random.default_rng(11))
        assert drawn.calibration == law.calibration
        if isinstance(generated, ppm.SurvivalGeneratedOutcome):
            assert isinstance(drawn, ppm.SurvivalGeneratedOutcome)
            np.testing.assert_array_equal(drawn.time, generated.time)
            np.testing.assert_array_equal(drawn.event, generated.event)
        elif isinstance(generated, ppm.OrdinalGeneratedOutcome):
            assert isinstance(drawn, ppm.OrdinalGeneratedOutcome)
            np.testing.assert_array_equal(drawn.codes, generated.codes)
        else:
            assert isinstance(
                drawn,
                (
                    ppm.BinaryGeneratedOutcome,
                    ppm.ContinuousGeneratedOutcome,
                    ppm.CountGeneratedOutcome,
                ),
            )
            np.testing.assert_array_equal(drawn.values, generated.values)


def test_fixed_population_law_holds_truth_and_calibration_across_draws() -> None:
    population = _population()
    law = ppm.calibrate_population(
        population,
        truth=ppm.SparseTruth(count=2, weights=ppm.SampledWeights(0.5, 1.5)),
        outcome=ppm.BinaryOutcome(probability=0.18, target_auc=0.78),
        seed=9,
    )
    assert isinstance(law.outcome_law, BinaryOutcomeLaw)
    assert law.sample_count == population.sample_count
    assert law.feature_ids == population.feature_ids
    assert not law.outcome_law.probabilities.flags.writeable
    assert float(law.outcome_law.probabilities.mean()) == pytest.approx(0.18, abs=1e-10)
    assert law.calibration.oracle_auc == pytest.approx(0.78, abs=1e-7)

    first = ppm.draw_plasmode(law, sample_size=120, seed=1)
    second = ppm.draw_plasmode(law, sample_size=120, seed=2)
    repeat = ppm.draw_plasmode(law, sample_size=120, seed=1)

    assert first.outcome.calibration == law.calibration
    assert second.outcome.calibration == law.calibration
    assert first.truth.direct_features == second.truth.direct_features == law.truth.direct_features
    np.testing.assert_array_equal(first.truth.signal, law.truth.signal[first.source_indices])
    np.testing.assert_array_equal(first.source_indices, repeat.source_indices)
    assert isinstance(first.outcome, ppm.BinaryGeneratedOutcome)
    assert isinstance(repeat.outcome, ppm.BinaryGeneratedOutcome)
    np.testing.assert_array_equal(first.outcome.values, repeat.outcome.values)
    assert not np.array_equal(first.source_indices, second.source_indices)
    assert asdict(law)["seed"] == 9


def test_draw_plasmode_supports_explicit_indices_and_single_row_continuous() -> None:
    population = _population(100)
    law = ppm.calibrate_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        outcome=ppm.ContinuousOutcome(mean=10.0, standard_deviation=2.0, effect=1.0),
        seed=3,
    )
    assert isinstance(law.outcome_law, ContinuousOutcomeLaw)
    single = ppm.draw_plasmode(law, indices=[7], seed=4)
    assert single.X.shape == (1, 4)
    assert single.sampling_method == "without_replacement"
    np.testing.assert_array_equal(single.source_indices, np.array([7]))
    np.testing.assert_array_equal(single.truth.signal, law.truth.signal[[7]])

    repeated = ppm.draw_plasmode(law, indices=[7, 7, 2], seed=5)
    assert repeated.sampling_method == "with_replacement"
    assert repeated.X.shape == (3, 4)


def test_fixed_law_null_control_produces_constant_truth_across_families() -> None:
    population = _population(80)
    binary = ppm.calibrate_population(
        population,
        truth=ppm.NullTruth(),
        outcome=ppm.BinaryOutcome(0.25, odds_ratio=1.0),
        seed=0,
    )
    assert isinstance(binary.outcome_law, BinaryOutcomeLaw)
    np.testing.assert_allclose(binary.outcome_law.probabilities, 0.25)
    assert binary.calibration.oracle_auc == pytest.approx(0.5)

    continuous = ppm.calibrate_population(
        population,
        truth=ppm.NullTruth(),
        outcome=ppm.ContinuousOutcome(5.0, 2.0, variance_explained=0.0),
        seed=0,
    )
    assert isinstance(continuous.outcome_law, ContinuousOutcomeLaw)
    np.testing.assert_allclose(continuous.outcome_law.means, 5.0)
    assert continuous.outcome_law.residual_standard_deviation == pytest.approx(2.0)


def test_weighted_sampling_respects_support_and_rejects_invalid_weights() -> None:
    population = _population(20)
    weights = np.zeros(20)
    weights[[1, 4, 9]] = [1.0, 2.0, 3.0]
    sampled = ppm.sample_population(
        population,
        50,
        np.random.default_rng(7),
        method="with_replacement",
        weights=weights,
    )
    assert set(sampled.source_indices.tolist()) <= {1, 4, 9}

    without = ppm.sample_population(
        population,
        3,
        np.random.default_rng(7),
        method="without_replacement",
        weights=weights,
    )
    assert set(without.source_indices.tolist()) == {1, 4, 9}

    with pytest.raises(ValueError, match="fewer positive rows"):
        ppm.sample_population(
            population,
            4,
            np.random.default_rng(7),
            method="without_replacement",
            weights=weights,
        )
    with pytest.raises(ValueError, match="non-negative"):
        ppm.sample_population(population, 5, np.random.default_rng(7), weights=-np.ones(20))
    with pytest.raises(ValueError, match="positive sum"):
        ppm.sample_population(population, 5, np.random.default_rng(7), weights=np.zeros(20))
    with pytest.raises(ValueError, match="one value per population row"):
        ppm.sample_population(population, 5, np.random.default_rng(7), weights=[1.0, 2.0])


def test_draw_plasmode_and_draw_outcome_reject_invalid_selection_contracts() -> None:
    population = _population(20)
    law = ppm.calibrate_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        outcome=ppm.BinaryOutcome(0.2, odds_ratio=2.0),
        seed=0,
    )
    with pytest.raises(ValueError, match="exactly one"):
        ppm.draw_plasmode(law, seed=1)
    with pytest.raises(ValueError, match="exactly one"):
        ppm.draw_plasmode(law, sample_size=5, indices=[0, 1], seed=1)
    with pytest.raises(ValueError, match="weights cannot be combined"):
        ppm.draw_plasmode(law, indices=[0, 1], weights=np.ones(20), seed=1)
    with pytest.raises(ValueError, match="smaller than"):
        ppm.draw_plasmode(law, indices=[20], seed=1)
    with pytest.raises(ValueError, match="smaller than"):
        ppm.draw_outcome(law.outcome_law, np.random.default_rng(1), indices=[20])


def test_continuous_calibration_handles_nearly_equal_scores_and_rejects_unmet_moments() -> None:
    nearly_equal = np.array([1.0, np.nextafter(1.0, 2.0)])
    law = ppm.calibrate_outcome(ppm.ContinuousOutcome(10.0, 5.0, effect=3.0), nearly_equal)
    np.testing.assert_allclose(law.signal, np.array([-1.0, 1.0]), atol=1e-12)
    np.testing.assert_allclose(law.means, np.array([7.0, 13.0]), atol=1e-12)
    assert float(np.mean(law.means)) == pytest.approx(10.0, abs=1e-12)
    assert float(np.var(law.means) + law.residual_standard_deviation**2) == pytest.approx(
        25.0, abs=1e-12
    )

    # When extreme mean swamps signal precision, calibration refuses unmet moments explicitly.
    with pytest.raises(ppm.CalibrationError, match="standard_deviation"):
        ppm.calibrate_outcome(
            ppm.ContinuousOutcome(1e17, 1.0, effect=0.5),
            np.array([-1.0, 1.0]),
        )


def test_root_exports_only_user_typed_names_while_return_types_stay_in_modules() -> None:
    module_only = (
        "BinaryOutcomeLaw",
        "ContinuousOutcomeLaw",
        "CountOutcomeLaw",
        "OrdinalOutcomeLaw",
        "SurvivalOutcomeLaw",
        "OutcomeLaw",
        "CalibratedPopulation",
        "CalibratedPeriod",
        "CalibratedTemporalPopulation",
        "TemporalPlasmode",
        "PotentialOutcomeCoupling",
        "BinaryPotentialOutcomesLaw",
        "ContinuousPotentialOutcomesLaw",
        "PotentialOutcomesLaw",
        "BinaryPotentialOutcomes",
        "ContinuousPotentialOutcomes",
        "GeneratedPotentialOutcomes",
        "CalibratedTreatmentPopulation",
        "TreatmentPlasmode",
    )
    for name in module_only:
        assert name not in ppm.__all__
        assert not hasattr(ppm, name)

    # Every return type and alias remains importable from its defining module.
    assert all(
        item is not None
        for item in (
            BinaryOutcomeLaw,
            ContinuousOutcomeLaw,
            CountOutcomeLaw,
            OrdinalOutcomeLaw,
            SurvivalOutcomeLaw,
            OutcomeLaw,
            CalibratedPopulation,
            CalibratedPeriod,
            CalibratedTemporalPopulation,
            TemporalPlasmode,
            PotentialOutcomeCoupling,
            BinaryPotentialOutcomesLaw,
            ContinuousPotentialOutcomesLaw,
            PotentialOutcomesLaw,
            BinaryPotentialOutcomes,
            ContinuousPotentialOutcomes,
            GeneratedPotentialOutcomes,
            CalibratedTreatmentPopulation,
            TreatmentPlasmode,
        )
    )
