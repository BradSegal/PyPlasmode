"""Contracts for individual treatment effects, potential outcomes and joint couplings."""

from dataclasses import asdict

import numpy as np
import pytest

import pyplasmode as ppm
from pyplasmode.treatment import (
    BinaryPotentialOutcomes,
    BinaryPotentialOutcomesLaw,
    ContinuousPotentialOutcomes,
    ContinuousPotentialOutcomesLaw,
)

pytestmark = pytest.mark.unit


def _population(rows: int = 300) -> ppm.Population:
    rng = np.random.default_rng(33)
    X = rng.normal(size=(rows, 4))
    X[5, 2] = np.nan
    return ppm.Population(X, ("A", "B", "C", "D"))


def test_continuous_potential_outcomes_match_exact_ate_sd_and_couplings() -> None:
    population = _population()
    laws = {}
    for coupling in ("comonotonic", "independent", "countermonotonic"):
        laws[coupling] = ppm.calibrate_treatment_population(
            population,
            truth=ppm.SparseTruth(features=("A",)),
            effect_truth=ppm.SparseTruth(features=("C", "D")),
            outcome=ppm.ContinuousOutcome(mean=100.0, standard_deviation=15.0, effect=5.0),
            treatment=ppm.TreatmentEffect(
                average_effect=-6.0,
                effect_standard_deviation=4.0,
                coupling=coupling,
            ),
            seed=7,
        )

    base = laws["comonotonic"]
    assert isinstance(base.outcome_law, ContinuousPotentialOutcomesLaw)
    assert float(base.individual_effects.mean()) == pytest.approx(-6.0, abs=1e-12)
    assert float(base.individual_effects.std()) == pytest.approx(4.0, abs=1e-12)
    assert base.truth.direct_features == ("A",)
    assert base.effect_truth.direct_features == ("C", "D")
    assert base.calibration["coupling"] == "comonotonic"
    assert asdict(base)["seed"] == 7

    # Marginals and individual effects are invariant to the joint coupling.
    for coupling in ("independent", "countermonotonic"):
        other = laws[coupling]
        assert isinstance(other.outcome_law, ContinuousPotentialOutcomesLaw)
        np.testing.assert_array_equal(
            other.outcome_law.untreated_means, base.outcome_law.untreated_means
        )
        np.testing.assert_array_equal(
            other.outcome_law.treated_means, base.outcome_law.treated_means
        )
        np.testing.assert_array_equal(other.individual_effects, base.individual_effects)

    # Comonotonic coupling preserves exact individual differences Y(1) - Y(0) == tau.
    study = ppm.draw_treatment_plasmode(base, sample_size=120, seed=11)
    assert isinstance(study.outcome, ContinuousPotentialOutcomes)
    np.testing.assert_allclose(
        study.outcome.treated - study.outcome.untreated,
        study.outcome.individual_effects,
        atol=1e-12,
    )
    assert asdict(study)["seed"] == 11


def test_binary_potential_outcomes_match_exact_ate_sd_and_couplings() -> None:
    population = _population()
    laws = {}
    for coupling in ("comonotonic", "independent", "countermonotonic"):
        laws[coupling] = ppm.calibrate_treatment_population(
            population,
            truth=ppm.SparseTruth(features=("A", "B")),
            effect_truth=ppm.SparseTruth(features=("C",)),
            outcome=ppm.BinaryOutcome(probability=0.25, odds_ratio=2.0),
            treatment=ppm.TreatmentEffect(
                average_effect=-0.06,
                effect_standard_deviation=0.08,
                coupling=coupling,
            ),
            seed=12,
        )

    base = laws["comonotonic"]
    assert isinstance(base.outcome_law, BinaryPotentialOutcomesLaw)
    assert float(base.outcome_law.untreated_probabilities.mean()) == pytest.approx(0.25, abs=1e-10)
    assert float(base.outcome_law.treated_probabilities.mean()) == pytest.approx(0.19, abs=1e-10)
    assert float(base.individual_effects.mean()) == pytest.approx(-0.06, abs=1e-10)
    assert float(base.individual_effects.std()) == pytest.approx(0.08, abs=1e-10)
    assert np.all(
        (base.outcome_law.treated_probabilities > 0.0)
        & (base.outcome_law.treated_probabilities < 1.0)
    )
    assert base.coupling == "comonotonic"

    # Marginals and individual effects do not depend on the joint coupling.
    for coupling in ("independent", "countermonotonic"):
        other = laws[coupling]
        assert isinstance(other.outcome_law, BinaryPotentialOutcomesLaw)
        np.testing.assert_array_equal(
            other.outcome_law.untreated_probabilities, base.outcome_law.untreated_probabilities
        )
        np.testing.assert_array_equal(
            other.outcome_law.treated_probabilities, base.outcome_law.treated_probabilities
        )
        np.testing.assert_array_equal(other.individual_effects, base.individual_effects)

    # Under comonotonic coupling, monotonicity holds for every single patient.
    study = ppm.draw_treatment_plasmode(base, indices=np.arange(population.sample_count), seed=5)
    assert isinstance(study.outcome, BinaryPotentialOutcomes)
    negative_effect = study.outcome.individual_effects <= 0.0
    positive_effect = study.outcome.individual_effects >= 0.0
    assert np.all(
        study.outcome.treated[negative_effect] <= study.outcome.untreated[negative_effect]
    )
    assert np.all(
        study.outcome.treated[positive_effect] >= study.outcome.untreated[positive_effect]
    )


def test_binary_treatment_supports_effect_odds_ratio_and_constant_or_default() -> None:
    population = _population()
    constant_or = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        outcome=ppm.BinaryOutcome(probability=0.20, target_auc=0.75),
        treatment=ppm.TreatmentEffect(average_effect=-0.05),
        seed=2,
    )
    assert constant_or.calibration["effect_odds_ratio"] == pytest.approx(1.0)
    assert float(constant_or.individual_effects.mean()) == pytest.approx(-0.05, abs=1e-10)
    assert constant_or.effect_truth.kind == "null"

    varied_or = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        effect_truth=ppm.SparseTruth(features=("C",)),
        outcome=ppm.BinaryOutcome(probability=0.20, odds_ratio=2.0),
        treatment=ppm.TreatmentEffect(average_effect=-0.05, effect_odds_ratio=0.5),
        seed=2,
    )
    assert varied_or.calibration["effect_odds_ratio"] == pytest.approx(0.5)
    assert float(varied_or.individual_effects.mean()) == pytest.approx(-0.05, abs=1e-10)
    # effect_odds_ratio < 1 means higher C gives more negative individual effect.
    assert np.corrcoef(varied_or.effect_truth.signal, varied_or.individual_effects)[0, 1] < -0.5


def test_null_treatment_effect_leaves_treated_and_untreated_identical_under_comonotonic() -> None:
    population = _population(150)
    binary = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        outcome=ppm.BinaryOutcome(probability=0.2, odds_ratio=2.0),
        treatment=ppm.TreatmentEffect(
            average_effect=0.0, effect_standard_deviation=0.0, coupling="comonotonic"
        ),
        seed=1,
    )
    np.testing.assert_array_equal(binary.individual_effects, 0.0)
    b_draw = ppm.draw_treatment_plasmode(binary, sample_size=100, seed=2)
    assert isinstance(b_draw.outcome, BinaryPotentialOutcomes)
    np.testing.assert_array_equal(b_draw.outcome.untreated, b_draw.outcome.treated)

    continuous = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        outcome=ppm.ContinuousOutcome(mean=10.0, standard_deviation=3.0, effect=1.0),
        treatment=ppm.TreatmentEffect(
            average_effect=0.0, effect_standard_deviation=0.0, coupling="comonotonic"
        ),
        seed=1,
    )
    np.testing.assert_array_equal(continuous.individual_effects, 0.0)
    c_draw = ppm.draw_treatment_plasmode(continuous, sample_size=100, seed=2)
    assert isinstance(c_draw.outcome, ContinuousPotentialOutcomes)
    np.testing.assert_array_equal(c_draw.outcome.untreated, c_draw.outcome.treated)


def test_treatment_effect_contracts_reject_invalid_and_infeasible_settings() -> None:
    signal = np.random.default_rng(1).normal(size=200)
    with pytest.raises(ppm.OutcomeSpecificationError, match="at most one"):
        ppm.TreatmentEffect(0.0, effect_standard_deviation=0.05, effect_odds_ratio=1.5)
    with pytest.raises(ppm.OutcomeSpecificationError, match="non-negative"):
        ppm.TreatmentEffect(0.0, effect_standard_deviation=-0.01)
    with pytest.raises(ppm.OutcomeSpecificationError, match="positive"):
        ppm.TreatmentEffect(0.0, effect_odds_ratio=0.0)
    with pytest.raises(ppm.OutcomeSpecificationError, match="coupling"):
        ppm.TreatmentEffect(0.0, coupling="unknown")  # type: ignore[arg-type]
    with pytest.raises(ppm.OutcomeSpecificationError, match="only supported for BinaryOutcome"):
        ppm.calibrate_potential_outcomes(
            ppm.ContinuousOutcome(0.0, 1.0, effect=0.5),
            ppm.TreatmentEffect(0.5, effect_odds_ratio=1.5),
            signal,
            signal,
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="BinaryOutcome and ContinuousOutcome"):
        ppm.calibrate_potential_outcomes(
            ppm.CountOutcome(2.0, 1.5),  # type: ignore[arg-type]
            ppm.TreatmentEffect(0.5),
            signal,
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="constant effect signal"):
        ppm.calibrate_potential_outcomes(
            ppm.ContinuousOutcome(0.0, 1.0, effect=0.5),
            ppm.TreatmentEffect(0.5, effect_standard_deviation=0.2),
            signal,
        )
    with pytest.raises(ppm.CalibrationError, match="must lie in"):
        ppm.calibrate_potential_outcomes(
            ppm.BinaryOutcome(0.10, odds_ratio=2.0),
            ppm.TreatmentEffect(average_effect=-0.10),
            signal,
        )
    with pytest.raises(ppm.CalibrationError, match="minimum attainable spread"):
        # Opposite modifier direction only increases spread above s0, so 0 is truly unattainable.
        ppm.calibrate_potential_outcomes(
            ppm.BinaryOutcome(0.20, odds_ratio=2.5),
            ppm.TreatmentEffect(average_effect=-0.08, effect_standard_deviation=0.0),
            signal,
            -signal,
        )
    with pytest.raises(ppm.CalibrationError, match="constant effect signal"):
        ppm.calibrate_potential_outcomes(
            ppm.BinaryOutcome(0.20, odds_ratio=2.0),
            ppm.TreatmentEffect(average_effect=0.0, effect_standard_deviation=0.05),
            signal,
        )
    with pytest.raises(ppm.CalibrationError, match="bracket"):
        ppm.calibrate_potential_outcomes(
            ppm.BinaryOutcome(0.10, odds_ratio=1.5),
            ppm.TreatmentEffect(average_effect=0.0, effect_standard_deviation=0.49),
            signal,
            np.random.default_rng(2).normal(size=200),
        )


def test_treatment_effect_truth_supports_recovery_evaluation_and_non_logit_baseline() -> None:
    population = _population(200)
    calibrated = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        effect_truth=ppm.SparseTruth(features=("C", "D")),
        outcome=ppm.BinaryOutcome(probability=0.30, risk_difference=0.03),
        treatment=ppm.TreatmentEffect(average_effect=-0.05, effect_odds_ratio=1.5),
        seed=9,
    )
    study = ppm.draw_treatment_plasmode(calibrated, sample_size=100, seed=10)
    ranking = ("C", "D", "A", "B")
    modifier_recovery = ppm.evaluate_ranking(ranking, study.effect_truth, depths=(2,))
    prognostic_recovery = ppm.evaluate_ranking(ranking, study.truth, depths=(2,))
    assert modifier_recovery.at_depth[0].recall == 1.0
    assert prognostic_recovery.at_depth[0].recall == 0.0


def test_binary_effect_sd_finds_interior_solutions_and_picks_smallest_root() -> None:
    scores = np.array([-1.0, 1.0])
    outcome = ppm.BinaryOutcome(probability=0.2, risk_difference=0.1)

    # Exact zero risk-difference spread is attainable at effect_odds_ratio ≈ 1.28139584.
    zero_spread = ppm.calibrate_potential_outcomes(
        outcome,
        ppm.TreatmentEffect(average_effect=-0.05, effect_standard_deviation=0.0),
        scores,
        scores,
    )
    np.testing.assert_allclose(zero_spread.treated_probabilities, [0.05, 0.25], atol=1e-10)
    np.testing.assert_allclose(zero_spread.individual_effects, [-0.05, -0.05], atol=1e-10)
    assert zero_spread.calibration["effect_odds_ratio"] == pytest.approx(
        1.2813958438523105, rel=1e-8
    )

    # When two positive slopes match an interior target below s0, the smallest root wins.
    interior = ppm.calibrate_potential_outcomes(
        outcome,
        ppm.TreatmentEffect(average_effect=-0.05, effect_standard_deviation=0.01),
        scores,
        scores,
    )
    assert float(np.std(interior.individual_effects)) == pytest.approx(0.01, abs=1e-10)
    assert float(interior.calibration["effect_signal_coefficient"]) < float(
        zero_spread.calibration["effect_signal_coefficient"]
    )


def test_treatment_calibration_preserves_ill_conditioned_continuous_moments() -> None:
    nearly_equal = np.array([1.0, np.nextafter(1.0, 2.0)])
    law = ppm.calibrate_potential_outcomes(
        ppm.ContinuousOutcome(10.0, 5.0, effect=3.0),
        ppm.TreatmentEffect(average_effect=-2.0, effect_standard_deviation=1.0),
        nearly_equal,
        nearly_equal,
    )
    np.testing.assert_allclose(law.untreated_means, [7.0, 13.0], atol=1e-12)
    np.testing.assert_allclose(law.individual_effects, [-3.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(law.treated_means, [4.0, 12.0], atol=1e-12)


def test_comonotonic_coupling_is_conditional_and_allows_population_rank_reversal() -> None:
    law = ppm.calibrate_potential_outcomes(
        ppm.ContinuousOutcome(10.0, 5.0, effect=0.0),
        ppm.TreatmentEffect(
            average_effect=0.0, effect_standard_deviation=4.0, coupling="comonotonic"
        ),
        np.array([0.0, 0.0]),
        np.array([-1.0, 1.0]),
    )
    drawn = ppm.draw_potential_outcomes(law, np.random.default_rng(0))
    # Patient 0 starts higher untreated but ends lower treated; exact difference equals tau.
    assert drawn.untreated[0] > drawn.untreated[1]
    assert drawn.treated[0] < drawn.treated[1]
    np.testing.assert_allclose(drawn.treated - drawn.untreated, drawn.individual_effects)
