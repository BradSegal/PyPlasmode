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
    assert base.average_effect == pytest.approx(-6.0, abs=1e-12)
    assert base.effect_standard_deviation == pytest.approx(4.0, abs=1e-12)
    np.testing.assert_array_equal(
        base.individual_effects,
        base.outcome_law.treated_means - base.outcome_law.untreated_means,
    )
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


def test_binary_potential_outcomes_match_exact_ate_log_odds_and_couplings() -> None:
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
                effect_slope_per_sd=-0.7,
                coupling=coupling,
            ),
            seed=12,
        )

    base = laws["comonotonic"]
    assert isinstance(base.outcome_law, BinaryPotentialOutcomesLaw)
    assert float(base.outcome_law.untreated_probabilities.mean()) == pytest.approx(0.25, abs=1e-10)
    assert float(base.outcome_law.treated_probabilities.mean()) == pytest.approx(0.19, abs=1e-10)
    assert base.average_effect == pytest.approx(-0.06, abs=1e-10)
    assert base.effect_standard_deviation == pytest.approx(
        float(base.calibration["effect_standard_deviation"]), abs=1e-12
    )
    assert base.effect_standard_deviation > 0.0
    assert base.calibration["effect_slope_per_sd"] == pytest.approx(-0.7)
    assert base.calibration["effect_odds_ratio"] == pytest.approx(float(np.exp(-0.7)))
    np.testing.assert_array_equal(
        base.individual_effects,
        base.outcome_law.treated_probabilities - base.outcome_law.untreated_probabilities,
    )
    assert np.all(
        (base.outcome_law.treated_probabilities > 0.0)
        & (base.outcome_law.treated_probabilities < 1.0)
    )
    assert base.coupling == "comonotonic"
    # Negative effect_slope_per_sd gives stronger risk reduction as C increases.
    assert np.corrcoef(base.effect_truth.signal, base.individual_effects)[0, 1] < -0.5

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

    # Under comonotonic coupling, each patient's direction matches the sign of their own tau_i.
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


def test_binary_treatment_supports_positive_negative_and_zero_log_odds_slope() -> None:
    population = _population()
    constant_or = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        outcome=ppm.BinaryOutcome(probability=0.20, target_auc=0.75),
        treatment=ppm.TreatmentEffect(average_effect=-0.05, coupling="comonotonic"),
        seed=2,
    )
    assert constant_or.calibration["effect_slope_per_sd"] == pytest.approx(0.0)
    assert constant_or.calibration["effect_odds_ratio"] == pytest.approx(1.0)
    assert constant_or.average_effect == pytest.approx(-0.05, abs=1e-10)
    assert constant_or.effect_truth.kind == "null"

    # Positive log-odds slope raises treatment log-odds as C rises; negative lowers it.
    pos = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        effect_truth=ppm.SparseTruth(features=("C",)),
        outcome=ppm.BinaryOutcome(probability=0.20, odds_ratio=2.0),
        treatment=ppm.TreatmentEffect(
            average_effect=-0.05, effect_slope_per_sd=0.7, coupling="comonotonic"
        ),
        seed=2,
    )
    neg = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        effect_truth=ppm.SparseTruth(features=("C",)),
        outcome=ppm.BinaryOutcome(probability=0.20, odds_ratio=2.0),
        treatment=ppm.TreatmentEffect(
            average_effect=-0.05, effect_slope_per_sd=-0.7, coupling="comonotonic"
        ),
        seed=2,
    )
    assert np.corrcoef(pos.effect_truth.signal, pos.individual_effects)[0, 1] > 0.5
    assert np.corrcoef(neg.effect_truth.signal, neg.individual_effects)[0, 1] < -0.5

    # Exact hand-checked slope from review: log(1.2813958438523105) maps [0.1, 0.3] -> [0.05, 0.25].
    scores = np.array([-1.0, 1.0])
    exact = ppm.calibrate_potential_outcomes(
        ppm.BinaryOutcome(probability=0.2, risk_difference=0.1),
        ppm.TreatmentEffect(
            average_effect=-0.05,
            effect_slope_per_sd=float(np.log(1.2813958438523105)),
            coupling="comonotonic",
        ),
        scores,
        scores,
    )
    np.testing.assert_allclose(exact.treated_probabilities, [0.05, 0.25], atol=1e-10)
    np.testing.assert_allclose(exact.individual_effects, [-0.05, -0.05], atol=1e-10)
    assert exact.effect_standard_deviation == pytest.approx(0.0, abs=1e-10)


def test_null_treatment_effect_leaves_treated_and_untreated_identical_under_comonotonic() -> None:
    population = _population(150)
    binary = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        outcome=ppm.BinaryOutcome(probability=0.2, odds_ratio=2.0),
        treatment=ppm.TreatmentEffect(
            average_effect=0.0, effect_slope_per_sd=0.0, coupling="comonotonic"
        ),
        seed=1,
    )
    np.testing.assert_array_equal(binary.individual_effects, 0.0)
    assert binary.effect_standard_deviation == 0.0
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


def test_treatment_effect_contracts_reject_invalid_and_unattainable_settings() -> None:
    signal = np.random.default_rng(1).normal(size=200)
    with pytest.raises(ppm.OutcomeSpecificationError, match="at most one"):
        ppm.TreatmentEffect(
            0.0, effect_slope_per_sd=0.5, effect_standard_deviation=0.05, coupling="comonotonic"
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="non-negative"):
        ppm.TreatmentEffect(0.0, effect_standard_deviation=-0.01, coupling="comonotonic")
    with pytest.raises(ppm.OutcomeSpecificationError, match="finite"):
        ppm.TreatmentEffect(0.0, effect_slope_per_sd=np.inf, coupling="comonotonic")
    with pytest.raises(ppm.OutcomeSpecificationError, match="use effect_slope_per_sd"):
        ppm.calibrate_potential_outcomes(
            ppm.BinaryOutcome(0.20, odds_ratio=2.0),
            ppm.TreatmentEffect(0.0, effect_standard_deviation=0.05, coupling="comonotonic"),
            signal,
            signal,
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="only supported for BinaryOutcome"):
        ppm.calibrate_potential_outcomes(
            ppm.ContinuousOutcome(0.0, 1.0, effect=0.5),
            ppm.TreatmentEffect(0.5, effect_slope_per_sd=0.4, coupling="comonotonic"),
            signal,
            signal,
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="BinaryOutcome and ContinuousOutcome"):
        ppm.calibrate_potential_outcomes(
            ppm.CountOutcome(2.0, 1.5),  # type: ignore[arg-type]
            ppm.TreatmentEffect(0.5, coupling="comonotonic"),
            signal,
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="Supply a varying effect modifier"):
        ppm.calibrate_potential_outcomes(
            ppm.ContinuousOutcome(0.0, 1.0, effect=0.5),
            ppm.TreatmentEffect(0.5, effect_standard_deviation=0.2, coupling="comonotonic"),
            signal,
        )
    with pytest.raises(ppm.OutcomeSpecificationError, match="Supply a varying effect modifier"):
        ppm.calibrate_potential_outcomes(
            ppm.BinaryOutcome(0.20, odds_ratio=2.0),
            ppm.TreatmentEffect(
                average_effect=0.0, effect_slope_per_sd=0.5, coupling="comonotonic"
            ),
            signal,
        )
    with pytest.raises(ppm.CalibrationError, match=r"attainable range \(-0\.1, 0\.9\)"):
        ppm.calibrate_potential_outcomes(
            ppm.BinaryOutcome(0.10, odds_ratio=2.0),
            ppm.TreatmentEffect(
                average_effect=-0.10, effect_slope_per_sd=0.5, coupling="comonotonic"
            ),
            signal,
            signal,
        )
    with pytest.raises(ppm.CalibrationError, match=r"attainable range \(-0\.2, 0\.8\)"):
        ppm.calibrate_potential_outcomes(
            ppm.BinaryOutcome(0.20, odds_ratio=2.0),
            ppm.TreatmentEffect(
                average_effect=0.85, effect_slope_per_sd=0.5, coupling="comonotonic"
            ),
            signal,
            signal,
        )
    # Exact boundary effects (-p0 and 1 - p0) are refused even if mean(p0) drifts by 1 ULP.
    for p0_target in (0.15, 0.35, 0.7):
        for boundary_ate in (-p0_target, 1.0 - p0_target):
            with pytest.raises(ppm.CalibrationError, match="attainable range"):
                ppm.calibrate_potential_outcomes(
                    ppm.BinaryOutcome(p0_target, odds_ratio=2.7),
                    ppm.TreatmentEffect(
                        average_effect=boundary_ate,
                        effect_slope_per_sd=-0.5,
                        coupling="comonotonic",
                    ),
                    signal,
                    signal,
                )


def test_unrepresentable_continuous_treatment_effects_are_refused() -> None:
    scores = np.array([-1.0, 1.0])
    with pytest.raises(ppm.CalibrationError, match="cannot be represented"):
        ppm.calibrate_potential_outcomes(
            ppm.ContinuousOutcome(1e17, 5.0, effect=0.0),
            ppm.TreatmentEffect(
                average_effect=1.0, effect_standard_deviation=2.0, coupling="comonotonic"
            ),
            scores,
            scores,
        )


def test_badly_scaled_scores_in_treatment_calibration_are_refused() -> None:
    nearly_equal = np.array([1.0, np.nextafter(1.0, 2.0)])
    with pytest.raises(ppm.CalibrationError, match="rescale"):
        ppm.calibrate_potential_outcomes(
            ppm.ContinuousOutcome(10.0, 5.0, effect=3.0),
            ppm.TreatmentEffect(
                average_effect=-2.0, effect_standard_deviation=1.0, coupling="comonotonic"
            ),
            nearly_equal,
            nearly_equal,
        )


def test_treatment_effect_truth_supports_recovery_evaluation_and_non_logit_baseline() -> None:
    population = _population(200)
    calibrated = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        effect_truth=ppm.SparseTruth(features=("C", "D")),
        outcome=ppm.BinaryOutcome(probability=0.30, risk_difference=0.03),
        treatment=ppm.TreatmentEffect(
            average_effect=-0.05, effect_slope_per_sd=0.4, coupling="comonotonic"
        ),
        seed=9,
    )
    study = ppm.draw_treatment_plasmode(calibrated, sample_size=100, seed=10)
    ranking = ("C", "D", "A", "B")
    modifier_recovery = ppm.evaluate_ranking(ranking, study.effect_truth, depths=(2,))
    prognostic_recovery = ppm.evaluate_ranking(ranking, study.truth, depths=(2,))
    assert modifier_recovery.at_depth[0].recall == 1.0
    assert prognostic_recovery.at_depth[0].recall == 0.0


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
    assert drawn.untreated[0] > drawn.untreated[1]
    assert drawn.treated[0] < drawn.treated[1]
    np.testing.assert_allclose(drawn.treated - drawn.untreated, drawn.individual_effects)


def test_rare_binary_modifier_rounding_to_one_remains_valid_across_couplings() -> None:
    flag = np.zeros(10_000)
    flag[0] = 1.0
    sig = np.random.default_rng(0).normal(size=10_000)
    for coupling in ("comonotonic", "independent", "countermonotonic"):
        law = ppm.calibrate_potential_outcomes(
            ppm.BinaryOutcome(0.5, odds_ratio=3.0),
            ppm.TreatmentEffect(average_effect=0.0, effect_slope_per_sd=0.5, coupling=coupling),
            sig,
            flag,
        )
        assert law.average_effect == pytest.approx(0.0, abs=1e-10)
        assert np.all((law.treated_probabilities >= 0.0) & (law.treated_probabilities <= 1.0))
        assert law.treated_probabilities[0] == 1.0
        np.testing.assert_array_equal(
            law.individual_effects, law.treated_probabilities - law.untreated_probabilities
        )
        drawn = ppm.draw_potential_outcomes(law, np.random.default_rng(1))
        assert drawn.treated[0] == 1

    # Positive log-odds slope can still yield a more negative risk difference at higher p0.
    scores = np.array([-1.0, 1.0])
    small_pos = ppm.calibrate_potential_outcomes(
        ppm.BinaryOutcome(0.2, risk_difference=0.1),
        ppm.TreatmentEffect(
            average_effect=-0.05, effect_slope_per_sd=float(np.log(1.1)), coupling="comonotonic"
        ),
        scores,
        scores,
    )
    assert small_pos.individual_effects[0] == pytest.approx(-0.03745, abs=1e-4)
    assert small_pos.individual_effects[1] == pytest.approx(-0.06255, abs=1e-4)


def test_treatment_requires_a_coupling_and_explains_the_choices() -> None:
    with pytest.raises(ppm.OutcomeSpecificationError, match="Choose a coupling") as missing:
        ppm.TreatmentEffect(0.0)
    with pytest.raises(ppm.OutcomeSpecificationError) as invalid:
        ppm.TreatmentEffect(0.0, coupling="unknown")  # type: ignore[arg-type]
    assert str(invalid.value) == str(missing.value)
    assert "comonotonic: Both outcomes share" in str(missing.value)
    assert "independent: Each outcome gets an independent draw" in str(missing.value)
    assert "countermonotonic: The two draws have opposite ranks" in str(missing.value)


def test_constant_product_interaction_is_refused_as_effect_modifier() -> None:
    X = np.array([[0.1, 0.0], [0.2, 0.0], [-0.1, 0.0], [-0.2, 0.0], [0.0, 1.0], [0.0, -1.0]])
    with pytest.raises(ValueError, match=r"interaction signal.*features never occur together"):
        ppm.calibrate_treatment_population(
            ppm.Population(X, ("a", "b")),
            truth=ppm.NullTruth(),
            effect_truth=ppm.InteractionTruth(("a", "b"), operation="product"),
            outcome=ppm.BinaryOutcome(probability=0.5, odds_ratio=1.0),
            treatment=ppm.TreatmentEffect(
                average_effect=0.0, effect_slope_per_sd=float(np.log(3.0)), coupling="comonotonic"
            ),
            seed=0,
        )
