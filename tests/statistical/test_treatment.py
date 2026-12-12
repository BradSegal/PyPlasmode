"""Statistical reference calculations, coupling checks and null controls for treatment effects."""

import numpy as np
import pytest
import statsmodels.api as sm

import pyplasmode as ppm
from pyplasmode.treatment import (
    BinaryPotentialOutcomes,
    BinaryPotentialOutcomesLaw,
    ContinuousPotentialOutcomes,
)

pytestmark = pytest.mark.statistical


def test_continuous_treatment_effects_match_ols_interaction_reference_and_couplings() -> None:
    rng = np.random.default_rng(401)
    population = ppm.Population(rng.normal(size=(40_000, 4)), ("A", "B", "C", "D"))
    outcome_spec = ppm.ContinuousOutcome(mean=100.0, standard_deviation=15.0, effect=5.0)
    residual_var = 15.0**2 - 5.0**2

    for coupling, expected_diff_var in (
        ("comonotonic", 0.0),
        ("independent", 2.0 * residual_var),
        ("countermonotonic", 4.0 * residual_var),
    ):
        calibrated = ppm.calibrate_treatment_population(
            population,
            truth=ppm.SparseTruth(features=("A",)),
            effect_truth=ppm.SparseTruth(features=("C",)),
            outcome=outcome_spec,
            treatment=ppm.TreatmentEffect(
                average_effect=-6.0,
                effect_standard_deviation=4.0,
                coupling=coupling,
            ),
            seed=3,
        )
        study = ppm.draw_treatment_plasmode(
            calibrated, indices=np.arange(population.sample_count), seed=5
        )
        assert isinstance(study.outcome, ContinuousPotentialOutcomes)
        realized_diff = study.outcome.treated - study.outcome.untreated
        assert float(realized_diff.mean()) == pytest.approx(-6.0, abs=0.25)
        residual_diff = realized_diff - study.outcome.individual_effects
        if expected_diff_var == 0.0:
            np.testing.assert_allclose(residual_diff, 0.0, atol=1e-12)
        else:
            assert float(np.var(residual_diff)) == pytest.approx(expected_diff_var, rel=0.05)

    # Randomized trial OLS reference recovery of ATE and CATE modifier slope.
    calibrated = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        effect_truth=ppm.SparseTruth(features=("C",)),
        outcome=outcome_spec,
        treatment=ppm.TreatmentEffect(
            average_effect=-6.0, effect_standard_deviation=4.0, coupling="comonotonic"
        ),
        seed=3,
    )
    study = ppm.draw_treatment_plasmode(
        calibrated, indices=np.arange(population.sample_count), seed=9
    )
    assert isinstance(study.outcome, ContinuousPotentialOutcomes)
    assign = np.random.default_rng(10).integers(0, 2, size=population.sample_count)
    observed = np.where(assign == 1, study.outcome.treated, study.outcome.untreated)
    design = np.column_stack(
        (
            np.ones(population.sample_count),
            study.truth.signal,
            assign,
            assign * study.effect_truth.signal,
        )
    )
    fitted = sm.OLS(observed, design).fit()
    assert fitted.params[0] == pytest.approx(100.0, abs=0.4)
    assert fitted.params[1] == pytest.approx(5.0, abs=0.4)
    assert fitted.params[2] == pytest.approx(-6.0, abs=0.4)
    assert fitted.params[3] == pytest.approx(4.0, abs=0.4)


def test_binary_treatment_effects_match_logit_reference_and_frechet_couplings() -> None:
    rng = np.random.default_rng(402)
    population = ppm.Population(rng.normal(size=(50_000, 4)), ("A", "B", "C", "D"))
    outcome_spec = ppm.BinaryOutcome(probability=0.30, odds_ratio=2.0)

    for coupling in ("comonotonic", "independent", "countermonotonic"):
        calibrated = ppm.calibrate_treatment_population(
            population,
            truth=ppm.SparseTruth(features=("A",)),
            effect_truth=ppm.SparseTruth(features=("C",)),
            outcome=outcome_spec,
            treatment=ppm.TreatmentEffect(
                average_effect=-0.08,
                effect_slope_per_sd=0.8,
                coupling=coupling,
            ),
            seed=7,
        )
        assert isinstance(calibrated.outcome_law, BinaryPotentialOutcomesLaw)
        p0 = calibrated.outcome_law.untreated_probabilities
        p1 = calibrated.outcome_law.treated_probabilities
        study = ppm.draw_treatment_plasmode(
            calibrated, indices=np.arange(population.sample_count), seed=8
        )
        assert isinstance(study.outcome, BinaryPotentialOutcomes)
        both_events = float(np.mean((study.outcome.untreated == 1) & (study.outcome.treated == 1)))
        if coupling == "comonotonic":
            expected_both = float(np.mean(np.minimum(p0, p1)))
        elif coupling == "independent":
            expected_both = float(np.mean(p0 * p1))
        else:
            expected_both = float(np.mean(np.maximum(p0 + p1 - 1.0, 0.0)))
        assert both_events == pytest.approx(expected_both, abs=0.01)
        assert float(np.mean(study.outcome.treated - study.outcome.untreated)) == pytest.approx(
            -0.08, abs=0.01
        )

    # Randomized trial logistic regression reference check.
    calibrated = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        effect_truth=ppm.SparseTruth(features=("C",)),
        outcome=outcome_spec,
        treatment=ppm.TreatmentEffect(
            average_effect=-0.08, effect_slope_per_sd=-0.8, coupling="comonotonic"
        ),
        seed=7,
    )
    study = ppm.draw_treatment_plasmode(
        calibrated, indices=np.arange(population.sample_count), seed=11
    )
    assert isinstance(study.outcome, BinaryPotentialOutcomes)
    assign = np.random.default_rng(12).integers(0, 2, size=population.sample_count)
    observed = np.where(assign == 1, study.outcome.treated, study.outcome.untreated)
    design = np.column_stack(
        (
            np.ones(population.sample_count),
            study.truth.signal,
            assign,
            assign * study.effect_truth.signal,
        )
    )
    fitted = sm.Logit(observed, design).fit(disp=False)
    assert fitted.params[0] == pytest.approx(
        float(calibrated.calibration["baseline_intercept"]), abs=0.06
    )
    assert fitted.params[1] == pytest.approx(
        float(calibrated.calibration["baseline_signal_coefficient"]), abs=0.06
    )
    assert fitted.params[2] == pytest.approx(
        float(calibrated.calibration["treated_intercept_shift"]), abs=0.08
    )
    assert fitted.params[3] == pytest.approx(
        float(calibrated.calibration["effect_slope_per_sd"]), abs=0.08
    )


def test_zero_ate_with_heterogeneity_recovers_zero_average_and_nonzero_modifier() -> None:
    rng = np.random.default_rng(403)
    population = ppm.Population(rng.normal(size=(40_000, 4)), ("A", "B", "C", "D"))
    calibrated = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        effect_truth=ppm.SparseTruth(features=("C",)),
        outcome=ppm.BinaryOutcome(probability=0.35, odds_ratio=1.5),
        treatment=ppm.TreatmentEffect(
            average_effect=0.0, effect_slope_per_sd=0.9, coupling="comonotonic"
        ),
        seed=1,
    )
    study = ppm.draw_treatment_plasmode(
        calibrated, indices=np.arange(population.sample_count), seed=2
    )
    assert isinstance(study.outcome, BinaryPotentialOutcomes)
    assert float(np.mean(study.outcome.treated - study.outcome.untreated)) == pytest.approx(
        0.0, abs=0.01
    )
    assert calibrated.effect_standard_deviation > 0.1
    # Positive and negative individual effects both occur.
    assert np.any(calibrated.individual_effects > 0.1)
    assert np.any(calibrated.individual_effects < -0.1)
    # Null treatment control under independent coupling gives zero ATE and zero interaction.
    null_calibrated = ppm.calibrate_treatment_population(
        population,
        truth=ppm.SparseTruth(features=("A",)),
        effect_truth=ppm.SparseTruth(features=("C",)),
        outcome=ppm.BinaryOutcome(probability=0.35, odds_ratio=1.5),
        treatment=ppm.TreatmentEffect(
            average_effect=0.0, effect_slope_per_sd=0.0, coupling="independent"
        ),
        seed=1,
    )
    null_study = ppm.draw_treatment_plasmode(
        null_calibrated, indices=np.arange(population.sample_count), seed=3
    )
    assert isinstance(null_study.outcome, BinaryPotentialOutcomes)
    assert float(
        np.mean(null_study.outcome.treated - null_study.outcome.untreated)
    ) == pytest.approx(0.0, abs=0.01)
