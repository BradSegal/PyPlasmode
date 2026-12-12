"""Calibrate and simulate potential outcomes with individual treatment effects."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit

from pyplasmode._validation import integer
from pyplasmode.data import Population, SamplingMethod
from pyplasmode.generate import _draw_population_rows
from pyplasmode.outcomes import (
    BinaryOutcome,
    BinaryOutcomeLaw,
    CalibrationError,
    CalibrationResult,
    ContinuousOutcome,
    ContinuousOutcomeLaw,
    OutcomeSpecificationError,
    ParameterValue,
    _check_expected,
    _float_param,
    _logit_intercept,
    _oracle_auc,
    _readonly,
    _select_row_indices,
    _signal_stats,
    calibrate_outcome,
)
from pyplasmode.structures import FeatureSets
from pyplasmode.truth import MaterializedTruth, NullTruth, TruthSpec, materialize_truth

type PotentialOutcomeCoupling = Literal["comonotonic", "independent", "countermonotonic"]


@dataclass(frozen=True, slots=True)
class TreatmentEffect:
    """Specify average and individual-level treatment effects and potential-outcome coupling.

    Observed data show only one of `untreated` or `treated` for each patient and can never
    identify the joint distribution linking the two potential outcomes of one patient. The
    `coupling` setting states that untestable joint assumption explicitly:

    - `"comonotonic"` (default): shared latent uniform or shared residual noise (conditional
      Fréchet upper bound given features). Conditional on features, residual ranks match across
      arms and each binary patient's realised direction follows the sign of their own `tau_i`;
      when treatment effects vary with features, population ranks across patients can still
      reverse and individual effects can take opposite signs.
    - `"independent"`: conditional independence given features (`Y(0) ⊥ Y(1) | X`).
    - `"countermonotonic"`: opposite latent uniform or negated residual noise (conditional Fréchet
      lower bound given features).

    Marginal truths (`untreated_probabilities`, `treated_probabilities`, `untreated_means`,
    `treated_means` and `individual_effects`) are identical under all three couplings.

    Attributes:
        average_effect: Target population mean of individual treatment effects
            `E[Y(1) - Y(0)]` (risk difference for binary outcomes; mean difference for continuous
            outcomes).
        effect_standard_deviation: Target population standard deviation of individual treatment
            effects `SD(E[Y(1) - Y(0) | X])`, finite and non-negative. Works for both binary and
            continuous outcomes. For binary outcomes, searches non-negative treatment log-odds
            slopes in `[0, 8]` and chooses the smallest non-negative solution when multiple roots
            exist. Mutually exclusive with `effect_odds_ratio`.
        effect_odds_ratio: Positive finite multiplier on the treatment odds ratio per standard
            deviation of the effect-modifier signal (binary outcomes only). A ratio above one
            raises the treatment log-odds at fixed baseline risk; when the modifier correlates
            with baseline risk, absolute risk differences may still move in the opposite direction
            at small positive slopes. Mutually exclusive with `effect_standard_deviation`. When
            both heterogeneity fields are `None`, continuous outcomes have zero effect spread and
            binary outcomes have a constant treatment odds ratio (`effect_odds_ratio = 1.0`).
        coupling: Joint assumption linking `(Y_i(0), Y_i(1))` for the same patient.
    """

    average_effect: float
    effect_standard_deviation: float | None = None
    effect_odds_ratio: float | None = None
    coupling: PotentialOutcomeCoupling = "comonotonic"

    def __post_init__(self) -> None:
        if not np.isfinite(self.average_effect):
            raise OutcomeSpecificationError("average_effect must be finite")
        if self.effect_standard_deviation is not None and self.effect_odds_ratio is not None:
            raise OutcomeSpecificationError(
                "specify at most one of effect_standard_deviation or effect_odds_ratio"
            )
        if self.effect_standard_deviation is not None and (
            not np.isfinite(self.effect_standard_deviation) or self.effect_standard_deviation < 0.0
        ):
            raise OutcomeSpecificationError(
                "effect_standard_deviation must be finite and non-negative"
            )
        if self.effect_odds_ratio is not None and (
            not np.isfinite(self.effect_odds_ratio) or self.effect_odds_ratio <= 0.0
        ):
            raise OutcomeSpecificationError("effect_odds_ratio must be finite and positive")
        if self.coupling not in {"comonotonic", "independent", "countermonotonic"}:
            raise OutcomeSpecificationError(
                "coupling must be comonotonic, independent or countermonotonic"
            )


@dataclass(frozen=True, slots=True)
class BinaryPotentialOutcomesLaw:
    """Calibrated binary potential-outcomes law with per-patient treated and untreated risks.

    Attributes:
        outcome: Baseline (untreated) binary outcome specification.
        treatment: Treatment-effect and coupling specification.
        calibration: Combined calibration parameters, including coupling and effect spread.
        baseline_calibration: Calibration result of the untreated outcome model.
        signal: Read-only standardised baseline risk score.
        effect_signal: Read-only standardised effect-modifier score.
        untreated_probabilities: Read-only `P(Y_i(0) = 1 | X_i)` for every row.
        treated_probabilities: Read-only `P(Y_i(1) = 1 | X_i)` for every row.
        individual_effects: Read-only `P(Y_i(1) = 1 | X_i) - P(Y_i(0) = 1 | X_i)` for every row.
        coupling: Joint assumption linking `(Y_i(0), Y_i(1))`.
    """

    outcome: BinaryOutcome
    treatment: TreatmentEffect
    calibration: CalibrationResult
    baseline_calibration: CalibrationResult
    signal: NDArray[np.float64]
    effect_signal: NDArray[np.float64]
    untreated_probabilities: NDArray[np.float64]
    treated_probabilities: NDArray[np.float64]
    individual_effects: NDArray[np.float64]
    coupling: PotentialOutcomeCoupling

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", _readonly(self.signal))
        object.__setattr__(self, "effect_signal", _readonly(self.effect_signal))
        object.__setattr__(self, "untreated_probabilities", _readonly(self.untreated_probabilities))
        object.__setattr__(self, "treated_probabilities", _readonly(self.treated_probabilities))
        object.__setattr__(self, "individual_effects", _readonly(self.individual_effects))

    @property
    def sample_count(self) -> int:
        """Return the number of calibrated rows."""
        return int(self.signal.size)


@dataclass(frozen=True, slots=True)
class ContinuousPotentialOutcomesLaw:
    """Calibrated Gaussian potential-outcomes law with per-patient conditional treatment effects.

    Attributes:
        outcome: Baseline (untreated) continuous outcome specification.
        treatment: Treatment-effect and coupling specification.
        calibration: Combined calibration parameters, including coupling and effect spread.
        baseline_calibration: Calibration result of the untreated outcome model.
        signal: Read-only standardised baseline risk score.
        effect_signal: Read-only standardised effect-modifier score.
        untreated_means: Read-only `E[Y_i(0) | X_i]` for every row.
        treated_means: Read-only `E[Y_i(1) | X_i]` for every row.
        individual_effects: Read-only `E[Y_i(1) - Y_i(0) | X_i]` for every row.
        residual_standard_deviation: Conditional Gaussian noise standard deviation shared by both
            potential outcomes.
        coupling: Joint assumption linking `(Y_i(0), Y_i(1))`.
    """

    outcome: ContinuousOutcome
    treatment: TreatmentEffect
    calibration: CalibrationResult
    baseline_calibration: CalibrationResult
    signal: NDArray[np.float64]
    effect_signal: NDArray[np.float64]
    untreated_means: NDArray[np.float64]
    treated_means: NDArray[np.float64]
    individual_effects: NDArray[np.float64]
    residual_standard_deviation: float
    coupling: PotentialOutcomeCoupling

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", _readonly(self.signal))
        object.__setattr__(self, "effect_signal", _readonly(self.effect_signal))
        object.__setattr__(self, "untreated_means", _readonly(self.untreated_means))
        object.__setattr__(self, "treated_means", _readonly(self.treated_means))
        object.__setattr__(self, "individual_effects", _readonly(self.individual_effects))

    @property
    def sample_count(self) -> int:
        """Return the number of calibrated rows."""
        return int(self.signal.size)


type PotentialOutcomesLaw = BinaryPotentialOutcomesLaw | ContinuousPotentialOutcomesLaw


@dataclass(frozen=True, slots=True)
class BinaryPotentialOutcomes:
    """Simulated binary potential outcomes with and without treatment for each row.

    Attributes:
        untreated: Read-only binary outcomes `Y(0)` without treatment.
        treated: Read-only binary outcomes `Y(1)` with treatment.
        untreated_probabilities: Read-only true `P(Y_i(0) = 1 | X_i)` in row order.
        treated_probabilities: Read-only true `P(Y_i(1) = 1 | X_i)` in row order.
        individual_effects: Read-only true risk differences `p1 - p0` in row order.
        coupling: Joint assumption linking `(Y_i(0), Y_i(1))`.
        calibration: Calibration parameters of the fixed law.
    """

    untreated: NDArray[np.int8]
    treated: NDArray[np.int8]
    untreated_probabilities: NDArray[np.float64]
    treated_probabilities: NDArray[np.float64]
    individual_effects: NDArray[np.float64]
    coupling: PotentialOutcomeCoupling
    calibration: CalibrationResult

    def __post_init__(self) -> None:
        object.__setattr__(self, "untreated", _readonly(self.untreated))
        object.__setattr__(self, "treated", _readonly(self.treated))
        object.__setattr__(self, "untreated_probabilities", _readonly(self.untreated_probabilities))
        object.__setattr__(self, "treated_probabilities", _readonly(self.treated_probabilities))
        object.__setattr__(self, "individual_effects", _readonly(self.individual_effects))


@dataclass(frozen=True, slots=True)
class ContinuousPotentialOutcomes:
    """Simulated continuous potential outcomes with and without treatment for each row.

    Attributes:
        untreated: Read-only outcomes `Y(0)` without treatment.
        treated: Read-only outcomes `Y(1)` with treatment.
        untreated_means: Read-only true conditional means `E[Y_i(0) | X_i]` in row order.
        treated_means: Read-only true conditional means `E[Y_i(1) | X_i]` in row order.
        individual_effects: Read-only true conditional effects `mu1 - mu0` in row order.
        coupling: Joint assumption linking `(Y_i(0), Y_i(1))`.
        calibration: Calibration parameters of the fixed law.
    """

    untreated: NDArray[np.float64]
    treated: NDArray[np.float64]
    untreated_means: NDArray[np.float64]
    treated_means: NDArray[np.float64]
    individual_effects: NDArray[np.float64]
    coupling: PotentialOutcomeCoupling
    calibration: CalibrationResult

    def __post_init__(self) -> None:
        object.__setattr__(self, "untreated", _readonly(self.untreated))
        object.__setattr__(self, "treated", _readonly(self.treated))
        object.__setattr__(self, "untreated_means", _readonly(self.untreated_means))
        object.__setattr__(self, "treated_means", _readonly(self.treated_means))
        object.__setattr__(self, "individual_effects", _readonly(self.individual_effects))


type GeneratedPotentialOutcomes = BinaryPotentialOutcomes | ContinuousPotentialOutcomes


@dataclass(frozen=True, slots=True)
class CalibratedTreatmentPopulation:
    """A population with fixed prognostic truth, effect-modifier truth and potential-outcomes law.

    Attributes:
        population: Source feature matrix and feature IDs.
        truth: Prognostic (baseline risk) generating score and recovery targets.
        effect_truth: Predictive (treatment-effect modifier) generating score and recovery targets.
        outcome_law: Fixed potential-outcomes law calibrated once on `population`.
        seed: Non-negative seed used to materialise both signals.
    """

    population: Population
    truth: MaterializedTruth
    effect_truth: MaterializedTruth
    outcome_law: PotentialOutcomesLaw
    seed: int

    @property
    def calibration(self) -> CalibrationResult:
        """Return the fixed potential-outcomes calibration parameters."""
        return self.outcome_law.calibration

    @property
    def individual_effects(self) -> NDArray[np.float64]:
        """Return each patient's true conditional treatment effect."""
        return self.outcome_law.individual_effects

    @property
    def coupling(self) -> PotentialOutcomeCoupling:
        """Return the joint assumption linking each patient's two potential outcomes."""
        return self.outcome_law.coupling

    @property
    def sample_count(self) -> int:
        """Return the number of rows in the calibrated population."""
        return self.population.sample_count

    @property
    def feature_ids(self) -> tuple[str, ...]:
        """Return feature IDs in column order."""
        return self.population.feature_ids


@dataclass(frozen=True, slots=True)
class TreatmentPlasmode:
    """Sampled features paired with simulated treated and untreated potential outcomes.

    Attributes:
        X: Read-only feature matrix in draw order.
        feature_ids: Feature IDs in column order.
        outcome: Simulated potential outcomes (`untreated`, `treated`) and true individual effects.
        truth: Prognostic generating score and recovery targets sliced to drawn rows.
        effect_truth: Treatment-effect modifier score and recovery targets sliced to drawn rows.
        source_indices: Read-only zero-based indices into the calibrated population.
        seed: Non-negative seed used to draw this study.
        sampling_method: Whether rows were drawn with or without replacement.
    """

    X: NDArray[np.float64]
    feature_ids: tuple[str, ...]
    outcome: GeneratedPotentialOutcomes
    truth: MaterializedTruth
    effect_truth: MaterializedTruth
    source_indices: NDArray[np.int64]
    seed: int
    sampling_method: SamplingMethod


def _treated_binary_probabilities(
    eta0: NDArray[np.float64],
    z_effect: NDArray[np.float64],
    beta_effect: float,
    treated_target: float,
) -> tuple[float, NDArray[np.float64]]:
    offset = eta0 + beta_effect * z_effect
    gamma0 = _logit_intercept(offset, treated_target)
    return gamma0, expit(gamma0 + offset)


def _find_extremum(
    func: Callable[[float], float],
    lo: float,
    hi: float,
    *,
    minimize: bool,
) -> tuple[float, float]:
    """Locate a 1D extremum on [lo, hi] to near machine precision."""
    objective = func if minimize else (lambda x: -func(x))
    opt = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12})
    center = float(opt.x)
    # Polish past SciPy's sqrt(eps) Brent tolerance using golden-section search.
    left = max(lo, center - 1e-6)
    right = min(hi, center + 1e-6)
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    x1 = right - phi * (right - left)
    x2 = left + phi * (right - left)
    f1 = objective(x1)
    f2 = objective(x2)
    for _ in range(40):
        if f1 < f2:
            right = x2
            x2, f2 = x1, f1
            x1 = right - phi * (right - left)
            f1 = objective(x1)
        else:
            left = x1
            x1, f1 = x2, f2
            x2 = left + phi * (right - left)
            f2 = objective(x2)
    best_x = x1 if f1 < f2 else x2
    best_value = func(best_x)
    return float(best_x), float(best_value)


def _solve_binary_effect_coefficient(
    eta0: NDArray[np.float64],
    p0: NDArray[np.float64],
    z_effect: NDArray[np.float64],
    treated_target: float,
    target_sd: float,
    *,
    s0: float,
) -> float:
    """Find the smallest non-negative treatment log-odds slope in [0, 8] matching `target_sd`."""
    if np.isclose(target_sd, s0, rtol=1e-10, atol=1e-12):
        return 0.0
    if np.ptp(z_effect) == 0.0:
        raise CalibrationError(
            "effect_standard_deviation differing from constant-odds-ratio heterogeneity is "
            "unattainable with a constant effect signal"
        )
    limit = 8.0

    def spread(beta: float) -> float:
        _, candidate = _treated_binary_probabilities(eta0, z_effect, beta, treated_target)
        return float(np.std(candidate - p0))

    grid = (0.0, 0.05, 0.15, 0.3, 0.5, 0.8, 1.2, 1.8, 2.5, 3.5, 5.0, 6.5, limit)
    values = [s0, *(spread(beta) for beta in grid[1:])]
    diffs = [value - target_sd for value in values]
    for index in range(len(grid) - 1):
        left_b, right_b = grid[index], grid[index + 1]
        left_d, right_d = diffs[index], diffs[index + 1]
        if np.isclose(right_d, 0.0, rtol=1e-10, atol=1e-12):
            return right_b
        if (left_d < 0.0 < right_d) or (left_d > 0.0 > right_d):
            return float(
                brentq(
                    lambda beta: spread(beta) - target_sd,
                    left_b,
                    right_b,
                    xtol=1e-12,
                    rtol=1e-12,
                )
            )

    if target_sd < s0:
        best_index = int(np.argmin(values))
        lo = grid[max(0, best_index - 1)]
        hi = grid[min(len(grid) - 1, best_index + 1)]
        beta_min, s_min = _find_extremum(spread, lo, hi, minimize=True)
        if np.isclose(s_min, target_sd, rtol=1e-8, atol=1e-10):
            return beta_min
        if s_min < target_sd:
            return float(
                brentq(
                    lambda beta: spread(beta) - target_sd,
                    lo,
                    beta_min,
                    xtol=1e-12,
                    rtol=1e-12,
                )
            )
        raise CalibrationError(
            f"effect_standard_deviation {target_sd:g} is below the minimum attainable spread "
            f"({s_min:g}) in the supported log-odds bracket [0, {limit:g}]"
        )

    best_index = int(np.argmax(values))
    lo = grid[max(0, best_index - 1)]
    hi = grid[min(len(grid) - 1, best_index + 1)]
    beta_max, s_max = _find_extremum(spread, lo, hi, minimize=False)
    if np.isclose(s_max, target_sd, rtol=1e-8, atol=1e-10):
        return beta_max
    if s_max > target_sd:
        return float(
            brentq(
                lambda beta: spread(beta) - target_sd,
                lo,
                beta_max,
                xtol=1e-12,
                rtol=1e-12,
            )
        )
    raise CalibrationError(
        f"effect_standard_deviation {target_sd:g} exceeds the maximum attainable spread "
        f"({s_max:g}) in the supported log-odds bracket [0, {limit:g}]"
    )


def _calibrate_binary_potential_outcomes(
    outcome: BinaryOutcome,
    treatment: TreatmentEffect,
    signal: NDArray[np.float64],
    z_effect: NDArray[np.float64],
) -> BinaryPotentialOutcomesLaw:
    baseline = calibrate_outcome(outcome, signal)
    assert isinstance(baseline, BinaryOutcomeLaw)
    p0 = baseline.probabilities
    if np.any((p0 <= 0.0) | (p0 >= 1.0)):
        raise CalibrationError(
            "binary potential outcomes require untreated probabilities strictly inside (0, 1)"
        )
    treated_target = float(outcome.probability + treatment.average_effect)
    if not 0.0 < treated_target < 1.0:
        raise CalibrationError(
            "treated average probability (baseline probability + average_effect) must lie in (0, 1)"
        )
    raw_intercept = _float_param(baseline.calibration, "intercept")
    raw_beta0 = _float_param(baseline.calibration, "signal_coefficient")
    if baseline.calibration.family == "bernoulli_logit":
        eta0 = raw_intercept + raw_beta0 * baseline.signal
    else:
        eta0 = np.asarray(np.log(p0) - np.log1p(-p0), dtype=np.float64)

    if treatment.effect_standard_deviation is None:
        odds_ratio = (
            1.0 if treatment.effect_odds_ratio is None else float(treatment.effect_odds_ratio)
        )
        if np.ptp(z_effect) == 0.0 and odds_ratio != 1.0:
            raise OutcomeSpecificationError(
                "a constant effect signal cannot carry a non-unit effect_odds_ratio"
            )
        beta_effect = float(np.log(odds_ratio))
        if treatment.average_effect == 0.0 and beta_effect == 0.0:
            gamma0 = 0.0
            p1 = np.array(p0, copy=True)
        else:
            gamma0, p1 = _treated_binary_probabilities(eta0, z_effect, beta_effect, treated_target)
        tau = p1 - p0
    else:
        target_sd = float(treatment.effect_standard_deviation)
        if treatment.average_effect == 0.0:
            gamma0_zero = 0.0
            p1_zero = np.array(p0, copy=True)
            s0 = 0.0
        else:
            gamma0_zero, p1_zero = _treated_binary_probabilities(
                eta0, z_effect, 0.0, treated_target
            )
            s0 = float(np.std(p1_zero - p0))
        beta_effect = _solve_binary_effect_coefficient(
            eta0, p0, z_effect, treated_target, target_sd, s0=s0
        )
        if beta_effect == 0.0:
            gamma0 = gamma0_zero
            p1 = p1_zero
        else:
            gamma0, p1 = _treated_binary_probabilities(eta0, z_effect, beta_effect, treated_target)
        tau = p1 - p0
        _check_expected("effect_standard_deviation", target_sd, float(np.std(tau)))

    _check_expected("average_effect", treatment.average_effect, float(np.mean(tau)))
    realized_sd = float(np.std(tau))
    treated_auc = _oracle_auc(p1)
    parameters: list[tuple[str, ParameterValue]] = [
        ("baseline_intercept", raw_intercept),
        ("baseline_signal_coefficient", raw_beta0),
        ("treated_intercept_shift", gamma0),
        ("effect_signal_coefficient", beta_effect),
        ("effect_odds_ratio", float(np.exp(beta_effect))),
        ("average_effect", float(treatment.average_effect)),
        ("effect_standard_deviation", realized_sd),
        ("untreated_probability", float(outcome.probability)),
        ("treated_probability", treated_target),
        ("coupling", treatment.coupling),
    ]
    if treated_auc is not None:
        parameters.append(("treated_oracle_auc", treated_auc))
    calibration = CalibrationResult(
        "bernoulli_logit_potential_outcomes",
        tuple(parameters),
        (),
        baseline.calibration.oracle_auc,
        outcome.target_auc,
    )
    return BinaryPotentialOutcomesLaw(
        outcome,
        treatment,
        calibration,
        baseline.calibration,
        baseline.signal,
        z_effect,
        p0,
        p1,
        tau,
        treatment.coupling,
    )


def _calibrate_continuous_potential_outcomes(
    outcome: ContinuousOutcome,
    treatment: TreatmentEffect,
    signal: NDArray[np.float64],
    z_effect: NDArray[np.float64],
) -> ContinuousPotentialOutcomesLaw:
    if treatment.effect_odds_ratio is not None:
        raise OutcomeSpecificationError("effect_odds_ratio is only supported for BinaryOutcome")
    effect_sd = (
        0.0
        if treatment.effect_standard_deviation is None
        else float(treatment.effect_standard_deviation)
    )
    if np.ptp(z_effect) == 0.0 and effect_sd > 0.0:
        raise OutcomeSpecificationError(
            "a constant effect signal cannot vary continuous treatment effects"
        )
    baseline = calibrate_outcome(outcome, signal)
    assert isinstance(baseline, ContinuousOutcomeLaw)
    untreated_means = baseline.means
    tau = np.asarray(treatment.average_effect + effect_sd * z_effect, dtype=np.float64)
    treated_means = untreated_means + tau
    _check_expected("average_effect", treatment.average_effect, float(np.mean(tau)))
    _check_expected("effect_standard_deviation", effect_sd, float(np.std(tau)))
    calibration = CalibrationResult(
        "gaussian_potential_outcomes",
        (
            ("baseline_intercept", baseline.calibration["intercept"]),
            ("baseline_signal_coefficient", baseline.calibration["signal_coefficient"]),
            ("residual_standard_deviation", baseline.residual_standard_deviation),
            ("average_effect", float(treatment.average_effect)),
            ("effect_standard_deviation", effect_sd),
            ("treated_mean", float(np.mean(treated_means))),
            ("coupling", treatment.coupling),
        ),
        (),
    )
    return ContinuousPotentialOutcomesLaw(
        outcome,
        treatment,
        calibration,
        baseline.calibration,
        baseline.signal,
        z_effect,
        untreated_means,
        treated_means,
        tau,
        baseline.residual_standard_deviation,
        treatment.coupling,
    )


@overload
def calibrate_potential_outcomes(
    outcome: BinaryOutcome,
    treatment: TreatmentEffect,
    signal: NDArray[np.float64],
    effect_signal: NDArray[np.float64] | None = None,
) -> BinaryPotentialOutcomesLaw: ...


@overload
def calibrate_potential_outcomes(
    outcome: ContinuousOutcome,
    treatment: TreatmentEffect,
    signal: NDArray[np.float64],
    effect_signal: NDArray[np.float64] | None = None,
) -> ContinuousPotentialOutcomesLaw: ...


@overload
def calibrate_potential_outcomes(
    outcome: BinaryOutcome | ContinuousOutcome,
    treatment: TreatmentEffect,
    signal: NDArray[np.float64],
    effect_signal: NDArray[np.float64] | None = None,
) -> PotentialOutcomesLaw: ...


def calibrate_potential_outcomes(
    outcome: BinaryOutcome | ContinuousOutcome,
    treatment: TreatmentEffect,
    signal: NDArray[np.float64],
    effect_signal: NDArray[np.float64] | None = None,
) -> PotentialOutcomesLaw:
    """Calibrate potential outcomes with individual treatment effects once on `signal`.

    Args:
        outcome: Untreated baseline `BinaryOutcome` or `ContinuousOutcome` specification.
        treatment: Average treatment effect, heterogeneity setting and joint coupling assumption.
        signal: Baseline (prognostic) generating-score vector.
        effect_signal: Optional separate effect-modifier score vector of the same length. Defaults
            to zeros (no feature-driven effect modification).

    Returns:
        A fixed `BinaryPotentialOutcomesLaw` or `ContinuousPotentialOutcomesLaw` holding every
        row's untreated truth, treated truth and individual treatment effect.

    Raises:
        OutcomeSpecificationError: Unsupported outcome family, mismatched signal lengths, or
            conflicting heterogeneity settings.
        CalibrationError: Baseline probabilities or treatment targets are unattainable.
    """
    z_risk, _, _ = _signal_stats(signal)
    if effect_signal is None:
        z_effect = np.zeros_like(z_risk)
    else:
        z_effect, _, _ = _signal_stats(effect_signal)
        if z_effect.size != z_risk.size:
            raise OutcomeSpecificationError("effect_signal length must equal signal length")
    if isinstance(outcome, BinaryOutcome):
        return _calibrate_binary_potential_outcomes(outcome, treatment, signal, z_effect)
    if isinstance(outcome, ContinuousOutcome):
        return _calibrate_continuous_potential_outcomes(outcome, treatment, signal, z_effect)
    raise OutcomeSpecificationError(
        "individual treatment effects support BinaryOutcome and ContinuousOutcome"
    )


@overload
def draw_potential_outcomes(
    law: BinaryPotentialOutcomesLaw,
    rng: np.random.Generator,
    *,
    indices: ArrayLike | None = None,
) -> BinaryPotentialOutcomes: ...


@overload
def draw_potential_outcomes(
    law: ContinuousPotentialOutcomesLaw,
    rng: np.random.Generator,
    *,
    indices: ArrayLike | None = None,
) -> ContinuousPotentialOutcomes: ...


@overload
def draw_potential_outcomes(
    law: PotentialOutcomesLaw,
    rng: np.random.Generator,
    *,
    indices: ArrayLike | None = None,
) -> GeneratedPotentialOutcomes: ...


def draw_potential_outcomes(
    law: PotentialOutcomesLaw,
    rng: np.random.Generator,
    *,
    indices: ArrayLike | None = None,
) -> GeneratedPotentialOutcomes:
    """Draw paired `(untreated, treated)` outcomes from a calibrated `PotentialOutcomesLaw`.

    Args:
        law: Fixed potential-outcomes law from `calibrate_potential_outcomes`.
        rng: Seeded NumPy random generator.
        indices: Optional zero-based row indices into `law` (repeats allowed). Defaults to all
            calibrated rows in order.

    Returns:
        Read-only `BinaryPotentialOutcomes` or `ContinuousPotentialOutcomes`.

    Raises:
        ValueError: Row indices are invalid or out of range.
        TypeError: The potential-outcomes law type is unsupported.
    """
    selected = _select_row_indices(law.sample_count, indices)
    if isinstance(law, BinaryPotentialOutcomesLaw):
        p0 = (
            law.untreated_probabilities
            if selected is None
            else law.untreated_probabilities[selected]
        )
        p1 = law.treated_probabilities if selected is None else law.treated_probabilities[selected]
        tau = law.individual_effects if selected is None else law.individual_effects[selected]
        u0 = rng.random(p0.size)
        untreated = (u0 < p0).astype(np.int8)
        if law.coupling == "comonotonic":
            treated = (u0 < p1).astype(np.int8)
        elif law.coupling == "independent":
            u1 = rng.random(p0.size)
            treated = (u1 < p1).astype(np.int8)
        else:
            treated = (u0 >= 1.0 - p1).astype(np.int8)
        return BinaryPotentialOutcomes(
            untreated, treated, p0, p1, tau, law.coupling, law.calibration
        )
    if isinstance(law, ContinuousPotentialOutcomesLaw):
        mu0 = law.untreated_means if selected is None else law.untreated_means[selected]
        mu1 = law.treated_means if selected is None else law.treated_means[selected]
        tau = law.individual_effects if selected is None else law.individual_effects[selected]
        e0 = rng.normal(0.0, law.residual_standard_deviation, size=mu0.size)
        if law.coupling == "comonotonic":
            e1 = e0
        elif law.coupling == "independent":
            e1 = rng.normal(0.0, law.residual_standard_deviation, size=mu0.size)
        else:
            e1 = -e0
        untreated_f = np.asarray(mu0 + e0, dtype=np.float64)
        treated_f = np.asarray(mu1 + e1, dtype=np.float64)
        return ContinuousPotentialOutcomes(
            untreated_f, treated_f, mu0, mu1, tau, law.coupling, law.calibration
        )
    raise TypeError(f"unsupported potential outcomes law: {type(law).__name__}")


def calibrate_treatment_population(
    population: Population,
    *,
    truth: TruthSpec,
    outcome: BinaryOutcome | ContinuousOutcome,
    treatment: TreatmentEffect,
    seed: int,
    effect_truth: TruthSpec | None = None,
    feature_sets: FeatureSets | None = None,
) -> CalibratedTreatmentPopulation:
    """Materialise baseline and effect-modifier signals and calibrate potential outcomes once.

    Args:
        population: Source feature matrix and feature IDs.
        truth: Prognostic (baseline risk) generating signal specification.
        outcome: Untreated baseline `BinaryOutcome` or `ContinuousOutcome` specification.
        treatment: Treatment-effect and joint-coupling specification.
        seed: Non-negative seed for materialising `truth` and `effect_truth`.
        effect_truth: Optional separate signal specification governing treatment-effect
            heterogeneity. Defaults to `NullTruth()`.
        feature_sets: Named feature groups required by `CorrelatedTruth` and `ModuleTruth`.

    Returns:
        A `CalibratedTreatmentPopulation` holding both truths and the fixed potential-outcomes law.

    Raises:
        ValueError: Invalid seed or signal specification.
        OutcomeSpecificationError: Invalid outcome or treatment settings.
        CalibrationError: Targets are unattainable on `population`.
    """
    integer(seed, "seed")
    risk_seed, effect_seed = np.random.SeedSequence(seed).spawn(2)
    risk_truth = materialize_truth(
        truth,
        population,
        seed=int(risk_seed.generate_state(1, dtype=np.uint32)[0]),
        feature_sets=feature_sets,
    )
    modifier_spec: TruthSpec = NullTruth() if effect_truth is None else effect_truth
    modifier_truth = materialize_truth(
        modifier_spec,
        population,
        seed=int(effect_seed.generate_state(1, dtype=np.uint32)[0]),
        feature_sets=feature_sets,
    )
    law = calibrate_potential_outcomes(outcome, treatment, risk_truth.signal, modifier_truth.signal)
    return CalibratedTreatmentPopulation(population, risk_truth, modifier_truth, law, seed)


def draw_treatment_plasmode(
    calibrated: CalibratedTreatmentPopulation,
    *,
    sample_size: int | None = None,
    seed: int,
    sampling_method: SamplingMethod = "with_replacement",
    indices: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> TreatmentPlasmode:
    """Draw one study of paired potential outcomes from a fixed `CalibratedTreatmentPopulation`.

    Args:
        calibrated: Fixed potential-outcomes population law from `calibrate_treatment_population`.
        sample_size: Positive number of rows to draw. Mutually exclusive with `indices`.
        seed: Non-negative seed for row sampling and potential-outcome draws.
        sampling_method: Whether repeats are allowed when sampling with `sample_size`.
        indices: Explicit zero-based row indices into `calibrated.population`.
        weights: Optional finite non-negative sampling weights, one per population row.

    Returns:
        A `TreatmentPlasmode` holding drawn features, paired potential outcomes, true individual
        effects and both prognostic and effect-modifier recovery targets.

    Raises:
        ValueError: Invalid seed, row selection, sampling method or weights.
    """
    integer(seed, "seed")
    row_seed, outcome_seed = np.random.SeedSequence(seed).spawn(2)
    sampled, used_method = _draw_population_rows(
        calibrated.population,
        sample_size=sample_size,
        indices=indices,
        sampling_method=sampling_method,
        weights=weights,
        rng=np.random.default_rng(row_seed),
    )
    generated = draw_potential_outcomes(
        calibrated.outcome_law,
        np.random.default_rng(outcome_seed),
        indices=sampled.source_indices,
    )
    return TreatmentPlasmode(
        sampled.X,
        sampled.feature_ids,
        generated,
        replace(calibrated.truth, signal=calibrated.truth.signal[sampled.source_indices]),
        replace(
            calibrated.effect_truth,
            signal=calibrated.effect_truth.signal[sampled.source_indices],
        ),
        sampled.source_indices,
        seed,
        used_method,
    )
