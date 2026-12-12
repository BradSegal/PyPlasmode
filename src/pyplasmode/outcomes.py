"""Specify and simulate binary, continuous, count, ordinal and time-to-event outcomes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import expit

from pyplasmode._validation import indices as integer_indices

type ParameterValue = float | str | tuple[float, ...]


class OutcomeSpecificationError(ValueError):
    """Invalid outcome settings, such as out-of-range probabilities or conflicting effects."""


class CalibrationError(RuntimeError):
    """The outcome model cannot use the supplied score or attain the requested targets."""


class RealizationError(RuntimeError):
    """A simulated summary differs from its target by more than the sampling tolerance."""


@dataclass(frozen=True, order=True, slots=True)
class Duration:
    """A positive time interval, stored in days.

    Attributes:
        days: Finite positive length.
        label: Non-empty display label.
    """

    days: float
    label: str

    def __post_init__(self) -> None:
        if not np.isfinite(self.days) or self.days <= 0.0:
            raise OutcomeSpecificationError("duration must be finite and positive")
        if not self.label:
            raise OutcomeSpecificationError("duration label must be non-empty")


def duration(value: float, unit: Literal["days", "weeks", "years"]) -> Duration:
    """Convert a positive duration to days (7 per week, 365.25 per year)."""
    factors = {"days": 1.0, "weeks": 7.0, "years": 365.25}
    if not np.isfinite(value) or value <= 0.0:
        raise OutcomeSpecificationError("duration value must be finite and positive")
    if unit not in factors:
        raise OutcomeSpecificationError("duration unit must be days, weeks or years")
    return Duration(float(value) * factors[unit], f"{value:g} {unit}")


def days(value: float) -> Duration:
    """Create a positive duration from a day count."""
    return duration(value, "days")


def years(value: float) -> Duration:
    """Convert a positive year count using 365.25 days per year."""
    return duration(value, "years")


@dataclass(frozen=True, slots=True)
class BinaryOutcome:
    """Specify a binary outcome with a target average event probability.

    Set exactly one effect or AUC target. Effects are per standard deviation increase in the
    generating score. An AUC target sets an odds ratio of at least one.

    Attributes:
        probability: Mean event probability across rows, in (0, 1).
        odds_ratio: Positive finite event odds multiplier.
        risk_ratio: Positive finite event probability multiplier.
        risk_difference: Finite change in event probability.
        target_auc: Expected AUC of model-implied risks, in [0.5, 1).
    """

    probability: float
    odds_ratio: float | None = None
    risk_ratio: float | None = None
    risk_difference: float | None = None
    target_auc: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.probability < 1.0:
            raise OutcomeSpecificationError("binary probability must be between zero and one")
        effects = (self.odds_ratio, self.risk_ratio, self.risk_difference, self.target_auc)
        if sum(effect is not None for effect in effects) != 1:
            raise OutcomeSpecificationError(
                "BinaryOutcome requires exactly one effect measure or target_auc"
            )
        _validate_target_auc(self.target_auc)
        for ratio in (self.odds_ratio, self.risk_ratio):
            if ratio is not None and (not np.isfinite(ratio) or ratio <= 0.0):
                raise OutcomeSpecificationError("binary ratio effects must be finite and positive")
        if self.risk_difference is not None and not np.isfinite(self.risk_difference):
            raise OutcomeSpecificationError("risk_difference must be finite")


@dataclass(frozen=True, slots=True)
class ContinuousOutcome:
    """Specify a Gaussian outcome with a target mean and standard deviation.

    Set exactly one of `effect` and `variance_explained`. Non-zero effects require a varying
    generating score.

    Attributes:
        mean: Finite mean in outcome units.
        standard_deviation: Positive standard deviation in outcome units.
        effect: Change in the mean per standard deviation of the generating score. Its magnitude
            must be smaller than `standard_deviation`.
        variance_explained: Variance fraction in [0, 1), giving a non-negative effect.
    """

    mean: float
    standard_deviation: float
    effect: float | None = None
    variance_explained: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean):
            raise OutcomeSpecificationError("continuous mean must be finite")
        if not np.isfinite(self.standard_deviation) or self.standard_deviation <= 0.0:
            raise OutcomeSpecificationError("continuous standard_deviation must be positive")
        if (self.effect is None) == (self.variance_explained is None):
            raise OutcomeSpecificationError(
                "ContinuousOutcome requires exactly one of effect or variance_explained"
            )
        if self.effect is not None:
            if not np.isfinite(self.effect):
                raise OutcomeSpecificationError("continuous effect must be finite")
            if abs(self.effect) >= self.standard_deviation:
                raise OutcomeSpecificationError(
                    "continuous effect variance must be smaller than total variance"
                )
        if self.variance_explained is not None and not 0.0 <= self.variance_explained < 1.0:
            raise OutcomeSpecificationError("variance_explained must be in [0, 1)")


@dataclass(frozen=True, slots=True)
class CountOutcome:
    """Specify event counts with an exposure-adjusted rate that depends on the generating score.

    Attributes:
        rate: Expected total count divided by total exposure, finite and positive.
        rate_ratio: Positive finite rate multiplier per score standard deviation.
        exposure: Finite positive amounts, shared or one per row, in the rate denominator units.
        variance_to_mean: Finite conditional variance-to-mean ratio, at least one.

    A ratio of one gives Poisson counts. A higher ratio gives overdispersed counts (NB1).
    """

    rate: float
    rate_ratio: float
    exposure: float | tuple[float, ...] = 1.0
    variance_to_mean: float = 1.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.rate) or self.rate <= 0.0:
            raise OutcomeSpecificationError("count rate must be finite and positive")
        if not np.isfinite(self.rate_ratio) or self.rate_ratio <= 0.0:
            raise OutcomeSpecificationError("rate_ratio must be finite and positive")
        exposure = np.asarray(self.exposure, dtype=float)
        if exposure.ndim > 1 or not exposure.size or not np.isfinite(exposure).all():
            raise OutcomeSpecificationError("exposure must be a finite scalar or vector")
        if np.any(exposure <= 0.0):
            raise OutcomeSpecificationError("exposure must be positive")
        if not np.isfinite(self.variance_to_mean) or self.variance_to_mean < 1.0:
            raise OutcomeSpecificationError("variance_to_mean must be at least one")


@dataclass(frozen=True, slots=True)
class OrdinalOutcome:
    """Specify an ordered categorical outcome using a proportional odds model.

    Attributes:
        categories: At least two distinct labels, ordered lowest to highest.
        probabilities: Positive probabilities in category order, summing to one.
        common_odds_ratio: Positive finite multiplier on the odds of exceeding any category cutoff.

    The odds ratio is per standard deviation increase in the generating score.
    """

    categories: tuple[str, ...]
    probabilities: tuple[float, ...]
    common_odds_ratio: float

    def __post_init__(self) -> None:
        if len(self.categories) < 2 or len(set(self.categories)) != len(self.categories):
            raise OutcomeSpecificationError("ordinal categories must be ordered and unique")
        if len(self.probabilities) != len(self.categories):
            raise OutcomeSpecificationError("ordinal probabilities require one value per category")
        if any(not np.isfinite(value) or value <= 0.0 for value in self.probabilities):
            raise OutcomeSpecificationError("ordinal probabilities must be finite and positive")
        if not np.isclose(sum(self.probabilities), 1.0, atol=1e-10):
            raise OutcomeSpecificationError("ordinal probabilities must sum to one")
        if not np.isfinite(self.common_odds_ratio) or self.common_odds_ratio <= 0.0:
            raise OutcomeSpecificationError("common_odds_ratio must be finite and positive")


@dataclass(frozen=True, slots=True)
class RiskPoint:
    """A cumulative probability of having an event or being censored by a given time.

    Attributes:
        horizon: Elapsed time as a `Duration`.
        probability: Cumulative probability, in [0, 1) for `TimeToEventOutcome`.
    """

    horizon: Duration
    probability: float


def _risk_points(values: Mapping[Duration, float], *, name: str) -> tuple[RiskPoint, ...]:
    if not values:
        raise OutcomeSpecificationError(f"{name} must contain at least one horizon")
    points = tuple(
        RiskPoint(horizon, float(probability)) for horizon, probability in values.items()
    )
    points = tuple(sorted(points, key=lambda point: point.horizon.days))
    probabilities = tuple(point.probability for point in points)
    if any(not 0.0 <= value < 1.0 for value in probabilities):
        raise OutcomeSpecificationError(f"{name} probabilities must be in [0, 1)")
    if any(right < left for left, right in pairwise(probabilities)):
        raise OutcomeSpecificationError(f"{name} probabilities must be nondecreasing")
    horizons = tuple(point.horizon.days for point in points)
    if len(set(horizons)) != len(horizons):
        raise OutcomeSpecificationError(f"{name} horizons must be unique")
    return points


@dataclass(frozen=True, slots=True, init=False)
class TimeToEventOutcome:
    """Specify time-to-event outcomes with target cumulative event and censoring risks.

    Pass risk curves as mappings from `Duration` to nondecreasing probabilities in [0, 1).
    Set exactly one of `hazard_ratio` and `target_auc`. Hazards are constant between
    risk points and zero after the final point.

    Attributes:
        event_risks: Non-empty series of cumulative event probabilities before censoring.
        hazard_ratio: Positive finite hazard multiplier per score standard deviation.
        censoring_risks: Independent censoring risks at the same times, defaulting to zero.
        target_auc: Expected AUC in [0.5, 1), used to set a hazard ratio of at least one.
        auc_horizon: Time at which AUC is calibrated or reported, strictly before the cutoff.
        administrative_horizon: Follow-up cutoff. Defaults to the last event-risk time.

    The cutoff must cover all event-risk points. By default, AUC is evaluated at the last
    event-risk time strictly before the cutoff, or at half the cutoff if none precedes it.
    AUC uses the model's event probabilities with censoring removed.
    """

    event_risks: tuple[RiskPoint, ...]
    hazard_ratio: float | None
    censoring_risks: tuple[RiskPoint, ...]
    target_auc: float | None
    auc_horizon: Duration
    administrative_horizon: Duration

    def __init__(
        self,
        event_risks: Mapping[Duration, float],
        hazard_ratio: float | None = None,
        censoring_risks: Mapping[Duration, float] | None = None,
        *,
        target_auc: float | None = None,
        auc_horizon: Duration | None = None,
        administrative_horizon: Duration | None = None,
    ) -> None:
        events = _risk_points(event_risks, name="event_risks")
        if (hazard_ratio is None) == (target_auc is None):
            raise OutcomeSpecificationError("specify exactly one of hazard_ratio or target_auc")
        _validate_target_auc(target_auc)
        if hazard_ratio is not None and (not np.isfinite(hazard_ratio) or hazard_ratio <= 0.0):
            raise OutcomeSpecificationError("hazard_ratio must be finite and positive")
        administrative = administrative_horizon or events[-1].horizon
        if administrative.days < events[-1].horizon.days:
            raise OutcomeSpecificationError(
                "administrative_horizon must cover all event-risk points"
            )
        eligible = [point.horizon for point in events if point.horizon.days < administrative.days]
        chosen_horizon = auc_horizon or (
            eligible[-1] if eligible else days(administrative.days / 2)
        )
        if chosen_horizon.days >= administrative.days:
            raise OutcomeSpecificationError(
                "auc_horizon must be strictly before administrative_horizon"
            )
        # Interior horizons use the same piecewise-constant hazards as generation.
        upper_point = next((p for p in events if p.horizon.days >= chosen_horizon.days), events[-1])
        if target_auc is not None and not 0.0 < upper_point.probability < 1.0:
            raise OutcomeSpecificationError("target_auc requires positive event risk below one")
        censoring = (
            _risk_points(censoring_risks, name="censoring_risks")
            if censoring_risks is not None
            else tuple(RiskPoint(point.horizon, 0.0) for point in events)
        )
        if tuple(point.horizon.days for point in censoring) != tuple(
            point.horizon.days for point in events
        ):
            raise OutcomeSpecificationError(
                "censoring_risks must use the same horizons as event_risks"
            )
        object.__setattr__(self, "event_risks", events)
        object.__setattr__(self, "hazard_ratio", hazard_ratio)
        object.__setattr__(self, "target_auc", target_auc)
        object.__setattr__(self, "auc_horizon", chosen_horizon)
        object.__setattr__(self, "administrative_horizon", administrative)
        object.__setattr__(self, "censoring_risks", censoring)


type OutcomeSpec = (
    BinaryOutcome | ContinuousOutcome | CountOutcome | OrdinalOutcome | TimeToEventOutcome
)


@dataclass(frozen=True, slots=True)
class CalibrationCheck:
    """A simulated summary checked against its target.

    Attributes:
        name: Summary name.
        target: Requested value.
        expected: Model-implied population summary over the calibration rows, before sampling
            outcomes.
        realized: Summary from the simulated draw.
        tolerance: Maximum absolute difference from target, in the summary's units.
        within_tolerance: Whether the draw met that bound. After calibration, a draw outside
            the bound raises `RealizationError`, so returned checks have this flag set to `True`.
    """

    name: str
    target: float
    expected: float
    realized: float
    tolerance: float
    within_tolerance: bool


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Parameters and diagnostics for the model used to simulate outcomes.

    Attributes:
        family: Outcome model family.
        parameters: Parameter names and values.
        checks: Comparisons of targets, model expectations and simulated summaries.
        oracle_auc: Expected AUC of model-implied risk for binary or survival outcomes.
        target_auc: Requested expected AUC, or `None` if no AUC was requested.

    Expected AUC compares risks over independent case-control draws, with half credit for ties.
    For survival it uses uncensored risks at the AUC horizon. It is `None` when unavailable,
    including when the model implies zero probability of a case or control.
    """

    family: str
    parameters: tuple[tuple[str, ParameterValue], ...]
    checks: tuple[CalibrationCheck, ...]
    oracle_auc: float | None = None
    target_auc: float | None = None

    @property
    def parameter_dict(self) -> dict[str, ParameterValue]:
        """Return a fresh dictionary of model parameters."""
        return dict(self.parameters)

    def __getitem__(self, name: str) -> ParameterValue:
        """Look up one solved parameter by name."""
        return self.parameter_dict[name]


def _readonly[ScalarT: np.generic](values: NDArray[ScalarT]) -> NDArray[ScalarT]:
    result = np.array(values, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True)
class BinaryGeneratedOutcome:
    """Simulated binary outcomes for the input rows.

    Attributes:
        values: Read-only vector, zero for non-events and one for events.
        calibration: Model parameters, event-probability check and expected AUC.
    """

    values: NDArray[np.int8]
    calibration: CalibrationResult

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _readonly(self.values))


@dataclass(frozen=True, slots=True)
class ContinuousGeneratedOutcome:
    """Simulated continuous outcomes for the input rows.

    Attributes:
        values: Read-only vector in the units of the specified outcome mean.
        calibration: Model parameters and checks on mean and standard deviation.
    """

    values: NDArray[np.float64]
    calibration: CalibrationResult

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _readonly(self.values))


@dataclass(frozen=True, slots=True)
class CountGeneratedOutcome:
    """Simulated event counts and their exposures.

    Attributes:
        values: Read-only vector of non-negative integer counts, one per row.
        exposure: Read-only exposure amounts in the supplied units, one per row.
        calibration: Model parameters and rate check.
    """

    values: NDArray[np.int64]
    exposure: NDArray[np.float64]
    calibration: CalibrationResult

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _readonly(self.values))
        object.__setattr__(self, "exposure", _readonly(self.exposure))


@dataclass(frozen=True, slots=True)
class OrdinalGeneratedOutcome:
    """Simulated ordered categories for the input rows.

    Attributes:
        codes: Read-only vector of zero-based indices into `categories`.
        categories: Labels in lowest-to-highest order.
        calibration: Model parameters and category proportion checks.
    """

    codes: NDArray[np.int64]
    categories: tuple[str, ...]
    calibration: CalibrationResult

    def __post_init__(self) -> None:
        object.__setattr__(self, "codes", _readonly(self.codes))


@dataclass(frozen=True, slots=True)
class SurvivalGeneratedOutcome:
    """Simulated event times, censoring times and observed follow-up.

    Attributes:
        time: Days to the first of event, independent censoring or administrative cutoff.
        event: True when the event occurs by both censoring and the administrative cutoff.
        latent_event_time: Days to event before applying censoring, or infinity if none occurred.
        censoring_time: Days to independent censoring, or infinity if none occurred.
        calibration: Model parameters, risk checks and expected AUC.

    The read-only arrays follow input row order.
    """

    time: NDArray[np.float64]
    event: NDArray[np.bool_]
    latent_event_time: NDArray[np.float64]
    censoring_time: NDArray[np.float64]
    calibration: CalibrationResult

    def __post_init__(self) -> None:
        object.__setattr__(self, "time", _readonly(self.time))
        object.__setattr__(self, "event", _readonly(self.event))
        object.__setattr__(self, "latent_event_time", _readonly(self.latent_event_time))
        object.__setattr__(self, "censoring_time", _readonly(self.censoring_time))


type GeneratedOutcome = (
    BinaryGeneratedOutcome
    | ContinuousGeneratedOutcome
    | CountGeneratedOutcome
    | OrdinalGeneratedOutcome
    | SurvivalGeneratedOutcome
)


@dataclass(frozen=True, slots=True)
class BinaryOutcomeLaw:
    """Calibrated binary outcome law holding each row's fixed event probability.

    Attributes:
        spec: Source binary outcome specification.
        calibration: Solved model parameters and expected oracle AUC.
        signal: Read-only standardised generating score on the calibration rows.
        probabilities: Read-only per-row event probabilities in `[0, 1]`.
        signal_center: Mean of the raw signal used for standardisation.
        signal_scale: Population standard deviation of the raw signal, or zero if constant.
    """

    spec: BinaryOutcome
    calibration: CalibrationResult
    signal: NDArray[np.float64]
    probabilities: NDArray[np.float64]
    signal_center: float = 0.0
    signal_scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", _readonly(self.signal))
        object.__setattr__(self, "probabilities", _readonly(self.probabilities))

    @property
    def sample_count(self) -> int:
        """Return the number of calibrated rows."""
        return int(self.signal.size)


@dataclass(frozen=True, slots=True)
class ContinuousOutcomeLaw:
    """Calibrated Gaussian outcome law holding each row's fixed conditional mean.

    Attributes:
        spec: Source continuous outcome specification.
        calibration: Solved model parameters.
        signal: Read-only standardised generating score on the calibration rows.
        means: Read-only per-row conditional means in outcome units.
        residual_standard_deviation: Conditional Gaussian noise standard deviation.
        signal_center: Mean of the raw signal used for standardisation.
        signal_scale: Population standard deviation of the raw signal, or zero if constant.
    """

    spec: ContinuousOutcome
    calibration: CalibrationResult
    signal: NDArray[np.float64]
    means: NDArray[np.float64]
    residual_standard_deviation: float
    signal_center: float = 0.0
    signal_scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", _readonly(self.signal))
        object.__setattr__(self, "means", _readonly(self.means))

    @property
    def sample_count(self) -> int:
        """Return the number of calibrated rows."""
        return int(self.signal.size)


@dataclass(frozen=True, slots=True)
class CountOutcomeLaw:
    """Calibrated count outcome law holding each row's fixed expected count.

    Attributes:
        spec: Source count outcome specification.
        calibration: Solved model parameters.
        signal: Read-only standardised generating score on the calibration rows.
        expected_counts: Read-only per-row expected counts.
        exposure: Read-only per-row exposure amounts.
        variance_to_mean: Conditional variance-to-mean ratio (1 for Poisson, >1 for NB1).
        signal_center: Mean of the raw signal used for standardisation.
        signal_scale: Population standard deviation of the raw signal, or zero if constant.
    """

    spec: CountOutcome
    calibration: CalibrationResult
    signal: NDArray[np.float64]
    expected_counts: NDArray[np.float64]
    exposure: NDArray[np.float64]
    variance_to_mean: float
    signal_center: float = 0.0
    signal_scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", _readonly(self.signal))
        object.__setattr__(self, "expected_counts", _readonly(self.expected_counts))
        object.__setattr__(self, "exposure", _readonly(self.exposure))

    @property
    def sample_count(self) -> int:
        """Return the number of calibrated rows."""
        return int(self.signal.size)


@dataclass(frozen=True, slots=True)
class OrdinalOutcomeLaw:
    """Calibrated proportional-odds law holding each row's category probabilities.

    Attributes:
        spec: Source ordinal outcome specification.
        calibration: Solved thresholds and proportional-odds parameters.
        signal: Read-only standardised generating score on the calibration rows.
        category_probabilities: Read-only matrix of shape `(n, k)` with per-row category
            probabilities summing to one.
        categories: Labels in lowest-to-highest order.
        signal_center: Mean of the raw signal used for standardisation.
        signal_scale: Population standard deviation of the raw signal, or zero if constant.
    """

    spec: OrdinalOutcome
    calibration: CalibrationResult
    signal: NDArray[np.float64]
    category_probabilities: NDArray[np.float64]
    categories: tuple[str, ...]
    signal_center: float = 0.0
    signal_scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", _readonly(self.signal))
        object.__setattr__(self, "category_probabilities", _readonly(self.category_probabilities))

    @property
    def sample_count(self) -> int:
        """Return the number of calibrated rows."""
        return int(self.signal.size)


@dataclass(frozen=True, slots=True)
class SurvivalOutcomeLaw:
    """Calibrated proportional-hazards law holding each row's fixed event probabilities.

    Attributes:
        spec: Source time-to-event outcome specification.
        calibration: Solved hazard parameters and expected oracle AUC at `auc_horizon`.
        signal: Read-only standardised generating score on the calibration rows.
        horizons: Risk-point durations in ascending order.
        event_probabilities: Read-only matrix of shape `(n, m)` with per-row cumulative event
            probabilities before censoring at each risk point.
        auc_horizon_probabilities: Read-only per-row uncensored event probabilities at
            `spec.auc_horizon`.
        hazard_multipliers: Read-only per-row positive hazard multipliers `exp(beta * z)`.
        signal_center: Mean of the raw signal used for standardisation.
        signal_scale: Population standard deviation of the raw signal, or zero if constant.
    """

    spec: TimeToEventOutcome
    calibration: CalibrationResult
    signal: NDArray[np.float64]
    horizons: tuple[Duration, ...]
    event_probabilities: NDArray[np.float64]
    auc_horizon_probabilities: NDArray[np.float64]
    hazard_multipliers: NDArray[np.float64]
    signal_center: float = 0.0
    signal_scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", _readonly(self.signal))
        object.__setattr__(self, "event_probabilities", _readonly(self.event_probabilities))
        object.__setattr__(
            self, "auc_horizon_probabilities", _readonly(self.auc_horizon_probabilities)
        )
        object.__setattr__(self, "hazard_multipliers", _readonly(self.hazard_multipliers))

    @property
    def sample_count(self) -> int:
        """Return the number of calibrated rows."""
        return int(self.signal.size)


type OutcomeLaw = (
    BinaryOutcomeLaw
    | ContinuousOutcomeLaw
    | CountOutcomeLaw
    | OrdinalOutcomeLaw
    | SurvivalOutcomeLaw
)


def _signal_stats(values: NDArray[np.float64]) -> tuple[NDArray[np.float64], float, float]:
    signal = np.asarray(values, dtype=np.float64)
    if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
        raise CalibrationError("signal must be a finite non-empty one-dimensional array")
    if np.all(signal == signal[0]):
        return np.zeros_like(signal), float(signal[0]), 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        center = float(np.mean(signal))
        spread = float(np.std(signal))
        if not np.isfinite(center) or not np.isfinite(spread) or spread == 0.0:
            raise CalibrationError(
                "signal is too poorly scaled to standardise without losing precision; "
                "rescale the signal before calibration"
            )
        z = (signal - center) / spread
        if (
            not np.isfinite(z).all()
            or not np.isclose(float(np.mean(z)), 0.0, atol=1e-10)
            or not np.isclose(float(np.std(z)), 1.0, rtol=1e-8, atol=1e-10)
        ):
            raise CalibrationError(
                "signal is too poorly scaled to standardise without losing precision; "
                "rescale the signal before calibration"
            )
    return z, center, spread


def _signal(values: NDArray[np.float64]) -> NDArray[np.float64]:
    z, _, _ = _signal_stats(values)
    return z


def _probability_tolerance(target: float, size: int) -> float:
    return float(max(6.0 * np.sqrt(target * (1.0 - target) / size), 6.0 / size))


def _check_expected(name: str, target: float, expected: float) -> None:
    if not np.isclose(expected, target, rtol=1e-8, atol=1e-10):
        raise CalibrationError(f"{name} expectation {expected:g} does not match target {target:g}")


def _check(
    name: str, target: float, expected: float, realized: float, tolerance: float
) -> CalibrationCheck:
    _check_expected(name, target, expected)
    within = abs(realized - target) <= tolerance
    if not within:
        raise RealizationError(
            f"{name} realization {realized:g} differs from target {target:g} "
            f"beyond tolerance {tolerance:g}"
        )
    return CalibrationCheck(name, target, expected, realized, tolerance, True)


def _logit_intercept(offset: NDArray[np.float64], target: float) -> float:
    """Solve the marginal probability with bounds covering the supplied offsets."""
    log_odds = float(np.log(target) - np.log1p(-target))
    lower = min(-50.0, log_odds - float(np.max(offset)) - 1.0)
    upper = max(50.0, log_odds - float(np.min(offset)) + 1.0)
    try:
        return float(
            brentq(lambda value: float(np.mean(expit(value + offset)) - target), lower, upper)
        )
    except ValueError as error:
        raise CalibrationError(
            "requested probability is outside the logit calibration bracket"
        ) from error


def _solve_monotone(function: object, target_name: str) -> float:
    if not callable(function):
        raise TypeError("calibration function must be callable")
    upper = 1.0
    while function(upper) > 0.0 and upper < 1e6:
        upper *= 2.0
    try:
        return float(brentq(function, 0.0, upper, xtol=1e-12, rtol=1e-12))
    except ValueError as error:
        raise CalibrationError(f"could not bracket {target_name} calibration") from error


def _validate_target_auc(target: float | None) -> None:
    if target is not None and (not np.isfinite(target) or not 0.5 <= target < 1.0):
        raise OutcomeSpecificationError("target_auc must be finite and in [0.5, 1)")


def _oracle_auc(probabilities: NDArray[np.float64]) -> float | None:
    """Integrate case/control pairs over an empirical score distribution.

    Conditional event probabilities are oracle scores, so sorting them also
    handles negative generating effects and constant signals. Identical scores
    receive half credit, including independent draws of the same source row.
    """
    ordered = np.sort(probabilities)
    cases = float(ordered.sum())
    controls = float((1.0 - ordered).sum())
    if cases <= 0 or controls <= 0:
        return None
    _, starts, counts = np.unique(ordered, return_index=True, return_counts=True)
    case_mass = np.add.reduceat(ordered, starts)
    control_mass = counts - case_mass
    lower = np.cumsum(control_mass) - control_mass
    return float(case_mass @ (lower + 0.5 * control_mass) / cases / controls)


def _auc_coefficient(
    z: NDArray[np.float64],
    target: float,
    probability: float,
    *,
    survival: bool,
    survival_spec: TimeToEventOutcome | None = None,
) -> float:
    """Solve a positive log-ratio against expected oracle discrimination."""
    if target == 0.5:
        return 0.0
    if np.ptp(z) == 0:
        raise CalibrationError("target_auc above 0.5 is unattainable with constant signal")

    def objective(beta: float) -> float:
        if survival:
            if survival_spec is None:
                raise RuntimeError("survival calibration requires its risk specification")
            multiplier = _hazard_multiplier(beta * z)
            baseline = _cumulative_hazards(survival_spec.event_risks, multiplier)
            at_horizon = _hazard_at_horizon(survival_spec, baseline)
            probabilities = -np.expm1(-at_horizon * multiplier)
        else:
            probabilities = expit(_logit_intercept(beta * z, probability) + beta * z)
        auc = _oracle_auc(probabilities)
        if auc is None:
            raise CalibrationError("oracle AUROC requires cases and controls")
        return target - auc

    # The supported effect range is independent of a single extreme observation.
    # expit and finite hazard multipliers handle saturated tail probabilities.
    limit = 8.0
    if objective(limit) > 0.0:
        raise CalibrationError(
            f"target_auc {target:g} is unattainable in the supported "
            f"log-ratio bracket [0, {limit:g}]"
        )
    return float(brentq(objective, 0.0, limit, xtol=1e-12, rtol=1e-12))


def _calibrate_binary(
    spec: BinaryOutcome, z: NDArray[np.float64], center: float, scale: float
) -> BinaryOutcomeLaw:
    if spec.odds_ratio is not None or spec.target_auc is not None:
        beta = (
            _auc_coefficient(z, spec.target_auc, spec.probability, survival=False)
            if spec.target_auc is not None
            else float(np.log(spec.odds_ratio if spec.odds_ratio is not None else 1.0))
        )
        intercept = _logit_intercept(beta * z, spec.probability)
        probabilities = expit(intercept + beta * z)
        family = "bernoulli_logit"
        effect_name = "odds_ratio"
        effect_value = float(np.exp(beta))
    elif spec.risk_ratio is not None:
        beta = float(np.log(spec.risk_ratio))
        intercept = float(np.log(spec.probability / np.mean(np.exp(beta * z))))
        probabilities = np.exp(intercept + beta * z)
        family = "bernoulli_log"
        effect_name = "risk_ratio"
        effect_value = spec.risk_ratio
    else:
        if spec.risk_difference is None:
            raise RuntimeError("binary effect is missing")
        beta = float(spec.risk_difference)
        intercept = float(spec.probability - beta * np.mean(z))
        probabilities = intercept + beta * z
        family = "bernoulli_identity"
        effect_name = "risk_difference"
        effect_value = spec.risk_difference
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise CalibrationError("binary conditional probabilities leave [0, 1]")
    _check_expected("probability", spec.probability, float(np.mean(probabilities)))
    calibration = CalibrationResult(
        family,
        (("intercept", intercept), ("signal_coefficient", beta), (effect_name, effect_value)),
        (),
        _oracle_auc(probabilities),
        spec.target_auc,
    )
    return BinaryOutcomeLaw(spec, calibration, z, probabilities, center, scale)


def _generate_binary(
    spec: BinaryOutcome, z: NDArray[np.float64], rng: np.random.Generator
) -> BinaryGeneratedOutcome:
    law = _calibrate_binary(spec, z, 0.0, 1.0 if np.ptp(z) > 0.0 else 0.0)
    values = rng.binomial(1, law.probabilities).astype(np.int8)
    expected = float(np.mean(law.probabilities))
    realized = float(np.mean(values))
    check = _check(
        "probability",
        spec.probability,
        expected,
        realized,
        _probability_tolerance(spec.probability, values.size),
    )
    return BinaryGeneratedOutcome(values, replace(law.calibration, checks=(check,)))


def _calibrate_continuous(
    spec: ContinuousOutcome, z: NDArray[np.float64], center: float, scale: float
) -> ContinuousOutcomeLaw:
    if np.ptp(z) == 0.0 and (
        spec.effect not in (None, 0.0) or spec.variance_explained not in (None, 0.0)
    ):
        raise OutcomeSpecificationError(
            "a constant signal cannot explain continuous outcome variance"
        )
    if z.size < 2:
        raise OutcomeSpecificationError("continuous generation requires at least two observations")
    if spec.effect is not None:
        effect = float(spec.effect)
        residual_sd = float(np.sqrt(spec.standard_deviation**2 - effect**2))
        target_r2 = (effect / spec.standard_deviation) ** 2
    else:
        if spec.variance_explained is None:
            raise RuntimeError("continuous effect is missing")
        target_r2 = float(spec.variance_explained)
        effect = float(spec.standard_deviation * np.sqrt(target_r2))
        residual_sd = float(spec.standard_deviation * np.sqrt(1.0 - target_r2))
    mean_target = float(spec.mean)
    sd_target = float(spec.standard_deviation)
    means = mean_target + effect * z
    expected_mean = float(np.mean(means))
    expected_sd = float(np.sqrt(float(np.var(means)) + residual_sd**2))
    _check_expected("mean", mean_target, expected_mean)
    _check_expected("standard_deviation", sd_target, expected_sd)
    calibration = CalibrationResult(
        "gaussian",
        (
            ("intercept", mean_target),
            ("signal_coefficient", effect),
            ("residual_standard_deviation", residual_sd),
            ("variance_explained", target_r2),
        ),
        (),
    )
    return ContinuousOutcomeLaw(spec, calibration, z, means, residual_sd, center, scale)


def _generate_continuous(
    spec: ContinuousOutcome, z: NDArray[np.float64], rng: np.random.Generator
) -> ContinuousGeneratedOutcome:
    law = _calibrate_continuous(spec, z, 0.0, 1.0 if np.ptp(z) > 0.0 else 0.0)
    values = law.means + rng.normal(0.0, law.residual_standard_deviation, size=z.size)
    mean_tolerance = 6.0 * spec.standard_deviation / np.sqrt(z.size)
    sd_tolerance = 6.0 * spec.standard_deviation / np.sqrt(2.0 * (z.size - 1))
    checks = (
        _check("mean", spec.mean, spec.mean, float(np.mean(values)), mean_tolerance),
        _check(
            "standard_deviation",
            spec.standard_deviation,
            spec.standard_deviation,
            float(np.std(values)),
            sd_tolerance,
        ),
    )
    return ContinuousGeneratedOutcome(
        np.asarray(values, dtype=np.float64), replace(law.calibration, checks=checks)
    )


def _exposure(spec: CountOutcome, size: int) -> NDArray[np.float64]:
    values = np.asarray(spec.exposure, dtype=np.float64)
    if values.ndim == 0:
        return np.full(size, float(values), dtype=np.float64)
    if values.shape != (size,):
        raise OutcomeSpecificationError("exposure vector length must equal signal length")
    return values


def _calibrate_count(
    spec: CountOutcome, z: NDArray[np.float64], center: float, scale: float
) -> CountOutcomeLaw:
    exposure = _exposure(spec, z.size)
    beta = float(np.log(spec.rate_ratio))
    multiplier = np.exp(beta * z)
    intercept = float(np.log(spec.rate * np.sum(exposure) / np.sum(exposure * multiplier)))
    means = exposure * np.exp(intercept + beta * z)
    if spec.variance_to_mean == 1.0:
        dispersion = 0.0
        family = "poisson_log"
    else:
        dispersion = float(spec.variance_to_mean - 1.0)
        family = "negative_binomial_nb1_log"
    expected_rate = float(np.sum(means) / np.sum(exposure))
    _check_expected("rate", spec.rate, expected_rate)
    calibration = CalibrationResult(
        family,
        (
            ("intercept", intercept),
            ("signal_coefficient", beta),
            ("rate_ratio", spec.rate_ratio),
            ("negative_binomial_dispersion", dispersion),
            ("conditional_variance_to_mean", spec.variance_to_mean),
        ),
        (),
    )
    return CountOutcomeLaw(
        spec, calibration, z, means, exposure, spec.variance_to_mean, center, scale
    )


def _draw_count_values(
    means: NDArray[np.float64], variance_to_mean: float, rng: np.random.Generator
) -> NDArray[np.int64]:
    if variance_to_mean == 1.0:
        return rng.poisson(means).astype(np.int64)
    dispersion = float(variance_to_mean - 1.0)
    shape = means / dispersion
    latent_means = rng.gamma(shape=shape, scale=dispersion)
    return rng.poisson(latent_means).astype(np.int64)


def _generate_count(
    spec: CountOutcome, z: NDArray[np.float64], rng: np.random.Generator
) -> CountGeneratedOutcome:
    law = _calibrate_count(spec, z, 0.0, 1.0 if np.ptp(z) > 0.0 else 0.0)
    values = _draw_count_values(law.expected_counts, law.variance_to_mean, rng)
    variance = (
        law.expected_counts
        if spec.variance_to_mean == 1.0
        else spec.variance_to_mean * law.expected_counts
    )
    expected_rate = float(np.sum(law.expected_counts) / np.sum(law.exposure))
    realized_rate = float(np.sum(values) / np.sum(law.exposure))
    tolerance = float(6.0 * np.sqrt(np.sum(variance)) / np.sum(law.exposure))
    check = _check("rate", spec.rate, expected_rate, realized_rate, tolerance)
    return CountGeneratedOutcome(values, law.exposure, replace(law.calibration, checks=(check,)))


def _calibrate_ordinal(
    spec: OrdinalOutcome, z: NDArray[np.float64], center: float, scale: float
) -> OrdinalOutcomeLaw:
    beta = float(np.log(spec.common_odds_ratio))
    cumulative_targets = np.cumsum(spec.probabilities)[:-1]
    thresholds = tuple(_logit_intercept(-beta * z, float(target)) for target in cumulative_targets)
    if any(right <= left for left, right in pairwise(thresholds)):
        raise CalibrationError("calibrated ordinal thresholds are not strictly ordered")
    conditional_cdf = np.column_stack([expit(value - beta * z) for value in thresholds])
    expected_probabilities = np.diff(
        np.concatenate(([0.0], np.mean(conditional_cdf, axis=0), [1.0]))
    )
    for category, target, expected in zip(
        spec.categories, spec.probabilities, expected_probabilities, strict=True
    ):
        _check_expected(f"category_probability:{category}", target, float(expected))
    category_probabilities = np.diff(
        np.column_stack([np.zeros(z.size), conditional_cdf, np.ones(z.size)]), axis=1
    )
    calibration = CalibrationResult(
        "proportional_odds_logit",
        (
            ("thresholds", thresholds),
            ("signal_coefficient", beta),
            ("common_odds_ratio", spec.common_odds_ratio),
        ),
        (),
    )
    return OrdinalOutcomeLaw(
        spec, calibration, z, category_probabilities, spec.categories, center, scale
    )


def _generate_ordinal(
    spec: OrdinalOutcome, z: NDArray[np.float64], rng: np.random.Generator
) -> OrdinalGeneratedOutcome:
    law = _calibrate_ordinal(spec, z, 0.0, 1.0 if np.ptp(z) > 0.0 else 0.0)
    raw_thresholds = law.calibration["thresholds"]
    if not isinstance(raw_thresholds, tuple):
        raise RuntimeError("ordinal calibration parameters are malformed")
    raw_beta = _float_param(law.calibration, "signal_coefficient")
    conditional_cdf = np.column_stack([expit(value - raw_beta * z) for value in raw_thresholds])
    uniforms = rng.random(z.size)
    codes = np.sum(uniforms[:, None] > conditional_cdf, axis=1).astype(np.int64)
    expected_probabilities = np.diff(
        np.concatenate(([0.0], np.mean(conditional_cdf, axis=0), [1.0]))
    )
    realized_probabilities = np.bincount(codes, minlength=len(spec.categories)) / codes.size
    checks = tuple(
        _check(
            f"category_probability:{category}",
            target,
            float(expected),
            float(realized),
            _probability_tolerance(target, codes.size),
        )
        for category, target, expected, realized in zip(
            spec.categories,
            spec.probabilities,
            expected_probabilities,
            realized_probabilities,
            strict=True,
        )
    )
    return OrdinalGeneratedOutcome(codes, spec.categories, replace(law.calibration, checks=checks))


def _cumulative_hazards(
    points: tuple[RiskPoint, ...], multiplier: NDArray[np.float64]
) -> NDArray[np.float64]:
    solved: list[float] = []
    for point in points:
        target_survival = 1.0 - point.probability
        solved.append(
            _solve_monotone(
                lambda value, target=target_survival: float(
                    np.mean(np.exp(-value * multiplier)) - target
                ),
                f"risk at {point.horizon.label}",
            )
        )
    hazards = np.asarray(solved, dtype=np.float64)
    if np.any(np.diff(hazards) < -1e-10):
        raise CalibrationError("calibrated cumulative event hazards are not nondecreasing")
    return hazards


def _interval_hazards(
    horizons: NDArray[np.float64], cumulative: NDArray[np.float64]
) -> NDArray[np.float64]:
    increments = np.diff(np.concatenate(([0.0], cumulative)))
    widths = np.diff(np.concatenate(([0.0], horizons)))
    rates = increments / widths
    if np.any(rates < -1e-12) or not np.isfinite(rates).all():
        raise CalibrationError("piecewise interval hazards must be finite and non-negative")
    return np.asarray(np.maximum(rates, 0.0), dtype=np.float64)


def _invert_piecewise(
    thresholds: NDArray[np.float64],
    horizons: NDArray[np.float64],
    cumulative: NDArray[np.float64],
) -> NDArray[np.float64]:
    times = np.full(thresholds.size, np.inf, dtype=np.float64)
    previous_hazard = 0.0
    previous_time = 0.0
    for horizon, cumulative_hazard in zip(horizons, cumulative, strict=True):
        interval_rate = (cumulative_hazard - previous_hazard) / (horizon - previous_time)
        selected = np.isinf(times) & (thresholds <= cumulative_hazard)
        if interval_rate > 0.0:
            times[selected] = (
                previous_time + (thresholds[selected] - previous_hazard) / interval_rate
            )
        previous_hazard = cumulative_hazard
        previous_time = horizon
    return times


def _hazard_multiplier(log_multiplier: NDArray[np.float64]) -> NDArray[np.float64]:
    """Keep saturated tail hazards finite, avoiding exp overflow or zero division.

    At +/-700 the implied probabilities already round to their limiting values
    for representable baseline hazards in the supported calibration range.
    """
    return np.asarray(np.exp(np.clip(log_multiplier, -700.0, 700.0)), dtype=np.float64)


def _hazard_at_horizon(spec: TimeToEventOutcome, cumulative: NDArray[np.float64]) -> float:
    """Interpolate cumulative baseline hazard under piecewise-constant rates."""
    horizons = [0.0, *(point.horizon.days for point in spec.event_risks)]
    return float(np.interp(spec.auc_horizon.days, horizons, np.r_[0.0, cumulative]))


def _calibrate_survival(
    spec: TimeToEventOutcome, z: NDArray[np.float64], center: float, scale: float
) -> SurvivalOutcomeLaw:
    beta = (
        _auc_coefficient(z, spec.target_auc, 0.0, survival=True, survival_spec=spec)
        if spec.target_auc is not None
        else float(np.log(spec.hazard_ratio if spec.hazard_ratio is not None else 1.0))
    )
    multiplier = _hazard_multiplier(beta * z)
    horizons = np.asarray([point.horizon.days for point in spec.event_risks], dtype=np.float64)
    baseline_cumulative = _cumulative_hazards(spec.event_risks, multiplier)
    baseline_intervals = _interval_hazards(horizons, baseline_cumulative)
    censoring_cumulative = np.asarray(
        [-np.log1p(-point.probability) for point in spec.censoring_risks], dtype=np.float64
    )
    censoring_intervals = _interval_hazards(horizons, censoring_cumulative)
    for index, point in enumerate(spec.event_risks):
        expected = float(1.0 - np.mean(np.exp(-baseline_cumulative[index] * multiplier)))
        _check_expected(f"latent_event_risk:{point.horizon.label}", point.probability, expected)
    event_probabilities = -np.expm1(-multiplier[:, None] * baseline_cumulative[None, :])
    auc_probabilities = -np.expm1(-_hazard_at_horizon(spec, baseline_cumulative) * multiplier)
    calibration = CalibrationResult(
        "piecewise_exponential_proportional_hazards",
        (
            ("signal_coefficient", beta),
            ("hazard_ratio", float(np.exp(beta))),
            ("auc_horizon_days", spec.auc_horizon.days),
            ("baseline_cumulative_hazards", tuple(float(value) for value in baseline_cumulative)),
            ("baseline_interval_hazards", tuple(float(value) for value in baseline_intervals)),
            ("censoring_interval_hazards", tuple(float(value) for value in censoring_intervals)),
        ),
        (),
        _oracle_auc(auc_probabilities),
        spec.target_auc,
    )
    return SurvivalOutcomeLaw(
        spec,
        calibration,
        z,
        tuple(point.horizon for point in spec.event_risks),
        event_probabilities,
        auc_probabilities,
        multiplier,
        center,
        scale,
    )


def _draw_survival_arrays(
    spec: TimeToEventOutcome,
    baseline_cumulative: NDArray[np.float64],
    multiplier: NDArray[np.float64],
    rng: np.random.Generator,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    horizons = np.asarray([point.horizon.days for point in spec.event_risks], dtype=np.float64)
    censoring_cumulative = np.asarray(
        [-np.log1p(-point.probability) for point in spec.censoring_risks], dtype=np.float64
    )
    event_threshold = rng.exponential(size=multiplier.size) / multiplier
    censor_threshold = rng.exponential(size=multiplier.size)
    latent_event_time = _invert_piecewise(event_threshold, horizons, baseline_cumulative)
    censoring_time = _invert_piecewise(censor_threshold, horizons, censoring_cumulative)
    administrative = spec.administrative_horizon.days
    event = (latent_event_time <= censoring_time) & (latent_event_time <= administrative)
    observed_time = np.minimum(np.minimum(latent_event_time, censoring_time), administrative)
    return observed_time, np.asarray(event, dtype=np.bool_), latent_event_time, censoring_time


def _generate_survival(
    spec: TimeToEventOutcome, z: NDArray[np.float64], rng: np.random.Generator
) -> SurvivalGeneratedOutcome:
    law = _calibrate_survival(spec, z, 0.0, 1.0 if np.ptp(z) > 0.0 else 0.0)
    raw_hazards = law.calibration["baseline_cumulative_hazards"]
    if not isinstance(raw_hazards, tuple):
        raise RuntimeError("survival calibration parameters are malformed")
    baseline_cumulative = np.asarray(raw_hazards, dtype=np.float64)
    observed_time, event, latent_event_time, censoring_time = _draw_survival_arrays(
        spec, baseline_cumulative, law.hazard_multipliers, rng
    )
    checks: list[CalibrationCheck] = []
    for index, point in enumerate(spec.event_risks):
        expected = float(
            1.0 - np.mean(np.exp(-baseline_cumulative[index] * law.hazard_multipliers))
        )
        realized = float(np.mean(latent_event_time <= point.horizon.days))
        checks.append(
            _check(
                f"latent_event_risk:{point.horizon.label}",
                point.probability,
                expected,
                realized,
                _probability_tolerance(point.probability, z.size),
            )
        )
    for point in spec.censoring_risks:
        expected = point.probability
        realized = float(np.mean(censoring_time <= point.horizon.days))
        checks.append(
            _check(
                f"censoring_risk:{point.horizon.label}",
                point.probability,
                expected,
                realized,
                _probability_tolerance(point.probability, z.size),
            )
        )
    return SurvivalGeneratedOutcome(
        observed_time,
        event,
        latent_event_time,
        censoring_time,
        replace(law.calibration, checks=tuple(checks)),
    )


def _select_row_indices(size: int, indices: ArrayLike | None) -> NDArray[np.int64] | None:
    if indices is None:
        return None
    selected = integer_indices(indices, "indices")
    if np.any(selected >= size):
        raise ValueError("indices must be smaller than the calibrated row count")
    return selected


def _float_param(calibration: CalibrationResult, name: str) -> float:
    value = calibration[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuntimeError(f"{calibration.family} calibration parameter {name!r} is malformed")
    return float(value)


def _transport_outcome_law(law: OutcomeLaw, new_signal: NDArray[np.float64]) -> OutcomeLaw:
    """Evaluate a calibrated outcome law on a score using the law's saved standardisation."""
    raw = np.asarray(new_signal, dtype=np.float64)
    if raw.ndim != 1 or not raw.size or not np.isfinite(raw).all():
        raise CalibrationError("signal must be a finite non-empty one-dimensional array")
    if law.signal_scale == 0.0:
        z = np.zeros_like(raw)
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            z = (raw - law.signal_center) / law.signal_scale
        if not np.isfinite(z).all():
            raise CalibrationError("transported signal is not finite after scaling")
    if isinstance(law, BinaryOutcomeLaw):
        intercept = _float_param(law.calibration, "intercept")
        beta = _float_param(law.calibration, "signal_coefficient")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            linear = intercept + beta * z
            if not np.isfinite(linear).all():
                raise CalibrationError("transported binary linear predictor is not finite")
            if law.calibration.family == "bernoulli_logit":
                probabilities = expit(linear)
            elif law.calibration.family == "bernoulli_log":
                probabilities = np.exp(linear)
            else:
                probabilities = linear
        if not np.isfinite(probabilities).all() or np.any(
            (probabilities < 0.0) | (probabilities > 1.0)
        ):
            raise CalibrationError("transported binary conditional probabilities leave [0, 1]")
        calibration = CalibrationResult(
            law.calibration.family,
            law.calibration.parameters,
            (),
            _oracle_auc(probabilities),
            None,
        )
        return BinaryOutcomeLaw(
            law.spec, calibration, z, probabilities, law.signal_center, law.signal_scale
        )
    if isinstance(law, ContinuousOutcomeLaw):
        intercept = _float_param(law.calibration, "intercept")
        beta = _float_param(law.calibration, "signal_coefficient")
        params = law.calibration.parameter_dict
        source_r2 = (
            _float_param(law.calibration, "source_variance_explained")
            if "source_variance_explained" in params
            else _float_param(law.calibration, "variance_explained")
        )
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            means = intercept + beta * z
            if not np.isfinite(means).all():
                raise CalibrationError("transported continuous conditional means are not finite")
            signal_variance = float(np.var(means))
            total_variance = signal_variance + law.residual_standard_deviation**2
            if not np.isfinite(signal_variance) or not np.isfinite(total_variance):
                raise CalibrationError(
                    "transported continuous variance is not finite; rescale the features"
                )
            period_r2 = 0.0 if total_variance == 0.0 else signal_variance / total_variance
        if not np.isfinite(period_r2):
            raise CalibrationError("transported continuous explained variance is not finite")
        calibration = CalibrationResult(
            law.calibration.family,
            (
                ("intercept", intercept),
                ("signal_coefficient", beta),
                ("residual_standard_deviation", law.residual_standard_deviation),
                ("variance_explained", period_r2),
                ("source_variance_explained", source_r2),
            ),
            (),
        )
        return ContinuousOutcomeLaw(
            law.spec,
            calibration,
            z,
            means,
            law.residual_standard_deviation,
            law.signal_center,
            law.signal_scale,
        )
    if isinstance(law, CountOutcomeLaw):
        scalar_exposure = np.asarray(law.spec.exposure, dtype=np.float64)
        if scalar_exposure.ndim != 0:
            raise OutcomeSpecificationError(
                "transporting CountOutcome across periods requires a scalar exposure"
            )
        intercept = _float_param(law.calibration, "intercept")
        beta = _float_param(law.calibration, "signal_coefficient")
        exposure = np.full(z.size, float(scalar_exposure), dtype=np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            means = exposure * np.exp(intercept + beta * z)
        if not np.isfinite(means).all() or np.any(means <= 0.0):
            raise CalibrationError("transported count expected values must be finite and positive")
        calibration = CalibrationResult(law.calibration.family, law.calibration.parameters, ())
        return CountOutcomeLaw(
            law.spec,
            calibration,
            z,
            means,
            exposure,
            law.variance_to_mean,
            law.signal_center,
            law.signal_scale,
        )
    if isinstance(law, OrdinalOutcomeLaw):
        raw_thresholds = law.calibration["thresholds"]
        if not isinstance(raw_thresholds, tuple):
            raise RuntimeError("ordinal calibration parameters are malformed")
        beta = _float_param(law.calibration, "signal_coefficient")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled_signal = beta * z
            if not np.isfinite(scaled_signal).all():
                raise CalibrationError("transported ordinal linear predictor is not finite")
            conditional_cdf = np.column_stack(
                [expit(value - scaled_signal) for value in raw_thresholds]
            )
            category_probabilities = np.diff(
                np.column_stack([np.zeros(z.size), conditional_cdf, np.ones(z.size)]), axis=1
            )
        calibration = CalibrationResult(law.calibration.family, law.calibration.parameters, ())
        return OrdinalOutcomeLaw(
            law.spec,
            calibration,
            z,
            category_probabilities,
            law.categories,
            law.signal_center,
            law.signal_scale,
        )
    if isinstance(law, SurvivalOutcomeLaw):
        raw_hazards = law.calibration["baseline_cumulative_hazards"]
        if not isinstance(raw_hazards, tuple):
            raise RuntimeError("survival calibration parameters are malformed")
        beta = _float_param(law.calibration, "signal_coefficient")
        baseline_cumulative = np.asarray(raw_hazards, dtype=np.float64)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            log_multiplier = beta * z
        if not np.isfinite(log_multiplier).all():
            raise CalibrationError("transported survival linear predictor is not finite")
        multiplier = _hazard_multiplier(log_multiplier)
        event_probabilities = -np.expm1(-multiplier[:, None] * baseline_cumulative[None, :])
        auc_probabilities = -np.expm1(
            -_hazard_at_horizon(law.spec, baseline_cumulative) * multiplier
        )
        calibration = CalibrationResult(
            law.calibration.family,
            law.calibration.parameters,
            (),
            _oracle_auc(auc_probabilities),
            None,
        )
        return SurvivalOutcomeLaw(
            law.spec,
            calibration,
            z,
            law.horizons,
            event_probabilities,
            auc_probabilities,
            multiplier,
            law.signal_center,
            law.signal_scale,
        )
    raise TypeError(f"unsupported outcome law: {type(law).__name__}")


@overload
def calibrate_outcome(spec: BinaryOutcome, signal: NDArray[np.float64]) -> BinaryOutcomeLaw: ...


@overload
def calibrate_outcome(
    spec: ContinuousOutcome, signal: NDArray[np.float64]
) -> ContinuousOutcomeLaw: ...


@overload
def calibrate_outcome(spec: CountOutcome, signal: NDArray[np.float64]) -> CountOutcomeLaw: ...


@overload
def calibrate_outcome(spec: OrdinalOutcome, signal: NDArray[np.float64]) -> OrdinalOutcomeLaw: ...


@overload
def calibrate_outcome(
    spec: TimeToEventOutcome, signal: NDArray[np.float64]
) -> SurvivalOutcomeLaw: ...


@overload
def calibrate_outcome(spec: OutcomeSpec, signal: NDArray[np.float64]) -> OutcomeLaw: ...


def calibrate_outcome(spec: OutcomeSpec, signal: NDArray[np.float64]) -> OutcomeLaw:
    """Calibrate an outcome model once on `signal` without drawing outcomes.

    Standardises `signal` to mean zero and unit population standard deviation (or zeros if
    constant), solves the model parameters and stores each row's exact conditional outcome
    distribution so repeated draws share one fixed law.

    Args:
        spec: Outcome family and observable calibration targets.
        signal: Finite, non-empty generating-score vector in row order.

    Returns:
        A read-only calibrated outcome law holding model parameters and per-row truth.

    Raises:
        OutcomeSpecificationError: Invalid exposure length, fewer than two rows for continuous
            calibration, or a non-zero continuous effect with a constant score.
        CalibrationError: The model cannot use the score or attain the requested targets.
        TypeError: The outcome specification type is unsupported.
    """
    z, center, scale = _signal_stats(signal)
    if isinstance(spec, BinaryOutcome):
        return _calibrate_binary(spec, z, center, scale)
    if isinstance(spec, ContinuousOutcome):
        return _calibrate_continuous(spec, z, center, scale)
    if isinstance(spec, CountOutcome):
        return _calibrate_count(spec, z, center, scale)
    if isinstance(spec, OrdinalOutcome):
        return _calibrate_ordinal(spec, z, center, scale)
    if isinstance(spec, TimeToEventOutcome):
        return _calibrate_survival(spec, z, center, scale)
    raise TypeError(f"unsupported outcome specification: {type(spec).__name__}")


@overload
def draw_outcome(
    law: BinaryOutcomeLaw, rng: np.random.Generator, *, indices: ArrayLike | None = None
) -> BinaryGeneratedOutcome: ...


@overload
def draw_outcome(
    law: ContinuousOutcomeLaw, rng: np.random.Generator, *, indices: ArrayLike | None = None
) -> ContinuousGeneratedOutcome: ...


@overload
def draw_outcome(
    law: CountOutcomeLaw, rng: np.random.Generator, *, indices: ArrayLike | None = None
) -> CountGeneratedOutcome: ...


@overload
def draw_outcome(
    law: OrdinalOutcomeLaw, rng: np.random.Generator, *, indices: ArrayLike | None = None
) -> OrdinalGeneratedOutcome: ...


@overload
def draw_outcome(
    law: SurvivalOutcomeLaw, rng: np.random.Generator, *, indices: ArrayLike | None = None
) -> SurvivalGeneratedOutcome: ...


@overload
def draw_outcome(
    law: OutcomeLaw, rng: np.random.Generator, *, indices: ArrayLike | None = None
) -> GeneratedOutcome: ...


def draw_outcome(
    law: OutcomeLaw,
    rng: np.random.Generator,
    *,
    indices: ArrayLike | None = None,
) -> GeneratedOutcome:
    """Draw outcomes from a calibrated `OutcomeLaw` without recalibrating.

    Draws are unfiltered samples from the frozen per-row distributions and do not raise
    `RealizationError`.

    Args:
        law: Calibrated outcome law returned by `calibrate_outcome`.
        rng: Seeded NumPy random generator.
        indices: Optional zero-based row indices into `law` (repeats allowed). Defaults to all
            calibrated rows in order.

    Returns:
        Read-only simulated outcomes carrying `law.calibration`.

    Raises:
        ValueError: Row indices are invalid or out of range.
        TypeError: The outcome law type is unsupported.
    """
    selected = _select_row_indices(law.sample_count, indices)
    if isinstance(law, BinaryOutcomeLaw):
        probabilities = law.probabilities if selected is None else law.probabilities[selected]
        values = rng.binomial(1, probabilities).astype(np.int8)
        return BinaryGeneratedOutcome(values, law.calibration)
    if isinstance(law, ContinuousOutcomeLaw):
        means = law.means if selected is None else law.means[selected]
        drawn = means + rng.normal(0.0, law.residual_standard_deviation, size=means.size)
        return ContinuousGeneratedOutcome(np.asarray(drawn, dtype=np.float64), law.calibration)
    if isinstance(law, CountOutcomeLaw):
        means = law.expected_counts if selected is None else law.expected_counts[selected]
        exposure = law.exposure if selected is None else law.exposure[selected]
        counts = _draw_count_values(means, law.variance_to_mean, rng)
        return CountGeneratedOutcome(counts, exposure, law.calibration)
    if isinstance(law, OrdinalOutcomeLaw):
        raw_thresholds = law.calibration["thresholds"]
        if not isinstance(raw_thresholds, tuple):
            raise RuntimeError("ordinal calibration parameters are malformed")
        raw_beta = _float_param(law.calibration, "signal_coefficient")
        z = law.signal if selected is None else law.signal[selected]
        conditional_cdf = np.column_stack([expit(value - raw_beta * z) for value in raw_thresholds])
        uniforms = rng.random(z.size)
        codes = np.sum(uniforms[:, None] > conditional_cdf, axis=1).astype(np.int64)
        return OrdinalGeneratedOutcome(codes, law.categories, law.calibration)
    if isinstance(law, SurvivalOutcomeLaw):
        raw_hazards = law.calibration["baseline_cumulative_hazards"]
        if not isinstance(raw_hazards, tuple):
            raise RuntimeError("survival calibration parameters are malformed")
        baseline_cumulative = np.asarray(raw_hazards, dtype=np.float64)
        multipliers = (
            law.hazard_multipliers if selected is None else law.hazard_multipliers[selected]
        )
        observed_time, event, latent_event_time, censoring_time = _draw_survival_arrays(
            law.spec, baseline_cumulative, multipliers, rng
        )
        return SurvivalGeneratedOutcome(
            observed_time, event, latent_event_time, censoring_time, law.calibration
        )
    raise TypeError(f"unsupported outcome law: {type(law).__name__}")


def generate_outcome(
    spec: OutcomeSpec,
    signal: NDArray[np.float64],
    rng: np.random.Generator,
) -> GeneratedOutcome:
    """Calibrate the model and draw one outcome per input row.

    Args:
        signal: Finite, non-empty generating-score vector in row order. Rescaled to mean zero and
            unit population standard deviation, or replaced with zeros if constant.

    Returns:
        Read-only outcome arrays and model diagnostics. Survival times are in days.

    Raises:
        OutcomeSpecificationError: Exposure vector length differs from the score length, or Gaussian
            generation has fewer than two rows or a non-zero effect with a constant score.
        CalibrationError: The model cannot use the score or attain the requested targets.
        RealizationError: Simulated summaries exceed their sampling tolerance.
        TypeError: The outcome specification type is unsupported.
    """
    z = _signal(signal)
    if isinstance(spec, BinaryOutcome):
        return _generate_binary(spec, z, rng)
    if isinstance(spec, ContinuousOutcome):
        return _generate_continuous(spec, z, rng)
    if isinstance(spec, CountOutcome):
        return _generate_count(spec, z, rng)
    if isinstance(spec, OrdinalOutcome):
        return _generate_ordinal(spec, z, rng)
    if isinstance(spec, TimeToEventOutcome):
        return _generate_survival(spec, z, rng)
    raise TypeError(f"unsupported outcome specification: {type(spec).__name__}")
