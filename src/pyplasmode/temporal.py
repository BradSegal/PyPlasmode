"""Calibrate and draw outcomes whose generating law changes across time or periods."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pyplasmode._validation import identities, integer
from pyplasmode.data import Population, SamplingMethod, sample_population
from pyplasmode.generate import _draw_population_rows
from pyplasmode.outcomes import (
    BinaryGeneratedOutcome,
    BinaryOutcome,
    BinaryOutcomeLaw,
    CalibrationResult,
    ContinuousGeneratedOutcome,
    ContinuousOutcome,
    ContinuousOutcomeLaw,
    CountGeneratedOutcome,
    CountOutcome,
    CountOutcomeLaw,
    GeneratedOutcome,
    OrdinalGeneratedOutcome,
    OrdinalOutcome,
    OrdinalOutcomeLaw,
    OutcomeLaw,
    OutcomeSpec,
    OutcomeSpecificationError,
    ParameterValue,
    SurvivalGeneratedOutcome,
    SurvivalOutcomeLaw,
    TimeToEventOutcome,
    _oracle_auc,
    _readonly,
    _transport_outcome_law,
    calibrate_outcome,
    draw_outcome,
)
from pyplasmode.structures import FeatureSets
from pyplasmode.truth import (
    MaterializedTruth,
    TruthSpec,
    _apply_truth_transform,
    _freeze_truth_spec,
    _materialize_with_transform,
    _TruthTransform,
)


def _normalize_period_labels(
    periods: Sequence[str] | ArrayLike, expected_size: int
) -> tuple[str, ...]:
    if isinstance(periods, np.ndarray):
        if periods.ndim != 1 or periods.shape[0] != expected_size:
            raise ValueError("periods must contain one label per population row")
        if periods.dtype.kind not in {"U", "O"}:
            raise ValueError("periods must contain non-empty string labels")
        items: Sequence[object] = periods.tolist()
    elif isinstance(periods, (str, bytes)):
        raise ValueError("periods must contain one string label per population row")
    elif isinstance(periods, Sequence):
        if len(periods) != expected_size:
            raise ValueError("periods must contain one label per population row")
        items = periods
    else:
        array = np.asarray(periods, dtype=object)
        if array.ndim != 1 or array.shape[0] != expected_size:
            raise ValueError("periods must contain one label per population row")
        items = array.tolist()
    if any(not isinstance(item, str) or not item or item.strip() != item for item in items):
        raise ValueError("periods must contain non-empty normalized strings")
    return tuple(str(item) for item in items)


def assign_periods(
    times: ArrayLike,
    boundaries: Sequence[float],
    labels: Sequence[str],
) -> tuple[str, ...]:
    """Bin numeric observation times into named ordered periods.

    Intervals are half-open `[boundaries[k], boundaries[k + 1])` except for the final period,
    which is closed `[boundaries[-2], boundaries[-1]]`.

    Args:
        times: One-dimensional finite numeric time for each patient.
        boundaries: Strictly increasing finite period endpoints of length `len(labels) + 1`.
        labels: Unique non-empty period labels in ascending time order.

    Returns:
        Period label for each observation in input order.

    Raises:
        ValueError: Non-finite or out-of-range times, non-increasing boundaries or mismatched
            labels.
    """
    time_array = np.asarray(times, dtype=np.float64)
    if time_array.ndim != 1 or not time_array.size or not np.isfinite(time_array).all():
        raise ValueError("times must be a finite non-empty one-dimensional numeric array")
    bounds = np.asarray(boundaries, dtype=np.float64)
    if bounds.ndim != 1 or bounds.size < 2 or not np.isfinite(bounds).all():
        raise ValueError("boundaries must contain at least two finite endpoints")
    if np.any(np.diff(bounds) <= 0.0):
        raise ValueError("boundaries must be strictly increasing")
    period_labels = tuple(labels)
    identities(period_labels, "labels")
    if len(period_labels) != bounds.size - 1:
        raise ValueError("labels length must be one fewer than boundaries length")
    if np.any((time_array < bounds[0]) | (time_array > bounds[-1])):
        raise ValueError("times contain values outside period boundaries")
    bucket = np.searchsorted(bounds[1:-1], time_array, side="right")
    return tuple(period_labels[int(index)] for index in bucket)


@dataclass(frozen=True, slots=True)
class PeriodSpec:
    """Outcome and signal specification for one time period.

    Provide `outcome` to calibrate a period-specific law on that period's patients. Omit both
    `outcome` and `truth` in a later period to carry forward the previous period's frozen score
    transform and conditional outcome law unchanged onto the new period's patient mix (pure
    covariate shift).

    Attributes:
        period: Unique non-empty period identifier matching the patient period labels.
        outcome: Outcome specification calibrated once on this period's rows, or `None` to
            transport the previous period's calibrated conditional law.
        truth: Optional period-specific generating signal specification. When `None`, the
            baseline signal specification is used.
    """

    period: str
    outcome: OutcomeSpec | None = None
    truth: TruthSpec | None = None

    def __post_init__(self) -> None:
        identities((self.period,), "period")
        if self.truth is not None and self.outcome is None:
            raise OutcomeSpecificationError(
                "PeriodSpec with a period-specific truth must also specify an outcome"
            )


@dataclass(frozen=True, slots=True)
class CalibratedPeriod:
    """Fixed generating score and calibrated outcome law for one period.

    Attributes:
        period: Period identifier.
        row_indices: Read-only zero-based indices of this period's patients in the full population.
        truth: Generating score and recovery targets on this period's patients.
        outcome_law: Calibrated or transported outcome law holding per-patient truth.
        transported: `True` when this period carried forward the previous period's conditional law
            without recalibrating.
    """

    period: str
    row_indices: NDArray[np.int64]
    truth: MaterializedTruth
    outcome_law: OutcomeLaw
    transported: bool = False

    def __post_init__(self) -> None:
        frozen = np.array(self.row_indices, dtype=np.int64, copy=True)
        frozen.setflags(write=False)
        object.__setattr__(self, "row_indices", frozen)

    @property
    def calibration(self) -> CalibrationResult:
        """Return this period's calibration parameters and oracle AUC."""
        return self.outcome_law.calibration

    @property
    def sample_count(self) -> int:
        """Return the number of patients in this period."""
        return int(self.row_indices.size)


@dataclass(frozen=True, slots=True)
class CalibratedTemporalPopulation:
    """A population with period-specific fixed outcome laws and per-patient truth.

    Each period is calibrated once (or transported unchanged for pure covariate shift) and then
    held fixed across all draws.

    Attributes:
        population: Source feature matrix and feature IDs across all periods.
        patient_periods: Period label for every patient in population row order.
        periods: Ordered per-period calibrated laws and row indices.
        signal: Read-only per-patient generating score in population row order.
        seed: Non-negative seed used to materialise period truths.
    """

    population: Population
    patient_periods: tuple[str, ...]
    periods: tuple[CalibratedPeriod, ...]
    signal: NDArray[np.float64]
    seed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", _readonly(self.signal))

    @property
    def sample_count(self) -> int:
        """Return the total number of patients across all periods."""
        return self.population.sample_count

    @property
    def feature_ids(self) -> tuple[str, ...]:
        """Return feature IDs in column order."""
        return self.population.feature_ids

    @property
    def period_names(self) -> tuple[str, ...]:
        """Return ordered period identifiers."""
        return tuple(item.period for item in self.periods)

    @property
    def period_calibrations(self) -> dict[str, CalibrationResult]:
        """Return a fresh dictionary mapping each period name to its calibration result."""
        return {item.period: item.calibration for item in self.periods}

    @property
    def period_laws(self) -> dict[str, OutcomeLaw]:
        """Return a fresh dictionary mapping each period name to its calibrated outcome law."""
        return {item.period: item.outcome_law for item in self.periods}

    def period(self, name: str) -> CalibratedPeriod:
        """Look up one calibrated period by name."""
        for item in self.periods:
            if item.period == name:
                return item
        raise KeyError(name)

    @property
    def probabilities(self) -> NDArray[np.float64]:
        """Return each patient's true event probability in their period (binary outcomes only)."""
        if not all(isinstance(item.outcome_law, BinaryOutcomeLaw) for item in self.periods):
            raise TypeError("probabilities are only defined for binary temporal outcome laws")
        values = np.empty(self.sample_count, dtype=np.float64)
        for item in self.periods:
            assert isinstance(item.outcome_law, BinaryOutcomeLaw)
            values[item.row_indices] = item.outcome_law.probabilities
        values.setflags(write=False)
        return values

    @property
    def means(self) -> NDArray[np.float64]:
        """Return each patient's true conditional mean in their period (continuous outcomes)."""
        if not all(isinstance(item.outcome_law, ContinuousOutcomeLaw) for item in self.periods):
            raise TypeError("means are only defined for continuous temporal outcome laws")
        values = np.empty(self.sample_count, dtype=np.float64)
        for item in self.periods:
            assert isinstance(item.outcome_law, ContinuousOutcomeLaw)
            values[item.row_indices] = item.outcome_law.means
        values.setflags(write=False)
        return values

    @property
    def residual_standard_deviations(self) -> NDArray[np.float64]:
        """Return each patient's conditional noise standard deviation (continuous outcomes)."""
        if not all(isinstance(item.outcome_law, ContinuousOutcomeLaw) for item in self.periods):
            raise TypeError(
                "residual_standard_deviations are only defined for continuous temporal laws"
            )
        values = np.empty(self.sample_count, dtype=np.float64)
        for item in self.periods:
            assert isinstance(item.outcome_law, ContinuousOutcomeLaw)
            values[item.row_indices] = item.outcome_law.residual_standard_deviation
        values.setflags(write=False)
        return values

    @property
    def expected_counts(self) -> NDArray[np.float64]:
        """Return each patient's true expected count in their period (count outcomes)."""
        if not all(isinstance(item.outcome_law, CountOutcomeLaw) for item in self.periods):
            raise TypeError("expected_counts are only defined for count temporal outcome laws")
        values = np.empty(self.sample_count, dtype=np.float64)
        for item in self.periods:
            assert isinstance(item.outcome_law, CountOutcomeLaw)
            values[item.row_indices] = item.outcome_law.expected_counts
        values.setflags(write=False)
        return values

    @property
    def exposure(self) -> NDArray[np.float64]:
        """Return each patient's exposure in population row order (count outcomes)."""
        if not all(isinstance(item.outcome_law, CountOutcomeLaw) for item in self.periods):
            raise TypeError("exposure is only defined for count temporal outcome laws")
        values = np.empty(self.sample_count, dtype=np.float64)
        for item in self.periods:
            assert isinstance(item.outcome_law, CountOutcomeLaw)
            values[item.row_indices] = item.outcome_law.exposure
        values.setflags(write=False)
        return values

    @property
    def categories(self) -> tuple[str, ...]:
        """Return ordered category labels (ordinal outcomes)."""
        if not all(isinstance(item.outcome_law, OrdinalOutcomeLaw) for item in self.periods):
            raise TypeError("categories are only defined for ordinal temporal outcome laws")
        first = self.periods[0].outcome_law
        assert isinstance(first, OrdinalOutcomeLaw)
        return first.categories

    @property
    def category_probabilities(self) -> NDArray[np.float64]:
        """Return each patient's category probabilities in their period (ordinal outcomes)."""
        if not all(isinstance(item.outcome_law, OrdinalOutcomeLaw) for item in self.periods):
            raise TypeError(
                "category_probabilities are only defined for ordinal temporal outcome laws"
            )
        first = self.periods[0].outcome_law
        assert isinstance(first, OrdinalOutcomeLaw)
        values = np.empty((self.sample_count, len(first.categories)), dtype=np.float64)
        for item in self.periods:
            assert isinstance(item.outcome_law, OrdinalOutcomeLaw)
            values[item.row_indices] = item.outcome_law.category_probabilities
        values.setflags(write=False)
        return values

    @property
    def auc_horizon_probabilities(self) -> NDArray[np.float64]:
        """Return each patient's uncensored event probability at their period's AUC horizon.

        When periods use different `auc_horizon` values, entries correspond to different event
        horizons and should be evaluated within period rather than pooled directly.
        """
        if not all(isinstance(item.outcome_law, SurvivalOutcomeLaw) for item in self.periods):
            raise TypeError(
                "auc_horizon_probabilities are only defined for survival temporal outcome laws"
            )
        values = np.empty(self.sample_count, dtype=np.float64)
        for item in self.periods:
            assert isinstance(item.outcome_law, SurvivalOutcomeLaw)
            values[item.row_indices] = item.outcome_law.auc_horizon_probabilities
        values.setflags(write=False)
        return values

    @property
    def hazard_multipliers(self) -> NDArray[np.float64]:
        """Return each patient's hazard multiplier in their period (survival outcomes)."""
        if not all(isinstance(item.outcome_law, SurvivalOutcomeLaw) for item in self.periods):
            raise TypeError(
                "hazard_multipliers are only defined for survival temporal outcome laws"
            )
        values = np.empty(self.sample_count, dtype=np.float64)
        for item in self.periods:
            assert isinstance(item.outcome_law, SurvivalOutcomeLaw)
            values[item.row_indices] = item.outcome_law.hazard_multipliers
        values.setflags(write=False)
        return values


@dataclass(frozen=True, slots=True)
class TemporalPlasmode:
    """Sampled multi-period features paired with simulated outcomes from fixed period laws.

    Attributes:
        X: Read-only feature matrix in draw order.
        feature_ids: Feature IDs in column order.
        periods: Period label for each drawn row.
        outcome: Simulated outcomes in draw order across all drawn periods.
        signal: Read-only generating score for each drawn row in its period.
        calibrations: Ordered `(period, CalibrationResult)` pairs from the underlying law.
        source_indices: Read-only zero-based indices into the calibrated population.
        seed: Non-negative seed used to draw this study.
        sampling_method: Whether rows were drawn with or without replacement.
    """

    X: NDArray[np.float64]
    feature_ids: tuple[str, ...]
    periods: tuple[str, ...]
    outcome: GeneratedOutcome
    signal: NDArray[np.float64]
    calibrations: tuple[tuple[str, CalibrationResult], ...]
    source_indices: NDArray[np.int64]
    seed: int
    sampling_method: SamplingMethod

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", _readonly(self.signal))

    @property
    def period_calibrations(self) -> dict[str, CalibrationResult]:
        """Return a fresh dictionary mapping each period name to its calibration result."""
        return dict(self.calibrations)


def _validate_period_outcomes(specs: tuple[PeriodSpec, ...]) -> None:
    if not specs:
        raise ValueError("period_specs must contain at least one PeriodSpec")
    identities(tuple(spec.period for spec in specs), "period_specs")
    if specs[0].outcome is None:
        raise OutcomeSpecificationError("the first PeriodSpec must specify an outcome")
    first_outcome = specs[0].outcome
    outcome_type = type(first_outcome)
    if not isinstance(
        first_outcome,
        (BinaryOutcome, ContinuousOutcome, CountOutcome, OrdinalOutcome, TimeToEventOutcome),
    ):
        raise TypeError(f"unsupported outcome specification: {outcome_type.__name__}")
    for spec in specs[1:]:
        if spec.outcome is None:
            continue
        if not isinstance(spec.outcome, outcome_type):
            raise OutcomeSpecificationError(
                "all periods in a temporal law must share one outcome family"
            )
        if (
            isinstance(first_outcome, OrdinalOutcome)
            and isinstance(spec.outcome, OrdinalOutcome)
            and spec.outcome.categories != first_outcome.categories
        ):
            raise OutcomeSpecificationError(
                "ordinal temporal periods must share identical categories"
            )


def calibrate_temporal_population(
    population: Population,
    *,
    periods: Sequence[str] | ArrayLike,
    truth: TruthSpec,
    period_specs: Sequence[PeriodSpec],
    seed: int,
    feature_sets: FeatureSets | None = None,
) -> CalibratedTemporalPopulation:
    """Calibrate an outcome law that may change across ordered time periods.

    Each period in `period_specs` is calibrated once on its patients and then held fixed.
    Later periods may change the outcome level or effect size (`outcome=...`), shift the
    generating features (`truth=...`), or omit `outcome` to carry forward the previous period's
    frozen score transform and conditional outcome law unchanged onto the new patient mix.

    Args:
        population: Source feature matrix and feature IDs across all periods.
        periods: One non-empty period label per row of `population`.
        truth: Baseline generating signal specification used for periods with `truth=None`.
            Automatic feature choices and sampled weights are frozen on the first period.
        period_specs: Ordered non-empty sequence of `PeriodSpec` covering every label present in
            `periods`.
        seed: Non-negative seed for freezing baseline truth choices and per-period signals.
        feature_sets: Named feature groups required by `CorrelatedTruth` and `ModuleTruth`.

    Returns:
        A `CalibratedTemporalPopulation` exposing every patient's true chance in their period and
        each period's fixed calibration.

    Raises:
        ValueError: Invalid seed, period labels, missing or empty periods, or transporting a
            `CustomTruth` across periods.
        OutcomeSpecificationError: Missing first-period outcome, mixed outcome families,
            mismatched ordinal categories, or invalid per-period outcome settings.
        CalibrationError: Any period's targets or transported probabilities are infeasible.
    """
    integer(seed, "seed")
    patient_periods = _normalize_period_labels(periods, population.sample_count)
    specs = tuple(period_specs)
    _validate_period_outcomes(specs)
    period_array = np.asarray(patient_periods, dtype=object)
    declared_periods = {spec.period for spec in specs}
    observed_periods = set(patient_periods)
    unknown = sorted(observed_periods - declared_periods)
    if unknown:
        raise ValueError(f"periods contain labels absent from period_specs: {tuple(unknown)}")
    empty = tuple(spec.period for spec in specs if spec.period not in observed_periods)
    if empty:
        raise ValueError(f"period_specs contain periods with no patients: {empty}")

    seeds = np.random.SeedSequence(seed).spawn(len(specs) + 1)
    first_indices = np.flatnonzero(period_array == specs[0].period).astype(np.int64)
    first_population = Population(population.X[first_indices], population.feature_ids)
    frozen_baseline_truth = _freeze_truth_spec(
        truth,
        first_population,
        seed=int(seeds[0].generate_state(1, dtype=np.uint32)[0]),
        feature_sets=feature_sets,
    )

    calibrated_periods: list[CalibratedPeriod] = []
    combined_signal = np.empty(population.sample_count, dtype=np.float64)
    previous_transform: _TruthTransform | None = None
    previous_law: OutcomeLaw | None = None

    for spec, period_seed_seq in zip(specs, seeds[1:], strict=True):
        row_indices = np.flatnonzero(period_array == spec.period).astype(np.int64)
        period_population = Population(population.X[row_indices], population.feature_ids)
        if spec.outcome is None:
            if previous_law is None:
                raise RuntimeError("previous period outcome law is missing")
            if previous_transform is None:
                raise ValueError(
                    "transporting an outcome law across periods requires a built-in truth"
                )
            period_truth = _apply_truth_transform(previous_transform, period_population)
            period_law = _transport_outcome_law(previous_law, period_truth.signal)
            transported = True
        else:
            active_truth = frozen_baseline_truth if spec.truth is None else spec.truth
            period_truth, current_transform = _materialize_with_transform(
                active_truth,
                period_population,
                seed=int(period_seed_seq.generate_state(1, dtype=np.uint32)[0]),
                feature_sets=feature_sets,
            )
            period_law = calibrate_outcome(spec.outcome, period_truth.signal)
            previous_transform = current_transform
            previous_law = period_law
            transported = False
        combined_signal[row_indices] = period_truth.signal
        calibrated_periods.append(
            CalibratedPeriod(spec.period, row_indices, period_truth, period_law, transported)
        )

    return CalibratedTemporalPopulation(
        population,
        patient_periods,
        tuple(calibrated_periods),
        combined_signal,
        seed,
    )


def _combined_temporal_family(laws: tuple[OutcomeLaw, ...], fallback: str) -> str:
    families = {law.calibration.family for law in laws}
    if len(families) == 1:
        return f"temporal_{next(iter(families))}"
    return f"temporal_{fallback}"


def _draw_combined_temporal_outcome(
    calibrated: CalibratedTemporalPopulation,
    selected: NDArray[np.int64],
    rng: np.random.Generator,
) -> GeneratedOutcome:
    local_index = np.empty(calibrated.sample_count, dtype=np.int64)
    for item in calibrated.periods:
        local_index[item.row_indices] = np.arange(item.row_indices.size, dtype=np.int64)
    drawn_periods = np.asarray(
        [calibrated.patient_periods[int(idx)] for idx in selected], dtype=object
    )
    laws = tuple(item.outcome_law for item in calibrated.periods)
    size = selected.size
    period_count_param = (("period_count", float(len(calibrated.periods))),)
    first_law = laws[0]

    if isinstance(first_law, BinaryOutcomeLaw):
        values = np.empty(size, dtype=np.int8)
        for item in calibrated.periods:
            positions = np.flatnonzero(drawn_periods == item.period)
            if not positions.size:
                continue
            drawn = draw_outcome(item.outcome_law, rng, indices=local_index[selected[positions]])
            assert isinstance(drawn, BinaryGeneratedOutcome)
            values[positions] = drawn.values
        calibration = CalibrationResult(
            _combined_temporal_family(laws, "binary"),
            period_count_param,
            (),
            _oracle_auc(calibrated.probabilities[selected]),
            None,
        )
        return BinaryGeneratedOutcome(values, calibration)

    if isinstance(first_law, ContinuousOutcomeLaw):
        values_f = np.empty(size, dtype=np.float64)
        for item in calibrated.periods:
            positions = np.flatnonzero(drawn_periods == item.period)
            if not positions.size:
                continue
            drawn = draw_outcome(item.outcome_law, rng, indices=local_index[selected[positions]])
            assert isinstance(drawn, ContinuousGeneratedOutcome)
            values_f[positions] = drawn.values
        calibration = CalibrationResult(
            _combined_temporal_family(laws, "continuous"),
            period_count_param,
            (),
        )
        return ContinuousGeneratedOutcome(values_f, calibration)

    if isinstance(first_law, CountOutcomeLaw):
        counts = np.empty(size, dtype=np.int64)
        exposure = np.empty(size, dtype=np.float64)
        for item in calibrated.periods:
            positions = np.flatnonzero(drawn_periods == item.period)
            if not positions.size:
                continue
            drawn = draw_outcome(item.outcome_law, rng, indices=local_index[selected[positions]])
            assert isinstance(drawn, CountGeneratedOutcome)
            counts[positions] = drawn.values
            exposure[positions] = drawn.exposure
        calibration = CalibrationResult(
            _combined_temporal_family(laws, "count"),
            period_count_param,
            (),
        )
        return CountGeneratedOutcome(counts, exposure, calibration)

    if isinstance(first_law, OrdinalOutcomeLaw):
        codes = np.empty(size, dtype=np.int64)
        for item in calibrated.periods:
            positions = np.flatnonzero(drawn_periods == item.period)
            if not positions.size:
                continue
            drawn = draw_outcome(item.outcome_law, rng, indices=local_index[selected[positions]])
            assert isinstance(drawn, OrdinalGeneratedOutcome)
            codes[positions] = drawn.codes
        calibration = CalibrationResult(
            _combined_temporal_family(laws, "ordinal"),
            period_count_param,
            (),
        )
        return OrdinalGeneratedOutcome(codes, first_law.categories, calibration)

    if isinstance(first_law, SurvivalOutcomeLaw):
        observed_time = np.empty(size, dtype=np.float64)
        event = np.empty(size, dtype=np.bool_)
        latent_event_time = np.empty(size, dtype=np.float64)
        censoring_time = np.empty(size, dtype=np.float64)
        present_horizons: set[float] = set()
        for item in calibrated.periods:
            positions = np.flatnonzero(drawn_periods == item.period)
            if not positions.size:
                continue
            assert isinstance(item.outcome_law, SurvivalOutcomeLaw)
            present_horizons.add(item.outcome_law.spec.auc_horizon.days)
            drawn = draw_outcome(item.outcome_law, rng, indices=local_index[selected[positions]])
            assert isinstance(drawn, SurvivalGeneratedOutcome)
            observed_time[positions] = drawn.time
            event[positions] = drawn.event
            latent_event_time[positions] = drawn.latent_event_time
            censoring_time[positions] = drawn.censoring_time
        survival_params: tuple[tuple[str, ParameterValue], ...]
        if len(present_horizons) == 1:
            horizon_days = next(iter(present_horizons))
            survival_params = (
                ("period_count", float(len(calibrated.periods))),
                ("auc_horizon_days", horizon_days),
            )
            pooled_auc = _oracle_auc(calibrated.auc_horizon_probabilities[selected])
        else:
            survival_params = (
                ("period_count", float(len(calibrated.periods))),
                (
                    "pooled_oracle_auc_reason",
                    "selected periods use different auc_horizon values",
                ),
            )
            pooled_auc = None
        calibration = CalibrationResult(
            _combined_temporal_family(laws, "survival"),
            survival_params,
            (),
            pooled_auc,
            None,
        )
        return SurvivalGeneratedOutcome(
            observed_time, event, latent_event_time, censoring_time, calibration
        )

    raise TypeError(f"unsupported temporal outcome law: {type(first_law).__name__}")


def draw_temporal_plasmode(
    calibrated: CalibratedTemporalPopulation,
    *,
    sample_size: int | None = None,
    sample_sizes: Mapping[str, int] | None = None,
    seed: int,
    sampling_method: SamplingMethod = "with_replacement",
    indices: ArrayLike | None = None,
) -> TemporalPlasmode:
    """Draw one multi-period study from a fixed `CalibratedTemporalPopulation`.

    Specify exactly one of `sample_size` (sample across all periods), `sample_sizes` (a mapping
    from period name to positive row count), or explicit `indices` into `calibrated.population`.
    Every patient's outcome is drawn from their period's frozen law without recalibrating. For
    changing patient mix on a single static table under one fixed conditional law, use
    `calibrate_population` with `draw_plasmode(..., weights=...)`.

    Args:
        calibrated: Fixed temporal population law from `calibrate_temporal_population`.
        sample_size: Total rows to sample across all periods.
        sample_sizes: Mapping from period name to positive number of rows to draw in that period.
        seed: Non-negative seed for row sampling and outcome draws.
        sampling_method: Whether repeats are allowed when sampling with `sample_size` or
            `sample_sizes`.
        indices: Explicit zero-based indices into `calibrated.population`.

    Returns:
        A `TemporalPlasmode` with drawn features, period labels, outcomes and per-period
        calibrations.

    Raises:
        ValueError: Invalid seed, row selection or unknown period name.
    """
    integer(seed, "seed")
    modes = sum(option is not None for option in (sample_size, sample_sizes, indices))
    if modes != 1:
        raise ValueError("specify exactly one of sample_size, sample_sizes or indices")
    row_seed, outcome_seed = np.random.SeedSequence(seed).spawn(2)
    row_rng = np.random.default_rng(row_seed)

    if sample_sizes is not None:
        if not sample_sizes:
            raise ValueError("sample_sizes must contain at least one period")
        drawn_indices: list[NDArray[np.int64]] = []
        known_periods = set(calibrated.period_names)
        for name, count in sample_sizes.items():
            if name not in known_periods:
                raise ValueError(f"unknown period in sample_sizes: {name!r}")
            integer(count, f"sample_sizes[{name!r}]", minimum=1)
            period_item = calibrated.period(name)
            period_pop = Population(
                calibrated.population.X[period_item.row_indices],
                calibrated.feature_ids,
            )
            sampled = sample_population(
                period_pop,
                count,
                row_rng,
                method=sampling_method,
            )
            drawn_indices.append(period_item.row_indices[sampled.source_indices])
        selected = np.concatenate(drawn_indices).astype(np.int64)
        selected.setflags(write=False)
        X = np.array(calibrated.population.X[selected], copy=True)
        X.setflags(write=False)
        used_method = sampling_method
    else:
        sampled, used_method = _draw_population_rows(
            calibrated.population,
            sample_size=sample_size,
            indices=indices,
            sampling_method=sampling_method,
            weights=None,
            rng=row_rng,
        )
        selected = sampled.source_indices
        X = sampled.X

    outcome = _draw_combined_temporal_outcome(
        calibrated, selected, np.random.default_rng(outcome_seed)
    )
    row_periods = tuple(calibrated.patient_periods[int(index)] for index in selected)
    return TemporalPlasmode(
        X=X,
        feature_ids=calibrated.feature_ids,
        periods=row_periods,
        outcome=outcome,
        signal=calibrated.signal[selected],
        calibrations=tuple((item.period, item.calibration) for item in calibrated.periods),
        source_indices=selected,
        seed=seed,
        sampling_method=used_method,
    )
