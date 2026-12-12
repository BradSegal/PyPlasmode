"""Define the generating score, which outcomes are simulated from, and the recovery targets."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from pyplasmode._validation import identities, integer
from pyplasmode.data import Population
from pyplasmode.structures import FeatureSets

type TruthKind = Literal["null", "sparse", "correlated", "module", "interaction", "custom"]


@dataclass(frozen=True, slots=True)
class RecoveryGroup:
    """A group counted as found when at least one member is selected.

    Attributes:
        name: Group identifier.
        direct_feature: Designated generating feature, or `None` if there is none.
        features: Unique eligible feature IDs, including the direct feature if designated.
    """

    name: str
    direct_feature: str | None
    features: tuple[str, ...]

    def __post_init__(self) -> None:
        identities((self.name,), "group name")
        identities(self.features, "group features")
        if self.direct_feature is not None and self.direct_feature not in self.features:
            raise ValueError("group direct feature must belong to its members")


@dataclass(frozen=True, slots=True)
class FeatureWeight:
    """A signed feature weight whose magnitude counts towards weighted recovery.

    Attributes:
        feature: Feature ID.
        weight: Finite, non-zero weight. In built-in additive generating scores it multiplies a
            standardised
            feature before the score itself is standardised.
    """

    feature: str
    weight: float

    def __post_init__(self) -> None:
        identities((self.feature,), "weight feature")
        if not np.isfinite(self.weight) or self.weight == 0.0:
            raise ValueError("truth weights must be finite and non-zero")


@dataclass(frozen=True, slots=True)
class MaterializedTruth:
    """The generating score, one number per row, and the targets for scoring feature selection.

    Attributes:
        kind: Signal structure, such as `"sparse"` or `"custom"`.
        signal: Read-only score in input row order.
        feature_universe: All input feature IDs in column order.
        direct_features: IDs counted as exact selection targets.
        admissible_groups: Groups credited when a selection includes any member.
        weights: Signed coefficients for scoring coverage by absolute weight.
        graph_region: Target graph node IDs.
        center: Mean before score standardisation.
        scale: Population standard deviation before score standardisation.
        description: Label for the signal structure.

    Unused target tuples are empty. For a score built by `materialize_truth`,
    `center` and `scale` are both zero in the null case.
    """

    kind: TruthKind
    signal: NDArray[np.float64]
    feature_universe: tuple[str, ...]
    direct_features: tuple[str, ...] = ()
    admissible_groups: tuple[RecoveryGroup, ...] = ()
    weights: tuple[FeatureWeight, ...] = ()
    graph_region: tuple[str, ...] = ()
    center: float = 0.0
    scale: float = 1.0
    description: str = ""

    def __post_init__(self) -> None:
        if self.kind not in {"null", "sparse", "correlated", "module", "interaction", "custom"}:
            raise ValueError("unsupported truth kind")
        identities(self.feature_universe, "feature universe")
        identities(self.direct_features, "direct features", allow_empty=True)
        identities(
            tuple(item.feature for item in self.weights), "weighted features", allow_empty=True
        )
        identities(
            tuple(group.name for group in self.admissible_groups), "group names", allow_empty=True
        )
        identities(self.graph_region, "graph region", allow_empty=True)
        declared = (
            self.direct_features
            + tuple(item.feature for item in self.weights)
            + tuple(feature for group in self.admissible_groups for feature in group.features)
            + self.graph_region
        )
        if not set(declared) <= set(self.feature_universe):
            raise ValueError("truth targets must belong to the feature universe")
        if not np.isfinite(self.center) or not np.isfinite(self.scale) or self.scale < 0.0:
            raise ValueError("truth center and scale must be finite with non-negative scale")
        signal = np.asarray(self.signal, dtype=np.float64)
        if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
            raise ValueError("materialized truth signal must be finite and one-dimensional")
        if self.kind == "null" and (np.any(signal != 0.0) or declared):
            raise ValueError("null truth cannot contain signal or recovery targets")
        copied = np.array(signal, copy=True)
        copied.setflags(write=False)
        object.__setattr__(self, "signal", copied)


@dataclass(frozen=True, slots=True)
class SampledWeights:
    """Draw one weight per generating feature or group when the signal is built.

    Use it as `weights=` in `SparseTruth`, `CorrelatedTruth` or `ModuleTruth` to test recovery when
    generating features differ in importance. Each magnitude is drawn uniformly between `low` and
    `high`. The draw depends only on the seed and the number of weights, so the same seed gives
    the same weights, and it does not change which features an automatic selection picks. The
    drawn values are reported in the `weights` of the materialised truth.

    Attributes:
        low: Smallest magnitude, greater than zero.
        high: Largest magnitude, at least `low`. Equal bounds give every weight that magnitude.
        signs: `"positive"` keeps every weight positive. `"random"` gives each weight a positive
            or negative sign with equal probability.
    """

    low: float = 0.5
    high: float = 1.5
    signs: Literal["positive", "random"] = "positive"

    def __post_init__(self) -> None:
        if not (np.isfinite(self.low) and np.isfinite(self.high) and 0.0 < self.low <= self.high):
            raise ValueError("sampled weights require finite bounds with 0 < low <= high")
        if self.signs not in {"positive", "random"}:
            raise ValueError("sampled weight signs must be positive or random")


type WeightSpec = tuple[float, ...] | SampledWeights


@dataclass(frozen=True, slots=True)
class NullTruth:
    """A zero generating score."""


@dataclass(frozen=True, slots=True)
class SparseTruth:
    """Use a weighted sum of selected standardised features as the generating score.

    Specify either feature IDs or a count. Automatic selection searches in seeded random
    order and raises `ValueError` if it cannot find enough features within the correlation limit.

    Attributes:
        count: Number of features to pick automatically.
        features: Unique IDs of explicitly chosen features, also the exact selection targets.
        weights: Finite, non-zero coefficients in explicit feature order, defaulting to one, or
            `SampledWeights` to draw them, which also works with `count`.
        max_absolute_correlation: Maximum absolute Pearson correlation between any two automatically
            chosen features, in [0, 1). Ignored when `features` is supplied.
    """

    count: int | None = None
    features: tuple[str, ...] = ()
    weights: WeightSpec = ()
    max_absolute_correlation: float = 0.7

    def __post_init__(self) -> None:
        if (self.count is None) == (not self.features):
            raise ValueError("SparseTruth requires exactly one of count or features")
        if self.count is not None:
            integer(self.count, "sparse count", minimum=1)
        identities(self.features, "sparse features", allow_empty=True)
        if isinstance(self.weights, tuple):
            if self.weights and len(self.weights) != len(self.features):
                raise ValueError("sparse weights require one value per explicit feature")
            _validate_weights(self.weights)
        if not 0.0 <= self.max_absolute_correlation < 1.0:
            raise ValueError("max_absolute_correlation must be in [0, 1)")


@dataclass(frozen=True, slots=True)
class CorrelatedTruth:
    """Define the generating score as a weighted sum of contributions from disjoint groups.

    A selection finds a group if it contains any member. The input data determines the correlations.

    Attributes:
        group_names: Names of the groups in `FeatureSets`, in coefficient order.
        sentinels: One generating feature per group, in `group_names` order. In `"sentinels"`
            mode an empty tuple picks one member per group using the seed. The generating features
            are the exact recovery targets in this mode. Leave empty in `"group_means"` mode.
        weights: Finite, non-zero coefficients in `group_names` order, defaulting to one, or
            `SampledWeights` to draw them.
        signal_form: `"sentinels"` uses the standardised value of each chosen feature.
            `"group_means"` uses the mean of each group's standardised features.
    """

    group_names: tuple[str, ...]
    sentinels: tuple[str, ...] = ()
    weights: WeightSpec = ()
    signal_form: Literal["sentinels", "group_means"] = "sentinels"

    def __post_init__(self) -> None:
        identities(self.group_names, "correlated group_names")
        identities(self.sentinels, "sentinels", allow_empty=True)
        if self.signal_form not in {"sentinels", "group_means"}:
            raise ValueError("signal_form must be sentinels or group_means")
        if self.signal_form == "group_means" and self.sentinels:
            raise ValueError("group_means has no direct sentinels")
        if self.sentinels and len(self.sentinels) != len(self.group_names):
            raise ValueError("sentinels must contain one feature per group")
        if isinstance(self.weights, tuple):
            if self.weights and len(self.weights) != len(self.group_names):
                raise ValueError("correlated weights require one value per group")
            _validate_weights(self.weights)


@dataclass(frozen=True, slots=True)
class ModuleTruth:
    """Define a generating score as a weighted sum over a named set of standardised features.

    Attributes:
        set_name: Name of the set in `FeatureSets`.
        weights: Finite, non-zero coefficients in set order, defaulting to one, or
            `SampledWeights` to draw them.

    Weighted recovery divides the sum of selected absolute weights by the total absolute weight.
    """

    set_name: str
    weights: WeightSpec = ()

    def __post_init__(self) -> None:
        identities((self.set_name,), "module set_name")
        if isinstance(self.weights, tuple):
            _validate_weights(self.weights)


@dataclass(frozen=True, slots=True)
class InteractionTruth:
    """Define a generating score that depends jointly on two standardised features.

    Attributes:
        features: Two distinct feature IDs that form the joint selection target.
        operation: `"product"` multiplies values. `"threshold"` tests if both exceed the cutoff.
        threshold: Finite cutoff in feature standard deviations. With `"threshold"`, the indicator
            is one when both standardised values exceed the cutoff and zero otherwise. The
            indicator is then standardised to form the generating score. A constant indicator raises
            `ValueError` during generation.
    """

    features: tuple[str, str]
    operation: Literal["product", "threshold"] = "product"
    threshold: float = 0.0

    def __post_init__(self) -> None:
        identities(self.features, "interaction features")
        if len(self.features) != 2:
            raise ValueError("interaction truth requires two distinct features")
        if self.operation not in {"product", "threshold"}:
            raise ValueError("operation must be product or threshold")
        if not np.isfinite(self.threshold):
            raise ValueError("interaction threshold must be finite")


@dataclass(frozen=True, slots=True)
class CustomSignal:
    """Supply a user-defined generating score and optional targets for feature selection.

    Attributes:
        signal: Finite, non-constant score with one value per input row.
        direct_features: Feature IDs counted as exact targets.
        groups: Groups credited when any member is selected.
        weights: Signed coefficients used to score coverage by absolute weight.
        graph_region: Target feature IDs for graph scoring.
        description: Optional label for the signal structure.

    All target feature IDs must occur in the input columns.
    """

    signal: NDArray[np.float64]
    direct_features: tuple[str, ...] = ()
    groups: tuple[RecoveryGroup, ...] = ()
    weights: tuple[FeatureWeight, ...] = ()
    graph_region: tuple[str, ...] = ()
    description: str = ""


type CustomTruthFunction = Callable[
    [NDArray[np.float64], tuple[str, ...], np.random.Generator], CustomSignal
]


@dataclass(frozen=True, slots=True)
class CustomTruth:
    """Define the generating score with a user-supplied function.

    Attributes:
        function: Callback taking a read-only matrix, column IDs and a seeded NumPy generator.

    The callback must return the same `CustomSignal` contents for the same inputs and seed.
    """

    function: CustomTruthFunction

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise ValueError("custom truth function must be callable")


type TruthSpec = (
    NullTruth | SparseTruth | CorrelatedTruth | ModuleTruth | InteractionTruth | CustomTruth
)


def _validate_weights(weights: tuple[float, ...]) -> None:
    if any(not np.isfinite(weight) or weight == 0.0 for weight in weights):
        raise ValueError("truth weights must be finite and non-zero")


_WEIGHT_STREAM = 0x5745494748  # keeps weight draws apart from automatic feature choices


def _resolve_weights(weights: WeightSpec, count: int, seed: int) -> NDArray[np.float64]:
    """Return one coefficient per generating feature or group, drawing them if requested."""
    if isinstance(weights, SampledWeights):
        rng = np.random.default_rng(np.random.SeedSequence((seed, _WEIGHT_STREAM)))
        drawn = rng.uniform(weights.low, weights.high, size=count)
        if weights.signs == "random":
            drawn = drawn * rng.choice(np.asarray([-1.0, 1.0]), size=count)
        return np.asarray(drawn, dtype=np.float64)
    return np.asarray(weights or tuple(1.0 for _ in range(count)), dtype=np.float64)


def _standardize_vector(
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float, float, float, float]:
    """Standardise one finite vector, returning `(z, reference, peak, offset, scale)`."""
    if np.all(values == values[0]):
        return np.zeros_like(values), 0.0, 1.0, float(values[0]), 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        mean = float(np.mean(values))
        scale = float(np.std(values))
        if np.isfinite(mean) and np.isfinite(scale) and scale > 0.0:
            z = (values - mean) / scale
            if (
                np.isfinite(z).all()
                and np.isclose(float(np.mean(z)), 0.0, atol=1e-10)
                and np.isclose(float(np.std(z)), 1.0, rtol=1e-8, atol=1e-10)
            ):
                return z, 0.0, 1.0, mean, scale
        reference = float(values[0])
        shifted = values - reference
        if not np.isfinite(shifted).all():
            reference = 0.0
            shifted = values
        peak = float(np.max(np.abs(shifted)))
        if not np.isfinite(peak) or peak == 0.0:
            raise ValueError("feature cannot be standardised without overflow or underflow")
        unit = shifted / peak
        unit_offset = float(np.mean(unit))
        unit_centered = unit - unit_offset
        unit_scale = float(np.std(unit_centered))
        if not np.isfinite(unit_scale) or unit_scale == 0.0:
            raise ValueError("feature cannot be standardised without overflow or underflow")
        z = unit_centered / unit_scale
        if (
            not np.isfinite(z).all()
            or not np.isclose(float(np.mean(z)), 0.0, atol=1e-10)
            or not np.isclose(float(np.std(z)), 1.0, rtol=1e-8, atol=1e-10)
        ):
            raise ValueError("feature cannot be standardised accurately in float64")
        return z, reference, peak, unit_offset, unit_scale


def _completed_standardized_stats(
    population: Population, *, required_features: tuple[str, ...] = ()
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Median-complete and standardise columns, returning arrays and preprocessing stats."""
    required = _indices(population, required_features)
    matrix = np.array(population.X[:, required] if required_features else population.X, copy=True)
    all_missing = np.isnan(matrix).all(axis=0)
    unavailable = tuple(
        feature for feature, missing in zip(required_features, all_missing, strict=False) if missing
    )
    if unavailable:
        raise ValueError(f"truth features are entirely missing: {unavailable}")
    medians = np.zeros(matrix.shape[1], dtype=np.float64)
    observed = ~all_missing
    medians[observed] = np.nanmedian(matrix[:, observed], axis=0)
    missing_rows, missing_columns = np.where(np.isnan(matrix))
    matrix[missing_rows, missing_columns] = medians[missing_columns]

    column_count = matrix.shape[1]
    standardized = np.zeros_like(matrix, dtype=np.float64)
    references = np.zeros(column_count, dtype=np.float64)
    peaks = np.ones(column_count, dtype=np.float64)
    offsets = np.zeros(column_count, dtype=np.float64)
    scales = np.ones(column_count, dtype=np.float64)
    constants: list[str] = []
    for index in range(column_count):
        col = matrix[:, index]
        if np.all(col == col[0]):
            if required_features:
                constants.append(required_features[index])
            offsets[index] = float(col[0])
            continue
        z, ref, peak, offset, scale = _standardize_vector(col)
        standardized[:, index] = z
        references[index] = ref
        peaks[index] = peak
        offsets[index] = offset
        scales[index] = scale
    if constants:
        raise ValueError(f"truth features are constant: {tuple(constants)}")
    return standardized, medians, references, peaks, offsets, scales


def _completed_standardized(
    population: Population, *, required_features: tuple[str, ...] = ()
) -> NDArray[np.float64]:
    """Median-complete observed columns and retain missing columns as constants."""
    standardized, _, _, _, _, _ = _completed_standardized_stats(
        population, required_features=required_features
    )
    return standardized


def _indices(population: Population, features: tuple[str, ...]) -> NDArray[np.int64]:
    positions = {feature: index for index, feature in enumerate(population.feature_ids)}
    unknown = tuple(feature for feature in features if feature not in positions)
    if unknown:
        raise ValueError(f"truth contains unknown feature identities: {unknown}")
    return np.asarray([positions[feature] for feature in features], dtype=np.int64)


def _standardize_signal(signal: NDArray[np.float64]) -> tuple[NDArray[np.float64], float, float]:
    if signal.ndim != 1 or not np.isfinite(signal).all():
        raise ValueError("truth signal must be finite and one-dimensional")
    z, ref, peak, offset, scale = _standardize_vector(signal)
    if scale <= 0.0:
        raise ValueError("a non-null truth signal must be nonconstant")
    reported_center = offset if (ref == 0.0 and peak == 1.0) else ref + peak * offset
    reported_scale = scale if (ref == 0.0 and peak == 1.0) else peak * scale
    return z, reported_center, reported_scale


def _weighted_signal(
    standardized: NDArray[np.float64], indices: NDArray[np.int64], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    if not np.isfinite(weights).all() or np.all(weights == 0.0):
        raise ValueError("truth weights must be finite and not all zero")
    peak = float(np.max(np.abs(weights)))
    unit_weights = weights / peak
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        raw = np.asarray(standardized[:, indices] @ weights, dtype=np.float64)
        unit_raw = np.asarray(standardized[:, indices] @ unit_weights, dtype=np.float64)
        unit_std = float(np.std(unit_raw))
    if not np.isfinite(raw).all():
        raise ValueError("truth signal must be finite and one-dimensional")
    if unit_std <= 1e-12 * float(np.sum(np.abs(unit_weights))):
        raise ValueError("a non-null truth signal must be nonconstant")
    return raw


def _select_sparse(
    standardized: NDArray[np.float64], count: int, maximum: float, rng: np.random.Generator
) -> NDArray[np.int64]:
    variable = np.flatnonzero(np.std(standardized, axis=0) > 0.0)
    selected: list[int] = []
    for candidate in rng.permutation(variable):
        if all(
            abs(float(np.corrcoef(standardized[:, candidate], standardized[:, prior])[0, 1]))
            <= maximum
            for prior in selected
        ):
            selected.append(int(candidate))
        if len(selected) == count:
            return np.asarray(selected, dtype=np.int64)
    raise ValueError(f"could not select {count} features under max_absolute_correlation={maximum}")


def _materialize_custom(truth: CustomTruth, population: Population, seed: int) -> MaterializedTruth:
    readonly = np.array(population.X, copy=True)
    readonly.setflags(write=False)
    first = truth.function(readonly, population.feature_ids, np.random.default_rng(seed))
    second = truth.function(readonly, population.feature_ids, np.random.default_rng(seed))
    first_signal = np.asarray(first.signal, dtype=np.float64)
    second_signal = np.asarray(second.signal, dtype=np.float64)
    if first_signal.shape != (population.sample_count,):
        raise ValueError("custom truth signal shape must equal the population row count")
    same_metadata = (
        first.direct_features == second.direct_features
        and first.groups == second.groups
        and first.weights == second.weights
        and first.graph_region == second.graph_region
        and first.description == second.description
    )
    if not np.array_equal(first_signal, second_signal, equal_nan=True) or not same_metadata:
        raise ValueError("custom truth must be deterministic for identical inputs and seed")
    declared = (
        first.direct_features
        + tuple(feature for group in first.groups for feature in group.features)
        + tuple(item.feature for item in first.weights)
        + first.graph_region
    )
    _indices(population, declared)
    signal, center, scale = _standardize_signal(first_signal)
    return MaterializedTruth(
        kind="custom",
        signal=signal,
        feature_universe=population.feature_ids,
        direct_features=first.direct_features,
        admissible_groups=first.groups,
        weights=first.weights,
        graph_region=first.graph_region,
        center=center,
        scale=scale,
        description=first.description,
    )


def materialize_truth(
    truth: TruthSpec,
    population: Population,
    *,
    seed: int,
    feature_sets: FeatureSets | None = None,
) -> MaterializedTruth:
    """Compute the generating score and record the feature-selection targets.

    Built-in specifications median-impute and standardise the feature columns they use.
    Non-null generating scores are standardised to mean zero and unit population standard
    deviation. Null scores are zero on every row.

    Args:
        truth: Built-in signal specification or a `CustomTruth` wrapping a callback.
        seed: Non-negative integer for automatic choices or the custom callback.
        feature_sets: Named feature groups required by correlated and module specifications.

    Raises:
        ValueError: Invalid settings or targets, an infeasible automatic selection, a non-finite
            or constant non-null generating score, or a custom callback that returns the wrong
            shape or differs between identical calls.
        TypeError: The specification type is unsupported.
    """
    integer(seed, "seed")
    if isinstance(truth, NullTruth):
        return MaterializedTruth(
            kind="null",
            signal=np.zeros(population.sample_count),
            feature_universe=population.feature_ids,
            center=0.0,
            scale=0.0,
            description="No biomarker signal",
        )

    rng = np.random.default_rng(seed)
    if isinstance(truth, SparseTruth):
        if truth.features:
            features = truth.features
            standardized = _completed_standardized(population, required_features=features)
            selected = np.arange(len(features), dtype=np.int64)
        else:
            if truth.count is None:
                raise RuntimeError("sparse truth count is missing")
            standardized = _completed_standardized(population)
            selected = _select_sparse(
                standardized, truth.count, truth.max_absolute_correlation, rng
            )
            features = tuple(population.feature_ids[index] for index in selected)
        weights = _resolve_weights(truth.weights, len(features), seed)
        raw = _weighted_signal(standardized, selected, weights)
        signal, center, scale = _standardize_signal(raw)
        return MaterializedTruth(
            kind="sparse",
            signal=signal,
            feature_universe=population.feature_ids,
            direct_features=features,
            weights=tuple(
                FeatureWeight(feature, float(weight))
                for feature, weight in zip(features, weights, strict=True)
            ),
            center=center,
            scale=scale,
            description=f"Sparse exact truth over {len(features)} features",
        )

    if isinstance(truth, CorrelatedTruth):
        if feature_sets is None:
            raise ValueError("CorrelatedTruth requires FeatureSets")
        groups = tuple(feature_sets.get(name) for name in truth.group_names)
        all_members = tuple(feature for group in groups for feature in group.members)
        if len(set(all_members)) != len(all_members):
            raise ValueError("correlated truth requires disjoint groups")
        for group in groups:
            _indices(population, group.members)
        sentinels = (
            (
                truth.sentinels
                or tuple(
                    group.members[int(rng.integers(0, len(group.members)))] for group in groups
                )
            )
            if truth.signal_form == "sentinels"
            else ()
        )
        if any(
            sentinel not in group.members
            for sentinel, group in zip(sentinels, groups, strict=False)
        ):
            raise ValueError("every correlated sentinel must belong to its declared group")
        required = (
            sentinels
            if truth.signal_form == "sentinels"
            else tuple(dict.fromkeys(feature for group in groups for feature in group.members))
        )
        standardized = _completed_standardized(population, required_features=required)
        positions = {feature: index for index, feature in enumerate(required)}
        weights = _resolve_weights(truth.weights, len(groups), seed)
        if truth.signal_form == "sentinels":
            selected = np.arange(len(sentinels), dtype=np.int64)
            raw = _weighted_signal(standardized, selected, weights)
            feature_weights = tuple(
                FeatureWeight(feature, float(weight))
                for feature, weight in zip(sentinels, weights, strict=True)
            )
        else:
            group_states = np.column_stack(
                [
                    np.mean(
                        standardized[:, [positions[feature] for feature in group.members]], axis=1
                    )
                    for group in groups
                ]
            )
            raw = _weighted_signal(group_states, np.arange(len(groups), dtype=np.int64), weights)
            contributions: dict[str, float] = dict.fromkeys(required, 0.0)
            for group, weight in zip(groups, weights, strict=True):
                for feature in group.members:
                    contributions[feature] += float(weight) / len(group.members)
            feature_weights = tuple(
                FeatureWeight(feature, weight)
                for feature, weight in contributions.items()
                if weight != 0.0
            )
        signal, center, scale = _standardize_signal(raw)
        recovery_groups = tuple(
            RecoveryGroup(group.name, sentinels[index] if sentinels else None, group.members)
            for index, group in enumerate(groups)
        )
        return MaterializedTruth(
            kind="correlated",
            signal=signal,
            feature_universe=population.feature_ids,
            direct_features=sentinels,
            admissible_groups=recovery_groups,
            weights=feature_weights,
            center=center,
            scale=scale,
            description=f"Correlated {truth.signal_form} truth over {len(groups)} groups",
        )

    if isinstance(truth, ModuleTruth):
        if feature_sets is None:
            raise ValueError("ModuleTruth requires FeatureSets")
        feature_set = feature_sets.get(truth.set_name)
        standardized = _completed_standardized(population, required_features=feature_set.members)
        selected = np.arange(len(feature_set.members), dtype=np.int64)
        weights = _resolve_weights(truth.weights, len(feature_set.members), seed)
        if len(weights) != len(feature_set.members):
            raise ValueError("module weights require one value per set member")
        raw = _weighted_signal(standardized, selected, weights)
        signal, center, scale = _standardize_signal(raw)
        return MaterializedTruth(
            kind="module",
            signal=signal,
            feature_universe=population.feature_ids,
            weights=tuple(
                FeatureWeight(feature, float(weight))
                for feature, weight in zip(feature_set.members, weights, strict=True)
            ),
            center=center,
            scale=scale,
            description=f"Weighted module truth: {feature_set.name}",
        )

    if isinstance(truth, InteractionTruth):
        standardized = _completed_standardized(population, required_features=truth.features)
        left = standardized[:, 0]
        right = standardized[:, 1]
        if truth.operation == "product":
            raw = left * right
        else:
            raw = ((left > truth.threshold) & (right > truth.threshold)).astype(float)
        signal, center, scale = _standardize_signal(raw)
        return MaterializedTruth(
            kind="interaction",
            signal=signal,
            feature_universe=population.feature_ids,
            direct_features=truth.features,
            center=center,
            scale=scale,
            description=f"Pairwise {truth.operation} interaction",
        )

    if isinstance(truth, CustomTruth):
        return _materialize_custom(truth, population, seed)
    raise TypeError(f"unsupported truth specification: {type(truth).__name__}")


@dataclass(frozen=True, slots=True)
class _TruthTransform:
    """Frozen feature-to-score transform for transporting a built-in truth across periods."""

    kind: TruthKind
    required_features: tuple[str, ...]
    medians: NDArray[np.float64]
    column_references: NDArray[np.float64]
    column_peaks: NDArray[np.float64]
    column_offsets: NDArray[np.float64]
    column_scales: NDArray[np.float64]
    weights: NDArray[np.float64]
    group_member_indices: tuple[tuple[int, ...], ...]
    interaction_operation: Literal["product", "threshold"] | None
    interaction_threshold: float
    center: float
    scale: float
    direct_features: tuple[str, ...]
    admissible_groups: tuple[RecoveryGroup, ...]
    feature_weights: tuple[FeatureWeight, ...]
    description: str


def _freeze_truth_spec(
    truth: TruthSpec,
    population: Population,
    *,
    seed: int,
    feature_sets: FeatureSets | None,
) -> TruthSpec:
    """Resolve automatic feature and weight draws once so later periods share the same truth."""
    if isinstance(truth, SparseTruth) and (
        truth.count is not None or isinstance(truth.weights, SampledWeights)
    ):
        materialized = materialize_truth(truth, population, seed=seed, feature_sets=feature_sets)
        return SparseTruth(
            features=materialized.direct_features,
            weights=tuple(item.weight for item in materialized.weights),
            max_absolute_correlation=truth.max_absolute_correlation,
        )
    if isinstance(truth, CorrelatedTruth) and (
        (truth.signal_form == "sentinels" and not truth.sentinels)
        or isinstance(truth.weights, SampledWeights)
    ):
        materialized = materialize_truth(truth, population, seed=seed, feature_sets=feature_sets)
        resolved_weights = _resolve_weights(truth.weights, len(truth.group_names), seed)
        return CorrelatedTruth(
            truth.group_names,
            materialized.direct_features if truth.signal_form == "sentinels" else (),
            weights=tuple(float(value) for value in resolved_weights),
            signal_form=truth.signal_form,
        )
    if isinstance(truth, ModuleTruth) and isinstance(truth.weights, SampledWeights):
        materialized = materialize_truth(truth, population, seed=seed, feature_sets=feature_sets)
        return ModuleTruth(
            truth.set_name,
            weights=tuple(item.weight for item in materialized.weights),
        )
    return truth


def _materialize_with_transform(
    truth: TruthSpec,
    population: Population,
    *,
    seed: int,
    feature_sets: FeatureSets | None = None,
) -> tuple[MaterializedTruth, _TruthTransform | None]:
    """Materialise `truth` and return a frozen transform for built-in specifications."""
    materialized = materialize_truth(truth, population, seed=seed, feature_sets=feature_sets)
    if isinstance(truth, CustomTruth):
        return materialized, None
    if isinstance(truth, NullTruth):
        empty = np.empty(0, dtype=np.float64)
        return materialized, _TruthTransform(
            kind="null",
            required_features=(),
            medians=empty,
            column_references=empty,
            column_peaks=empty,
            column_offsets=empty,
            column_scales=empty,
            weights=empty,
            group_member_indices=(),
            interaction_operation=None,
            interaction_threshold=0.0,
            center=0.0,
            scale=0.0,
            direct_features=(),
            admissible_groups=(),
            feature_weights=(),
            description=materialized.description,
        )
    if isinstance(truth, SparseTruth):
        required = materialized.direct_features
        _, medians, references, peaks, offsets, scales = _completed_standardized_stats(
            population, required_features=required
        )
        weights = np.asarray([item.weight for item in materialized.weights], dtype=np.float64)
        return materialized, _TruthTransform(
            kind="sparse",
            required_features=required,
            medians=medians,
            column_references=references,
            column_peaks=peaks,
            column_offsets=offsets,
            column_scales=scales,
            weights=weights,
            group_member_indices=(),
            interaction_operation=None,
            interaction_threshold=0.0,
            center=materialized.center,
            scale=materialized.scale,
            direct_features=materialized.direct_features,
            admissible_groups=(),
            feature_weights=materialized.weights,
            description=materialized.description,
        )
    if isinstance(truth, CorrelatedTruth):
        if feature_sets is None:
            raise ValueError("CorrelatedTruth requires FeatureSets")
        groups = tuple(feature_sets.get(name) for name in truth.group_names)
        if truth.signal_form == "sentinels":
            required = materialized.direct_features
            _, medians, references, peaks, offsets, scales = _completed_standardized_stats(
                population, required_features=required
            )
            weights = np.asarray([item.weight for item in materialized.weights], dtype=np.float64)
            member_indices: tuple[tuple[int, ...], ...] = ()
        else:
            required = tuple(
                dict.fromkeys(feature for group in groups for feature in group.members)
            )
            _, medians, references, peaks, offsets, scales = _completed_standardized_stats(
                population, required_features=required
            )
            positions = {feature: index for index, feature in enumerate(required)}
            member_indices = tuple(
                tuple(positions[feature] for feature in group.members) for group in groups
            )
            weights = _resolve_weights(truth.weights, len(groups), seed)
        return materialized, _TruthTransform(
            kind="correlated",
            required_features=required,
            medians=medians,
            column_references=references,
            column_peaks=peaks,
            column_offsets=offsets,
            column_scales=scales,
            weights=weights,
            group_member_indices=member_indices,
            interaction_operation=None,
            interaction_threshold=0.0,
            center=materialized.center,
            scale=materialized.scale,
            direct_features=materialized.direct_features,
            admissible_groups=materialized.admissible_groups,
            feature_weights=materialized.weights,
            description=materialized.description,
        )
    if isinstance(truth, ModuleTruth):
        required = tuple(item.feature for item in materialized.weights)
        _, medians, references, peaks, offsets, scales = _completed_standardized_stats(
            population, required_features=required
        )
        weights = np.asarray([item.weight for item in materialized.weights], dtype=np.float64)
        return materialized, _TruthTransform(
            kind="module",
            required_features=required,
            medians=medians,
            column_references=references,
            column_peaks=peaks,
            column_offsets=offsets,
            column_scales=scales,
            weights=weights,
            group_member_indices=(),
            interaction_operation=None,
            interaction_threshold=0.0,
            center=materialized.center,
            scale=materialized.scale,
            direct_features=(),
            admissible_groups=(),
            feature_weights=materialized.weights,
            description=materialized.description,
        )
    if isinstance(truth, InteractionTruth):
        required = truth.features
        _, medians, references, peaks, offsets, scales = _completed_standardized_stats(
            population, required_features=required
        )
        return materialized, _TruthTransform(
            kind="interaction",
            required_features=required,
            medians=medians,
            column_references=references,
            column_peaks=peaks,
            column_offsets=offsets,
            column_scales=scales,
            weights=np.empty(0, dtype=np.float64),
            group_member_indices=(),
            interaction_operation=truth.operation,
            interaction_threshold=truth.threshold,
            center=materialized.center,
            scale=materialized.scale,
            direct_features=materialized.direct_features,
            admissible_groups=(),
            feature_weights=(),
            description=materialized.description,
        )
    raise TypeError(f"unsupported truth specification: {type(truth).__name__}")


def _apply_truth_transform(transform: _TruthTransform, population: Population) -> MaterializedTruth:
    """Apply a frozen feature-to-score transform to another population without refitting."""
    if transform.kind == "null":
        return MaterializedTruth(
            kind="null",
            signal=np.zeros(population.sample_count, dtype=np.float64),
            feature_universe=population.feature_ids,
            center=0.0,
            scale=0.0,
            description=transform.description,
        )
    columns = _indices(population, transform.required_features)
    matrix = np.array(population.X[:, columns], copy=True)
    missing_rows, missing_columns = np.where(np.isnan(matrix))
    matrix[missing_rows, missing_columns] = transform.medians[missing_columns]
    standardized = np.empty_like(matrix, dtype=np.float64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for index in range(matrix.shape[1]):
            ref = float(transform.column_references[index])
            peak = float(transform.column_peaks[index])
            offset = float(transform.column_offsets[index])
            scale = float(transform.column_scales[index])
            col = matrix[:, index]
            if ref == 0.0 and peak == 1.0:
                standardized[:, index] = (col - offset) / scale
            else:
                standardized[:, index] = (((col - ref) / peak) - offset) / scale
        if transform.kind == "interaction":
            left = standardized[:, 0]
            right = standardized[:, 1]
            if transform.interaction_operation == "product":
                raw = left * right
            else:
                raw = (
                    (left > transform.interaction_threshold)
                    & (right > transform.interaction_threshold)
                ).astype(float)
        elif transform.kind == "correlated" and transform.group_member_indices:
            group_states = np.column_stack(
                [
                    np.mean(standardized[:, list(members)], axis=1)
                    for members in transform.group_member_indices
                ]
            )
            raw = np.asarray(group_states @ transform.weights, dtype=np.float64)
        else:
            raw = np.asarray(standardized @ transform.weights, dtype=np.float64)
        signal = np.asarray((raw - transform.center) / transform.scale, dtype=np.float64)
    return MaterializedTruth(
        kind=transform.kind,
        signal=signal,
        feature_universe=population.feature_ids,
        direct_features=transform.direct_features,
        admissible_groups=transform.admissible_groups,
        weights=transform.feature_weights,
        center=transform.center,
        scale=transform.scale,
        description=transform.description,
    )
