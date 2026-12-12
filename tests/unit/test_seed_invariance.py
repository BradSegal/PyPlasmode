"""Check that existing calls still give the results that 1.2.1 gave for the same seed.

Sampled rows, events and codes must match exactly. For decimals, a weighted sum must
match to nine significant figures, because their last bits depend on the processor.
"""

import hashlib

import numpy as np
import pytest

import pyplasmode as ppm

pytestmark = pytest.mark.unit


def _fingerprint(*arrays: np.ndarray) -> tuple[str, float]:
    """Return a hash of what must match exactly and a weighted sum of the decimals."""
    exact = hashlib.sha256()
    total = 0.0
    for position, array in enumerate(arrays, 1):
        exact.update(f"{array.dtype.kind}{array.shape}".encode())
        if array.dtype.kind == "f":
            finite = np.isfinite(array)
            exact.update(finite.tobytes())
            weights = np.cos(position * np.arange(array.size)).reshape(array.shape)
            total += float(np.sum(weights[finite] * array[finite]))
        else:
            exact.update(array.astype(np.int64).tobytes())
    return exact.hexdigest()[:16], total


def _assert_unchanged(actual: tuple[str, float], expected: tuple[str, float]) -> None:
    assert actual[0] == expected[0]
    assert actual[1] == pytest.approx(expected[1], rel=1e-9, abs=1e-9)


def _baseline_population() -> tuple[ppm.Population, ppm.FeatureSets]:
    rng = np.random.default_rng(12345)
    X = rng.normal(size=(400, 6))
    X[3, 0] = np.nan
    X[17, 2] = np.nan
    population = ppm.Population(X, tuple("abcdef"))
    feature_sets = ppm.FeatureSets(
        (
            ppm.FeatureSet("g1", ("a", "b")),
            ppm.FeatureSet("g2", ("c", "d")),
            ppm.FeatureSet("mod", ("a", "c", "e")),
        )
    )
    return population, feature_sets


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (
            ppm.BinaryOutcome(0.2, odds_ratio=2.2),
            ("fdf5b9528382c185", 23.630221397689073),
        ),
        (
            ppm.BinaryOutcome(0.15, risk_ratio=1.25),
            ("87a1b929ffd90b0d", 23.630221397689073),
        ),
        (
            ppm.BinaryOutcome(0.3, risk_difference=0.04),
            ("47dbdfff528bff76", 23.630221397689073),
        ),
        (
            ppm.BinaryOutcome(0.2, target_auc=0.75),
            ("40cc00ecb00ab778", 23.630221397689073),
        ),
        (
            ppm.ContinuousOutcome(50.0, 10.0, effect=4.0),
            ("ccc3f4d4d615f6c6", 160.42828078165869),
        ),
        (
            ppm.ContinuousOutcome(50.0, 10.0, variance_explained=0.25),
            ("ccc3f4d4d615f6c6", 188.32467784892168),
        ),
        (
            ppm.CountOutcome(2.5, rate_ratio=1.4, variance_to_mean=1.0),
            ("62b7e37c9c879feb", 24.8505975961114),
        ),
        (
            ppm.CountOutcome(2.5, rate_ratio=1.4, variance_to_mean=2.0),
            ("65980a7470e14656", 24.8505975961114),
        ),
        (
            ppm.OrdinalOutcome(("low", "mid", "high"), (0.25, 0.5, 0.25), 1.8),
            ("c2c5822405ee01fc", 23.630221397689073),
        ),
        (
            ppm.TimeToEventOutcome(
                {ppm.years(5): 0.1, ppm.years(10): 0.25},
                hazard_ratio=1.7,
                censoring_risks={ppm.years(5): 0.05, ppm.years(10): 0.1},
            ),
            ("4511223639f502b1", 13301.218101446233),
        ),
        (
            ppm.TimeToEventOutcome(
                {ppm.years(5): 0.1, ppm.years(10): 0.25},
                target_auc=0.72,
                censoring_risks={ppm.years(5): 0.05, ppm.years(10): 0.1},
            ),
            ("d47fad17a2b6efb0", 9592.122424613484),
        ),
    ],
)
def test_generate_is_unchanged(spec: ppm.OutcomeSpec, expected: tuple[str, float]) -> None:
    population, _ = _baseline_population()
    result = ppm.generate(
        population,
        truth=ppm.SparseTruth(features=("a", "c")),
        outcome=spec,
        sample_size=300,
        seed=77,
    )
    outcome = result.outcome
    if isinstance(outcome, ppm.SurvivalGeneratedOutcome):
        arrays: tuple[np.ndarray, ...] = (
            result.X,
            result.truth.signal,
            result.source_indices,
            outcome.time,
            outcome.event,
            outcome.latent_event_time,
            outcome.censoring_time,
        )
    elif isinstance(outcome, ppm.OrdinalGeneratedOutcome):
        arrays = (result.X, result.truth.signal, result.source_indices, outcome.codes)
    elif isinstance(outcome, ppm.CountGeneratedOutcome):
        arrays = (
            result.X,
            result.truth.signal,
            result.source_indices,
            outcome.values,
            outcome.exposure,
        )
    else:
        arrays = (result.X, result.truth.signal, result.source_indices, outcome.values)
    _assert_unchanged(_fingerprint(*arrays), expected)


def test_generate_partitioned_is_unchanged() -> None:
    population, _ = _baseline_population()
    partition = ppm.partition_population(
        population, training_fraction=0.6, validation_fraction=0.2, seed=19
    )
    result = ppm.generate_partitioned(
        partition,
        truth=ppm.SparseTruth(count=2, weights=ppm.SampledWeights(0.5, 1.5, signs="random")),
        outcome=ppm.BinaryOutcome(0.2, target_auc=0.74),
        sample_sizes=ppm.PartitionSampleSizes(180, 60, 60),
        sampling_method="without_replacement",
        seed=88,
    )
    assert isinstance(result.training.outcome, ppm.BinaryGeneratedOutcome)
    assert isinstance(result.validation.outcome, ppm.BinaryGeneratedOutcome)
    assert isinstance(result.evaluation.outcome, ppm.BinaryGeneratedOutcome)
    actual = _fingerprint(
        result.training.X,
        result.training.truth.signal,
        result.training.outcome.values,
        result.validation.X,
        result.validation.truth.signal,
        result.validation.outcome.values,
        result.evaluation.X,
        result.evaluation.truth.signal,
        result.evaluation.outcome.values,
        result.training_source_indices,
        result.validation_source_indices,
        result.evaluation_source_indices,
    )
    _assert_unchanged(actual, ("c65d6f8cc30e6308", -24.319607033532016))
    assert result.training.truth.direct_features == ("c", "e")


@pytest.mark.parametrize(
    ("truth", "expected"),
    [
        (ppm.NullTruth(), ("fdf6b63fdd4679ee", 0.0)),
        (
            ppm.CorrelatedTruth(("g1", "g2"), weights=ppm.SampledWeights()),
            ("fdf6b63fdd4679ee", -10.907819679447622),
        ),
        (
            ppm.CorrelatedTruth(("g1", "g2"), signal_form="group_means"),
            ("fdf6b63fdd4679ee", -8.185250392193868),
        ),
        (
            ppm.ModuleTruth("mod", weights=(2.0, -1.0, 0.5)),
            ("fdf6b63fdd4679ee", -2.3332837016462387),
        ),
        (
            ppm.InteractionTruth(("a", "b"), operation="product"),
            ("fdf6b63fdd4679ee", -2.0862234409183875),
        ),
        (
            ppm.InteractionTruth(("a", "b"), operation="threshold", threshold=0.2),
            ("fdf6b63fdd4679ee", 0.1858254769818437),
        ),
    ],
)
def test_materialize_truth_is_unchanged(truth: ppm.TruthSpec, expected: tuple[str, float]) -> None:
    population, feature_sets = _baseline_population()
    materialized = ppm.materialize_truth(truth, population, seed=31, feature_sets=feature_sets)
    _assert_unchanged(_fingerprint(materialized.signal), expected)
