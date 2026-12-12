"""Verify that existing generation and truth outputs are bit-for-bit unchanged."""

import hashlib

import numpy as np
import pytest

import pyplasmode as ppm

pytestmark = pytest.mark.unit


def _digest(*arrays: np.ndarray) -> str:
    hasher = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        hasher.update(str(contiguous.dtype).encode())
        hasher.update(str(contiguous.shape).encode())
        hasher.update(contiguous.tobytes())
    return hasher.hexdigest()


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
    ("spec", "expected_digest"),
    [
        (
            ppm.BinaryOutcome(0.2, odds_ratio=2.2),
            "5b8feb161acfb159e55ccfe078281a86585ee3eaf3c3eccf46a139c1e7ef1186",
        ),
        (
            ppm.BinaryOutcome(0.15, risk_ratio=1.25),
            "bab58e7f1574dba74a80fb3d6c1f51facd5165deb8ab5af07ca9fcdcd41ebb01",
        ),
        (
            ppm.BinaryOutcome(0.3, risk_difference=0.04),
            "97037c0273adc536573d1f0f218a7c2eb82ad4698d5d90151e1a3b75ecd40a40",
        ),
        (
            ppm.BinaryOutcome(0.2, target_auc=0.75),
            "65485b0226a00260888996dcd8ee3707260959adc62c6e7cdb745e8d29be3097",
        ),
        (
            ppm.ContinuousOutcome(50.0, 10.0, effect=4.0),
            "0aa081a0647f7e0c64de368223a72652eea17c81e6a488103e8ce3a93ee8d389",
        ),
        (
            ppm.ContinuousOutcome(50.0, 10.0, variance_explained=0.25),
            "19f563ce793be1313815514d6a27ed5b5fe7a11889b245426d2d4798e21197b5",
        ),
        (
            ppm.CountOutcome(2.5, rate_ratio=1.4, variance_to_mean=1.0),
            "5971be409e6c8dda966e2005736623103423c957e644727dca6c8b30cd2b8f31",
        ),
        (
            ppm.CountOutcome(2.5, rate_ratio=1.4, variance_to_mean=2.0),
            "213d20aca229511b1ba7d152dffd9acd150fde366b6f4713fc9ae36f338b550a",
        ),
        (
            ppm.OrdinalOutcome(("low", "mid", "high"), (0.25, 0.5, 0.25), 1.8),
            "6e02fe764604de5b6470aa1f99f48ed51d213db53a2fe6c768c6aee8ee8a1c66",
        ),
        (
            ppm.TimeToEventOutcome(
                {ppm.years(5): 0.1, ppm.years(10): 0.25},
                hazard_ratio=1.7,
                censoring_risks={ppm.years(5): 0.05, ppm.years(10): 0.1},
            ),
            "4e18155a959d9bbdcdb0472cc6d6c4e6524de29095881fa8e37e7d5be140ec93",
        ),
        (
            ppm.TimeToEventOutcome(
                {ppm.years(5): 0.1, ppm.years(10): 0.25},
                target_auc=0.72,
                censoring_risks={ppm.years(5): 0.05, ppm.years(10): 0.1},
            ),
            "580925cf4133a51b5d0412a868d893bf9f28919b9a98ed68c99535f194061fce",
        ),
    ],
)
def test_generate_is_bit_for_bit_unchanged(spec: ppm.OutcomeSpec, expected_digest: str) -> None:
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
    assert _digest(*arrays) == expected_digest


def test_generate_partitioned_is_bit_for_bit_unchanged() -> None:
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
    actual = _digest(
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
    assert actual == "ee7c58f2766ce29e93436a36ed36acbdc4930fb677165c14180aabe14f461480"
    assert result.training.truth.direct_features == ("c", "e")


@pytest.mark.parametrize(
    ("truth", "expected_digest"),
    [
        (ppm.NullTruth(), "5e8050cba01d155b6b1c345dfc4351e12e9c8dc9ae9f6725354e04d40a0fa9bf"),
        (
            ppm.CorrelatedTruth(("g1", "g2"), weights=ppm.SampledWeights()),
            "9cd46ce613ea7e19f0b96c2ad11c48fbaf14f5eb66ab33edbeaed1c400d6d971",
        ),
        (
            ppm.CorrelatedTruth(("g1", "g2"), signal_form="group_means"),
            "866074fab605b42a8a4d2547f40e14d38e5852bc516c651500c666801cd2c6a1",
        ),
        (
            ppm.ModuleTruth("mod", weights=(2.0, -1.0, 0.5)),
            "5c7677c6e24038204d365280627a91676e01dbd66077cbab8bc7be34631d6038",
        ),
        (
            ppm.InteractionTruth(("a", "b"), operation="product"),
            "5779a6ae722b6a0a395020026e13a443d7d8bdaeb4560a3b44aa45f8df91a34e",
        ),
        (
            ppm.InteractionTruth(("a", "b"), operation="threshold", threshold=0.2),
            "040af25ccf7678c4c38145e4eec6a104ee6c302d12669e7a6a2f05c9b0fc023e",
        ),
    ],
)
def test_materialize_truth_is_bit_for_bit_unchanged(
    truth: ppm.TruthSpec, expected_digest: str
) -> None:
    population, feature_sets = _baseline_population()
    materialized = ppm.materialize_truth(truth, population, seed=31, feature_sets=feature_sets)
    assert _digest(materialized.signal) == expected_digest
