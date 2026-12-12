"""Truth materialisation and recovery-semantics contracts."""

import numpy as np
import pytest

from pyplasmode import (
    CorrelatedTruth,
    CustomSignal,
    CustomTruth,
    FeatureSet,
    FeatureSets,
    InteractionTruth,
    ModuleTruth,
    NullTruth,
    Population,
    SampledWeights,
    SparseTruth,
    materialize_truth,
)


def _population() -> Population:
    rng = np.random.default_rng(4)
    X = rng.normal(size=(200, 6))
    X[0, 0] = np.nan
    return Population(X, tuple("abcdef"))


@pytest.mark.unit
def test_truth_forms_keep_exact_group_and_weighted_targets_distinct() -> None:
    population = _population()
    structures = FeatureSets(
        (
            FeatureSet("g1", ("a", "b")),
            FeatureSet("g2", ("c", "d")),
            FeatureSet("module", ("a", "c", "e")),
        )
    )

    null = materialize_truth(NullTruth(), population, seed=1)
    sparse = materialize_truth(SparseTruth(features=("a", "c")), population, seed=1)
    correlated = materialize_truth(
        CorrelatedTruth(group_names=("g1", "g2"), sentinels=("a", "c")),
        population,
        feature_sets=structures,
        seed=1,
    )
    module = materialize_truth(
        ModuleTruth("module", weights=(1.0, 2.0, 1.0)),
        population,
        feature_sets=structures,
        seed=1,
    )

    assert np.all(null.signal == 0.0)
    assert sparse.direct_features == ("a", "c")
    assert correlated.direct_features == ("a", "c")
    assert correlated.admissible_groups[0].features == ("a", "b")
    assert module.direct_features == ()
    assert tuple(item.feature for item in module.weights) == ("a", "c", "e")
    assert np.isclose(np.mean(module.signal), 0.0, atol=1e-12)
    assert np.isclose(np.std(module.signal), 1.0, atol=1e-12)


@pytest.mark.unit
def test_sparse_count_and_interaction_are_seeded_and_nonconstant() -> None:
    population = _population()
    first = materialize_truth(SparseTruth(count=3), population, seed=91)
    second = materialize_truth(SparseTruth(count=3), population, seed=91)
    interaction = materialize_truth(
        InteractionTruth(("a", "b"), operation="product"), population, seed=2
    )

    assert first.direct_features == second.direct_features
    np.testing.assert_allclose(first.signal, second.signal)
    assert np.std(interaction.signal) > 0.0


@pytest.mark.unit
def test_irrelevant_entirely_missing_feature_does_not_block_truth() -> None:
    """A role-local unavailable non-signal feature is constant and ineligible."""
    population = _population()
    values = np.array(population.X, copy=True)
    values[:, -1] = np.nan
    population = Population(values, population.feature_ids)

    explicit = materialize_truth(SparseTruth(features=("a", "c")), population, seed=3)
    selected = materialize_truth(SparseTruth(count=3), population, seed=3)

    assert np.isfinite(explicit.signal).all()
    assert "f" not in selected.direct_features


@pytest.mark.unit
def test_entirely_missing_truth_feature_fails_loudly() -> None:
    """An explicitly required signal cannot be synthesized from absent values."""
    population = _population()
    values = np.array(population.X, copy=True)
    values[:, -1] = np.nan
    population = Population(values, population.feature_ids)

    with pytest.raises(ValueError, match="truth features are entirely missing: \\('f',\\)"):
        materialize_truth(SparseTruth(features=("f",)), population, seed=3)


@pytest.mark.unit
def test_custom_truth_checks_determinism_shape_and_input_mutation() -> None:
    population = _population()

    def valid(
        X: np.ndarray, feature_ids: tuple[str, ...], rng: np.random.Generator
    ) -> CustomSignal:
        first = np.where(np.isnan(X[:, 0]), np.nanmedian(X[:, 0]), X[:, 0])
        return CustomSignal(
            signal=first + rng.normal(scale=0.01, size=X.shape[0]),
            direct_features=(feature_ids[0],),
            description="first feature plus seeded perturbation",
        )

    materialized = materialize_truth(CustomTruth(valid), population, seed=17)
    assert materialized.direct_features == ("a",)

    def invalid(
        X: np.ndarray, feature_ids: tuple[str, ...], rng: np.random.Generator
    ) -> CustomSignal:
        del feature_ids, rng
        return CustomSignal(signal=np.ones(X.shape[0] - 1), description="wrong length")

    with pytest.raises(ValueError, match="shape"):
        materialize_truth(CustomTruth(invalid), population, seed=17)


def _weights(truth) -> tuple[float, ...]:
    return tuple(item.weight for item in truth.weights)


@pytest.mark.unit
def test_sampled_weights_are_seeded_bounded_and_leave_feature_choice_unchanged() -> None:
    population = _population()
    spec = SparseTruth(count=3, weights=SampledWeights(low=0.5, high=2.0))

    first = materialize_truth(spec, population, seed=7)
    again = materialize_truth(spec, population, seed=7)
    other = materialize_truth(spec, population, seed=8)
    unweighted = materialize_truth(SparseTruth(count=3), population, seed=7)

    assert _weights(first) == _weights(again)
    assert _weights(first) != _weights(other)
    assert all(0.5 <= weight <= 2.0 for weight in _weights(first))
    assert first.direct_features == unweighted.direct_features
    assert _weights(unweighted) == (1.0, 1.0, 1.0)
    assert not np.allclose(first.signal, unweighted.signal)


@pytest.mark.unit
def test_sampled_weights_apply_to_every_weighted_signal_structure() -> None:
    population = _population()
    structures = FeatureSets(
        (
            FeatureSet("g1", ("a", "b")),
            FeatureSet("g2", ("c", "d")),
            FeatureSet("module", ("a", "c", "e")),
        )
    )
    signed = SampledWeights(low=1.0, high=1.0, signs="random")

    explicit = materialize_truth(
        SparseTruth(features=("a", "c", "e", "f"), weights=signed), population, seed=2
    )
    sentinels = materialize_truth(
        CorrelatedTruth(("g1", "g2"), sentinels=("a", "c"), weights=SampledWeights()),
        population,
        feature_sets=structures,
        seed=2,
    )
    group_means = materialize_truth(
        CorrelatedTruth(("g1", "g2"), weights=SampledWeights(), signal_form="group_means"),
        population,
        feature_sets=structures,
        seed=2,
    )
    module = materialize_truth(
        ModuleTruth("module", weights=SampledWeights(low=0.5, high=2.0)),
        population,
        feature_sets=structures,
        seed=2,
    )

    assert set(_weights(explicit)) <= {-1.0, 1.0}
    assert all(0.5 <= weight <= 1.5 for weight in _weights(sentinels))
    assert len(_weights(sentinels)) == 2
    # Each group's drawn weight is shared equally between its two members.
    shares = {item.feature: item.weight for item in group_means.weights}
    assert shares["a"] == shares["b"] and shares["c"] == shares["d"]
    assert _weights(sentinels) == (2 * shares["a"], 2 * shares["c"])
    assert tuple(item.feature for item in module.weights) == ("a", "c", "e")
    assert len(set(_weights(module))) == 3
    for truth in (explicit, sentinels, group_means, module):
        assert np.isclose(np.std(truth.signal), 1.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "arguments",
    [
        {"low": 0.0},
        {"low": -1.0},
        {"low": 2.0, "high": 1.0},
        {"high": np.inf},
        {"low": np.nan},
        {"signs": "negative"},
    ],
)
def test_sampled_weights_reject_bounds_that_could_give_a_zero_or_undefined_weight(
    arguments,
) -> None:
    with pytest.raises(ValueError, match="sampled weight"):
        SampledWeights(**arguments)


@pytest.mark.unit
def test_ill_conditioned_feature_interaction_and_weights_are_refused_with_guidance() -> None:
    import pyplasmode as ppm

    # 1-ULP feature column names the offending column and tells the caller how to fix it.
    u = float(np.nextafter(1.0, 2.0))
    pop_ulp = Population(np.array([[1.0, -1.0], [1.0, 1.0], [u, -1.0], [u, 1.0]]), ("a", "b"))
    with pytest.raises(ValueError, match=r"feature 'a'.*Subtract a reference") as error:
        materialize_truth(SparseTruth(features=("a", "b")), pop_ulp, seed=0)
    assert "start date" not in str(error.value)

    # Constant-up-to-roundoff product interactions (non-zero and zero-support) are refused.
    X_const_prod = np.array([[-1.0, 0.3], [1.0, 0.7], [-1.0, 0.3], [1.0, 0.7]])
    with pytest.raises(ValueError, match=r"Period 'A'.*product is constant up to rounding"):
        ppm.calibrate_temporal_population(
            Population(X_const_prod, ("a", "b")),
            periods=("A", "A", "B", "B"),
            truth=InteractionTruth(("a", "b"), operation="product"),
            period_specs=(
                ppm.PeriodSpec("A", outcome=ppm.BinaryOutcome(probability=0.5, odds_ratio=3.0)),
                ppm.PeriodSpec("B"),
            ),
            seed=0,
        )
    X_zero_prod = np.array(
        [[0.1, 0.0], [0.2, 0.0], [-0.1, 0.0], [-0.2, 0.0], [0.0, 1.0], [0.0, -1.0]]
    )
    with pytest.raises(ValueError, match=r"interaction signal.*features never occur together"):
        materialize_truth(
            InteractionTruth(("a", "b"), operation="product"),
            Population(X_zero_prod, ("a", "b")),
            seed=0,
        )
    with pytest.raises(ValueError, match=r"Period 'A'.*features never occur together"):
        ppm.calibrate_temporal_population(
            Population(np.vstack((X_zero_prod, X_zero_prod)), ("a", "b")),
            periods=("A",) * 6 + ("B",) * 6,
            truth=InteractionTruth(("a", "b"), operation="product"),
            period_specs=(
                ppm.PeriodSpec("A", outcome=ppm.BinaryOutcome(probability=0.5, odds_ratio=3.0)),
                ppm.PeriodSpec("B"),
            ),
            seed=0,
        )

    # Exact threshold ties (within float64 roundoff) count as equal, so not above.
    X_tie = np.array([[0.2, 0.2], [0.5, 0.5]])
    with pytest.raises(ValueError, match="No row has both features above the cutoff"):
        materialize_truth(
            InteractionTruth(("a", "b"), operation="threshold", threshold=1.0),
            Population(X_tie, ("a", "b")),
            seed=0,
        )
    X_tie_nonconst = np.array([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]])
    tie_temp = ppm.calibrate_temporal_population(
        Population(np.vstack((X_tie_nonconst, X_tie_nonconst)), ("a", "b")),
        periods=("A",) * 3 + ("B",) * 3,
        truth=InteractionTruth(("a", "b"), operation="threshold", threshold=0.0),
        period_specs=(
            ppm.PeriodSpec("A", outcome=ppm.BinaryOutcome(probability=0.5, odds_ratio=3.0)),
            ppm.PeriodSpec("B"),
        ),
        seed=0,
    )
    assert tie_temp.probabilities[0] == pytest.approx(tie_temp.probabilities[1])
    assert tie_temp.probabilities[2] > tie_temp.probabilities[1]
    np.testing.assert_array_equal(tie_temp.probabilities[:3], tie_temp.probabilities[3:])

    # Epoch timestamps 1 ms apart refuse with guidance to subtract a start date first.
    ts = np.array([[1_700_000_000.0], [1_700_000_000.001]])
    with pytest.raises(ValueError, match="subtract a start date first"):
        materialize_truth(SparseTruth(features=("t",)), Population(ts, ("t",)), seed=0)
    shifted_ts = ppm.calibrate_population(
        Population(ts - 1_700_000_000.0, ("t",)),
        truth=SparseTruth(features=("t",)),
        outcome=ppm.BinaryOutcome(probability=0.5, odds_ratio=3.0),
        seed=0,
    )
    np.testing.assert_allclose(shifted_ts.outcome_law.probabilities, [0.25, 0.75], atol=1e-12)

    # Non-constant product interaction gives identical risks on identical periods.
    X_var_prod = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    temp = ppm.calibrate_temporal_population(
        Population(np.vstack((X_var_prod, X_var_prod)), ("a", "b")),
        periods=("A",) * 4 + ("B",) * 4,
        truth=InteractionTruth(("a", "b"), operation="product"),
        period_specs=(
            ppm.PeriodSpec("A", outcome=ppm.BinaryOutcome(probability=0.5, odds_ratio=3.0)),
            ppm.PeriodSpec("B"),
        ),
        seed=0,
    )
    np.testing.assert_array_equal(temp.probabilities[:4], temp.probabilities[4:])

    # Subnormal weight 5e-324 is refused instead of collapsing middle rows; normal scaling matches.
    pop_seq = Population(np.array([[0.0], [1.0], [2.0], [3.0]]), ("x",))
    with pytest.raises(ValueError, match=r"truth signal.*use larger weights") as error:
        materialize_truth(SparseTruth(features=("x",), weights=(5e-324,)), pop_seq, seed=0)
    assert "start date" not in str(error.value)
    base = materialize_truth(SparseTruth(features=("x",), weights=(1.0,)), pop_seq, seed=0)
    for factor in (1e-100, 1e-6, 1e6, 1e100):
        scaled = materialize_truth(SparseTruth(features=("x",), weights=(factor,)), pop_seq, seed=0)
        np.testing.assert_allclose(scaled.signal, base.signal, atol=1e-14)

    # Collinear weighted cancellation is refused rather than amplifying float64 roundoff.
    pop_col = Population(np.array([[0.3, 10.3], [0.7, 10.7]]), ("a", "b"))
    with pytest.raises(ValueError, match=r"truth signal.*cancel"):
        materialize_truth(SparseTruth(features=("a", "b"), weights=(2.0, -2.0)), pop_col, seed=0)


@pytest.mark.unit
def test_ordinary_clinical_scales_pass_direct_and_temporal_calibration() -> None:
    import pyplasmode as ppm

    rng = np.random.default_rng(7)
    clinical = {
        "epoch_days_rare_step": np.array([20000.0] * 9999 + [20001.0]),
        "epoch_days_ordinary": 20000.0 + rng.integers(-1000, 1000, size=500).astype(float),
        "creatinine_mgdl": rng.uniform(0.6, 2.0, size=500),
        "creatinine_umol": rng.uniform(53.0, 177.0, size=500),
        "flag_1_in_10k": np.array([1.0] + [0.0] * 9999),
        "income": rng.lognormal(10.5, 0.7, size=500),
    }
    for name, column in clinical.items():
        binary_law = ppm.calibrate_outcome(ppm.BinaryOutcome(0.5, odds_ratio=3.0), column)
        continuous_law = ppm.calibrate_outcome(
            ppm.ContinuousOutcome(0.0, 15.0, effect=10.0), column
        )
        assert float(binary_law.probabilities.mean()) == pytest.approx(0.5, abs=1e-10)
        assert float(continuous_law.means.mean()) == pytest.approx(0.0, abs=1e-10)

        n = column.size
        pop = Population(np.vstack((column[:, None], column[:, None])), (name,))
        temporal = ppm.calibrate_temporal_population(
            pop,
            periods=("A",) * n + ("B",) * n,
            truth=SparseTruth(features=(name,)),
            period_specs=(
                ppm.PeriodSpec("A", outcome=ppm.BinaryOutcome(0.5, odds_ratio=3.0)),
                ppm.PeriodSpec("B"),
            ),
            seed=0,
        )
        np.testing.assert_array_equal(temporal.probabilities[:n], temporal.probabilities[n:])
