# Outcome laws over time

A clinical or observational population rarely stays stationary. Over time, the overall event rate
can move, the link between features and the outcome can weaken or shift to different features, and
the mix of patients arriving in each period can change. `calibrate_temporal_population` fixes each
period's law once on that period's patients so you know every patient's true chance in their period
and each period's calibration, and can draw repeated studies with `draw_temporal_plasmode`.

## Periods and drift mechanisms

Every patient in the `Population` has a period label (`periods`), either supplied directly or
binned from numeric timestamps with `assign_periods(times, boundaries, labels)` using half-open
intervals `[b_k, b_{k+1})` and a closed final interval `[b_{K-1}, b_K]`. Pass one `PeriodSpec` per
period in chronological order:

- **Moving overall rate or weakening effect:** pass a new `outcome` (any PyPlasmode outcome family;
  all periods in one temporal law share the same family). That period is calibrated once on its
  own patients so its targets hold exactly on that period's rows.
- **Shifting generating features:** also pass a period-specific `truth` on `PeriodSpec`. Periods
  that leave `truth=None` share the baseline `truth`, with any automatic feature choice or
  `SampledWeights` frozen once on the first period.
- **Changing patient mix (pure covariate shift):** omit `outcome` (and `truth`) in a later
  `PeriodSpec`. PyPlasmode then carries forward the previous period's frozen feature imputation,
  standardisation and calibrated conditional parameters unchanged onto the new period's rows.
  Identical feature vectors keep identical conditional risk across periods, while the period's
  marginal rate moves purely with the patient mix.

When you have one static feature table and only the patient mix changes over time under a fixed
conditional law, calibrate once with `calibrate_population` and call `draw_plasmode(..., weights=...)`
for each period's case-mix weights ([Fixed laws for repeated
studies](methods.md#fixed-laws-for-repeated-studies)). Use `calibrate_temporal_population` when
patients already carry period labels.

```python
import numpy as np
import pyplasmode as ppm

rng = np.random.default_rng(11)
x_2023 = rng.normal(size=(2_000, 4))
x_2024 = rng.normal(size=(2_000, 4))
x_2024[:, 0] += 0.8  # sicker patient mix in 2024
x_2025 = rng.normal(size=(2_000, 4))
population = ppm.Population(np.vstack((x_2023, x_2024, x_2025)), ("A", "B", "C", "D"))

times = np.concatenate(
    (
        rng.uniform(0.0, 365.0, size=2_000),
        rng.uniform(365.0, 730.0, size=2_000),
        rng.uniform(730.0, 1095.0, size=2_000),
    )
)
periods = ppm.assign_periods(
    times, boundaries=(0.0, 365.0, 730.0, 1095.0), labels=("2023", "2024", "2025")
)

temporal = ppm.calibrate_temporal_population(
    population,
    periods=periods,
    truth=ppm.SparseTruth(features=("A", "B")),
    period_specs=(
        ppm.PeriodSpec("2023", outcome=ppm.BinaryOutcome(probability=0.15, odds_ratio=2.5)),
        ppm.PeriodSpec("2024"),  # pure covariate shift: 2023 law transported onto 2024 rows
        ppm.PeriodSpec(
            "2025",
            outcome=ppm.BinaryOutcome(probability=0.22, odds_ratio=1.5),
            truth=ppm.SparseTruth(features=("C", "D")),
        ),
    ),
    seed=0,
)

for name in temporal.period_names:
    item = temporal.period(name)
    rate = float(temporal.probabilities[item.row_indices].mean())
    print(name, round(rate, 3), round(float(item.calibration["odds_ratio"]), 2), item.transported)
# 2023 0.15 2.5 False
# 2024 0.214 2.5 True
# 2025 0.22 1.5 False

study = ppm.draw_temporal_plasmode(
    temporal, sample_sizes={"2023": 500, "2024": 500, "2025": 500}, seed=1
)
print(study.X.shape, round(float(study.outcome.values.mean()), 3))
# (1500, 4) 0.184
```

In 2023, the law calibrates to a 15% event probability and an odds ratio of 2.5 on A and B. In
2024, `outcome=None` transports the exact 2023 conditional model onto the shifted patient mix,
raising the marginal event rate to 21.4% while keeping the same odds ratio and intercept. In 2025,
a new `PeriodSpec` shifts the generating features to C and D, weakens the odds ratio to 1.5 and
calibrates the rate to 22%. Every patient's true event probability in their period is read from
`temporal.probabilities`, and each period's fixed parameters are in
`temporal.period_calibrations`.

## Restrictions

- **First period must specify an outcome.** Only subsequent periods may omit `outcome` to
  transport the previous period's conditional law.
- **No transport across a changed signal or a `CustomTruth`.** Providing a period-specific `truth`
  requires a period-specific `outcome`, and transporting `outcome=None` requires a built-in signal
  structure so the feature imputation and standardisation can be carried forward.
- **One outcome family across periods.** All periods must use the same outcome class (for example,
  all `BinaryOutcome`), ordinal periods must share identical `categories`, and transporting a
  `CountOutcome` requires a scalar `exposure`.
- **Pooled survival AUC requires a common horizon.** When drawn rows come from survival periods
  with different `auc_horizon` values, `study.outcome.calibration.oracle_auc` is `None` (with
  `pooled_oracle_auc_reason` explaining why) rather than pooling probabilities of different event
  horizons.
- **Transported Gaussian variance explained.** A transported continuous period reports its own
  period `variance_explained` alongside `source_variance_explained` from the originating period.
