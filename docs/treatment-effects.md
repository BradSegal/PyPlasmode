# Individual treatment effects

When patients respond differently to a treatment, evaluating an average effect alone hides who
benefits and who does not. PyPlasmode generates both potential outcomes for every patient —
`untreated` (`Y(0)`) and `treated` (`Y(1)`) — for binary (`BinaryOutcome`) and continuous
(`ContinuousOutcome`) outcomes, with a separate effect-modifier signal (`effect_truth`) alongside
the baseline risk signal (`truth`).

## Specifying average effect and heterogeneity

Pass a baseline `BinaryOutcome` or `ContinuousOutcome` (governing untreated outcomes) together with
a `TreatmentEffect`:

- **`average_effect`**: the population mean of individual treatment effects
  `mean(E[Y(1) - Y(0) | X])`, in probability units for binary outcomes (risk difference) or outcome
  units for continuous outcomes.
- **`effect_standard_deviation`**: the target population standard deviation (zero or positive) of
  the individual conditional effects `tau_i = E[Y_i(1) - Y_i(0) | X_i]`.
- **`effect_odds_ratio`** (binary only, mutually exclusive with `effect_standard_deviation`): the
  multiplier on the treatment odds ratio per standard deviation of `effect_truth`. Leaving both
  heterogeneity arguments unset gives zero spread for continuous outcomes and a constant treatment
  odds ratio (`effect_odds_ratio=1.0`) for binary outcomes.
- **`coupling`**: the explicit joint assumption linking `Y_i(0)` and `Y_i(1)` for the same patient
  ([Joint assumption linking both outcomes](#joint-assumption-linking-both-outcomes)).

`calibrate_treatment_population` materialises both `truth` and `effect_truth` (defaulting to
`NullTruth()`) and calibrates the potential-outcomes law once on the population.
`draw_treatment_plasmode` draws repeated studies from that fixed law without recalibrating. At the
score level, `calibrate_potential_outcomes` and `draw_potential_outcomes` take `signal` and
optional `effect_signal` directly.

```python
import numpy as np
import pyplasmode as ppm

population = ppm.Population(np.random.default_rng(7).normal(size=(5_000, 4)), ("A", "B", "C", "D"))

binary_law = ppm.calibrate_treatment_population(
    population,
    truth=ppm.SparseTruth(features=("A", "B")),
    effect_truth=ppm.SparseTruth(features=("C", "D")),
    outcome=ppm.BinaryOutcome(probability=0.20, odds_ratio=2.0),
    treatment=ppm.TreatmentEffect(
        average_effect=-0.05,
        effect_standard_deviation=0.06,
        coupling="comonotonic",
    ),
    seed=0,
)
binary_study = ppm.draw_treatment_plasmode(binary_law, sample_size=2_000, seed=1)
print(
    round(float(binary_law.individual_effects.mean()), 3),
    round(float(binary_law.individual_effects.std()), 3),
    binary_law.coupling,
)
print(
    round(float(binary_study.outcome.untreated.mean()), 3),
    round(float(binary_study.outcome.treated.mean()), 3),
)
# -0.05 0.06 comonotonic
# 0.184 0.138
```

`binary_law.individual_effects` holds `tau_i = p1_i - p0_i` for every patient in the population,
with exact mean `-0.05` and standard deviation `0.06`. Features A and B govern untreated risk
(`binary_study.truth`), while C and D govern treatment-effect heterogeneity
(`binary_study.effect_truth`), so feature-recovery evaluators can score prognostic and
effect-modifier selections separately.

The same workflow applies to continuous outcomes:

```python
cont_law = ppm.calibrate_treatment_population(
    population,
    truth=ppm.SparseTruth(features=("A",)),
    effect_truth=ppm.SparseTruth(features=("C",)),
    outcome=ppm.ContinuousOutcome(mean=100.0, standard_deviation=15.0, effect=5.0),
    treatment=ppm.TreatmentEffect(
        average_effect=-6.0,
        effect_standard_deviation=4.0,
        coupling="comonotonic",
    ),
    seed=0,
)
cont_study = ppm.draw_treatment_plasmode(cont_law, sample_size=2_000, seed=1)
print(
    round(float(cont_law.individual_effects.mean()), 2),
    round(float(cont_law.individual_effects.std()), 2),
    round(float((cont_study.outcome.treated - cont_study.outcome.untreated).std()), 2),
)
# -6.0 4.0 3.99
```

## Joint assumption linking both outcomes

Real data observe at most one of `Y_i(0)` or `Y_i(1)` for any patient. Consequently, observed data
can never identify how the two potential outcomes of the same patient are coupled: infinitely many
joint distributions share the exact same marginal distributions `P(Y_i(0) | X_i)` and
`P(Y_i(1) | X_i)`.

PyPlasmode therefore requires this assumption to be explicit through `TreatmentEffect.coupling`
(and records it in `calibration["coupling"]`):

| `coupling` | Binary draw (`u0, u1 ~ Uniform(0, 1)`) | Continuous draw (`e0, e1 ~ Normal(0, residual_sd²)`) | Implication |
| --- | --- | --- | --- |
| `"comonotonic"` (default) | `Y(0) = (u0 < p0)`, `Y(1) = (u0 < p1)` | `e1 = e0` | Conditional Fréchet upper bound given `X`: shared residual ranks within features; `Y(1) - Y(0) = tau` for continuous outcomes, and for each binary patient `Y(1) <= Y(0)` when `tau <= 0` and `Y(1) >= Y(0)` when `tau >= 0` (`Y(1) = Y(0)` when `tau = 0`). When `tau` varies with features, population ranks across patients can still reverse and effects can take opposite signs. |
| `"independent"` | Independent `u0` and `u1` | Independent `e0` and `e1` | Conditional independence `Y(0) ⊥ Y(1) | X`; no shared unobserved frailty beyond `X`. |
| `"countermonotonic"` | `Y(0) = (u0 < p0)`, `Y(1) = (u0 >= 1 - p1)` | `e1 = -e0` | Conditional Fréchet lower bound given `X`; maximally opposed individual realisations. |

Every marginal truth — `untreated_probabilities`, `treated_probabilities`, `untreated_means`,
`treated_means`, `individual_effects` and `average_effect` — is identical under all three
couplings. Only joint quantities that involve both outcomes for the same patient (such as
`P(Y_i(0) = 1, Y_i(1) = 1 | X_i)` or the variance of realised `Y_i(1) - Y_i(0)`) depend on
`coupling`.

## Equations

Throughout, `z0` is the standardised baseline risk score (`truth.signal`) and `z_effect` is the
standardised effect-modifier score (`effect_truth.signal`, or zeros when null).

- **Continuous.** Untreated outcomes follow `ContinuousOutcome`:
  `mu0_i = mean + effect * z0_i` with residual standard deviation
  `residual_sd = sqrt(standard_deviation**2 - effect**2)`. Individual treatment effects are
  `tau_i = average_effect + effect_standard_deviation * z_effect_i`, treated conditional means are
  `mu1_i = mu0_i + tau_i`, and both potential outcomes share `residual_sd`.
- **Binary.** Untreated probabilities `p0_i` in `(0, 1)` come from calibrating `BinaryOutcome` on
  `z0`, with baseline log-odds `eta0_i = logit(p0_i)`. Treated probabilities follow
  `p1_i = expit(eta0_i + gamma0 + beta_effect * z_effect_i)`, which keeps every `p1_i` strictly
  inside `(0, 1)`. For any `beta_effect`, calibration solves `gamma0` so
  `mean(p1 - p0) = average_effect` (requiring `0 < probability + average_effect < 1`). Setting
  `effect_odds_ratio` fixes `beta_effect = log(effect_odds_ratio)`. Because `beta_effect` acts on
  the treatment log-odds (`logit(p1) - logit(p0)`), a positive slope raises the treatment log-odds
  at fixed baseline risk; when `z_effect` correlates with baseline risk `p0`, baseline risk scaling
  can still make the absolute risk difference `p1 - p0` fall as `z_effect` rises at small positive
  slopes, or reduce `std(p1 - p0)` to an interior minimum before rising again. Setting
  `effect_standard_deviation` searches `beta_effect` in `[0, 8]` (including interior solutions
  below the constant-odds-ratio spread) and selects the smallest non-negative solution when
  multiple roots exist; targets outside the attainable range on `[0, 8]` raise `CalibrationError`.
  To invert how `effect_truth` shifts the treatment log-odds, negate its weights or pass
  `effect_odds_ratio < 1`.
