# Changelog

## 1.3.0

Five additions (sampled signal weights, weighted edge coverage, fixed population outcome laws,
time-varying outcome laws and individual treatment effects), standardisation precision checks for
ill-conditioned inputs, and documentation updates.

### Added

- Fixed calibrated laws for repeated studies: `calibrate_outcome` and `draw_outcome` (returning
  typed `OutcomeLaw` objects from `pyplasmode.outcomes` with per-row true probabilities, means,
  expected counts, category probabilities or survival risks), plus `calibrate_population` and
  `draw_plasmode` to calibrate a population once and draw repeated studies from the same frozen
  law without recalibrating. `sample_population` and `draw_plasmode` also accept optional
  non-negative row `weights` for shifting case mix on a fixed table.
- Time-varying outcome laws: `assign_periods`, `PeriodSpec`, `calibrate_temporal_population` and
  `draw_temporal_plasmode` (with return types in `pyplasmode.temporal`). Each period is calibrated
  once and held fixed, supporting moving overall rates, weakening or shifted generating signals,
  and pure covariate-shift transport when a subsequent period omits `outcome`.
- Individual treatment effects: `TreatmentEffect`, `calibrate_potential_outcomes`,
  `draw_potential_outcomes`, `calibrate_treatment_population` and `draw_treatment_plasmode` (with
  return types and coupling alias in `pyplasmode.treatment`) for binary and continuous outcomes,
  with separate risk (`truth`) and effect-modifier (`effect_truth`) signals, `average_effect`,
  signed `effect_slope_per_sd` for binary outcomes (change in the treatment log odds ratio per
  standard deviation of the modifier, with the resulting risk-scale
  `effect_standard_deviation`), `effect_standard_deviation` for continuous outcomes, and explicit
  `"comonotonic"`, `"independent"` or `"countermonotonic"` coupling between each patient's two
  potential outcomes. Callers must choose a coupling.
- `SampledWeights` draws the weights of a sparse, correlated or distributed signal from the seed:
  sizes evenly between two bounds, with positive or random signs. Pass it as `weights=` to test
  recovery when generating features differ in importance. It also works with
  `SparseTruth(count=...)`, which could not take weights before. Signals with explicit or default
  weights are unchanged.
- `evaluate_graph_region` reports `weighted_edge_coverage`: the summed weight of the region's
  edges with both ends selected, divided by the summed weight of all the region's edges. Edge
  weights were stored but not used before. `edge_coverage` still counts every edge equally.
- `examples/gallery_figures.py` draws the three gallery figures from the tables that
  `pattern_gallery.py` writes.

### Changed

- The documentation and README carry a PyPlasmode mark, a favicon and one colour code: grey for
  observed data, purple for the generating signal, navy for what a method returned and teal for
  the simulated outcome. The gallery and validation figures are redrawn in those colours with
  their lettering saved as outlines, from unchanged tables.
- Five step pictures in the same colours: the five steps on the README and home page, the signal
  structures on the README, the generating score beside the definitions, whole-row sampling on
  the methods page and recovery above chance on the evaluation page.
- Every guide section says what it is for, gives the reason for each instruction and walks
  through its examples with their printed output. The tutorial reads as one lesson.
- Public docstrings say what each name is and what each argument and result field means.
- The references page lists plain citations.
- The contributing guide separates everyday checks from release checks.
- The README gives a citation to copy, with BibTeX, and badges for the PyPI version, supported
  Python versions, tests, documentation and licence.
- The examples of two more pages (signals and methods) run in the test suite.

### Fixed

- Feature columns, interactions, combined signals and direct outcome scores are now checked
  before scaling. Inputs that cannot be standardised reliably in float64 (such as
  values near `1.0` separated by `1 ULP`, `±1e-200`, `±1e200`, subnormal weights like `5e-324`,
  or products that are constant up to rounding) now raise `ValueError` or `CalibrationError`
  with guidance specific to the column or score. Temporal errors identify the period.
- Opposing weights on collinear features can leave a score dominated by rounding. The check
  rejects a weighted score whose standard deviation is at most `1e-12` times the sum of the
  absolute weights. Milder cancellation can pass and still affect the standardised score.
- A threshold interaction counts a row only when both standardised features are above the
  cutoff. Values equal to the cutoff up to floating-point rounding now count as ties. For
  example, the following flags 34 rows in 1.3.0 and flagged 67 in 1.2.1.

  ```python
  import numpy as np
  import pyplasmode as ppm

  x = np.column_stack([np.tile([0.3, 0.4, 0.5], 100), np.repeat([1.0, 2.0, 3.0], 100)])
  truth = ppm.InteractionTruth(("lab", "grade"), operation="threshold")
  signal = ppm.materialize_truth(truth, ppm.Population(x, ("lab", "grade")), seed=0).signal
  print((signal > signal.min()).sum())  # 34
  ```

- Non-constant columns and scores with large constant offsets that retain precision (such as
  `9,999` values at `20,000` and one at `20,001`) now subtract their first value before
  standardising when direct centring fails the standardisation check. Gaussian calibration
  also raises `CalibrationError` when an extreme target mean prevents representing the requested
  standard deviation in float64.
- The front page said a single-metric evaluator returns a number; it returns a result object
  with the number in `value`.
- The prose for `evaluate_panel` named the panel and the reference in the opposite order to the
  function's arguments.
- `failure_count` in `summarize_replicates` was described as keeping failed runs in the summary;
  it records the count, and the mean and interval use successful runs only.
- The benchmark page described its three target AUCs as effect sizes.
- The calibration page said a fitted model's held-out AUC is typically below that of the
  generating score; in a finite sample the difference can take either sign.
- The API page said latent survival times beyond administrative follow-up are infinite; they are
  infinite when the event does not occur by the last risk point.
- Graph edges were described as weighted in evaluation, but no function used the weight.
- Generation was described as sampling complete rows; it draws whole rows, missing values
  included.
- The realisation tolerances for ordered categories and for survival event and censoring risks
  are stated.

## 1.2.1 — 2026-11-25

A documentation release. The library computes the same results as 1.2.0: no executable code
in the package changed apart from the version string.

### Added

- A skill package for coding agents (`skills/pyplasmode`): the workflow, the choice of signal
  structure and recovery measure, common mistakes and five tested recipes.

### Changed

- The documentation uses one set of terms throughout: generating features, generating score,
  signal structure, correlates, recovery above chance and AUC. Names in code are unchanged.
- Docstrings and comments use the same terms.
- `CITATION.cff` carries an abstract for archive metadata.

### Fixed

- Descriptions that did not match the code: the default `auc_horizon`, the row indices returned
  by `generate_partitioned`, automatic choice of generating features, the joint-threshold
  interaction, the logit calibration bracket, the checks on sampled outcomes, `rank_stability`
  with more than two rankings and the failure counts of `compare_paired_replicates`.
- The gallery's calibration table (`outcome-calibration.json`) matches the output of the
  gallery script.
- The reference list cites the definition of the time-dependent ROC curve (Heagerty, Lumley
  and Pepe, 2000).

## 1.2.0 — 2026-11-09

### Added

- `pyplasmode.metrics`: chance-corrected selection stability with unequal budgets
  and ties, tie-aware RBO, inclusion-first consensus ranks, IPCW cumulative/dynamic
  AUROC, paired participant bootstrap differences and oracle-minus-fitted
  `discrimination_gap` (also available as `learnability_gap`).
- `target_auc` for binary and survival outcomes, reporting expected oracle AUROC
  and the solved odds/hazard ratio while retaining marginal risk.
- Metrics and calibration guides, executable examples and a synthetic Cox,
  ridge and XGBoost benchmark comparing held-out AUROC and chance-adjusted recovery.
  Model dependencies are supplied by the optional `benchmark` extra.
- Identity-aligned paired replicate comparisons with explicit failed/unmatched
  pair counts and conditional Monte Carlo uncertainty.
- `allow_subset=True` for fractional recovery, matched recovery and outcome
  specificity, preserving generating denominators and the available-panel reference.
- Python 3.15 support and NumPy string arrays as bootstrap participant IDs.

### Changed

- RBO defaults to Webber whole-tie prefixes; independent tie resolution remains
  available through `tie_method="independent"`.
- Censored AUROC defaults to exact score ties. Use `tied_tolerance=1e-8` to
  reproduce scikit-survival's default score-tie convention.
- Default survival AUROC horizons precede the administrative cutoff; an explicit
  later administrative cutoff is supported.
- Calibration parameters support direct lookup, and `metrics` is discoverable
  through the root package. Unattainable target AUROCs raise explicitly.
- The validation extra requires statsmodels 0.14.6 or later. Source distributions
  omit the unreferenced concept PDFs, which remain in the repository.

### Fixed

- Never-selected consensus features sort below selected features even with wide ties.
- AUROC-targeted calibration tolerates single extreme signal observations and
  rejects requests above the supported effect bracket without clipping.
- Edgeless graph regions report unavailable edge coverage and expose the target
  edge count while retaining node recovery.
- Panel restrictions retain module weights, group proxies and joint interaction
  requirements rather than redefining the generating truth.

## 1.0.0

First public release. PyPlasmode provides outcome generation, feature-recovery evaluation,
worked examples and reference validation for biomarker benchmarking.

### Included in this release

- Empirical complete-row resampling and source-partitioned generation.
- Null, sparse, correlated-group, module, interaction and custom signals.
- Five outcome families calibrated in observable units.
- Recovery, prediction, panel, reconstruction and rank-stability evaluation.
- API documentation, worked examples, validation figures and cross-platform CI.
- A visual gallery of signal shapes, correlated-feature recovery and outcome families,
  with editable vector figures and an executable source-data example.
- Python 3.12-3.14 and scikit-learn 1.6 through the current 1.x series.
- BSD 3-Clause licensing.
