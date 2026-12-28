# CHECKS for analytics.analyze (MIT, Project contributors 2026)

Run with `python3.12 -m unittest test_analytics` beside `analytics.py`, the
backend module `backend`, and the fixtures `train.csv`, `test.csv`
(digits, label last) and `wine.data` (label first). No network is used.
Run the full suite with `python3 -B -m unittest discover -q`.

## What is checked

| Area | Check |
|---|---|
| Shape | Required keys, JSON round trip, 5 repeats keyed by both models, `ci` has 2 ordered values, no raw group ids in the report |
| Determinism | Two runs are identical; inputs are not mutated |
| Oracle | Selection (B only if strictly better on validation), temperatures, accuracies, delta, curve points at 0, 1 and the cutoff, confident errors and the gate are recomputed from `B.fit/standardize/scores/grid`. The selected model must beat a majority-class baseline |
| Test isolation | Relabeling the test split leaves selected, temperatures, repeats and test_groups unchanged. Changing the test set leaves temperatures and repeats unchanged. Relabeling calibration leaves selection and repeats unchanged |
| Confident errors | Test rows the selected model predicts with confidence >= 0.9 are adversarially relabeled; the count must match the oracle |
| Subgroups | Warning is true for n < 20 or fewer than 10 groups, false otherwise. A passing gate with warnings still follows the thresholds |
| Gate | Wrong labels and cutoff 1.0 fail with non-empty string reasons; gate equals an independent threshold check (val and test >= 0.65, accepted accuracy >= 0.70, coverage >= 0.5) |
| Cutoff extremes | 0 gives coverage 1; 1 gives coverage 0 and risk `None` |
| Leakage | Duplicate features, a shared group, and two-hop chains for all 6 split pairs raise `ValueError`. Within-split chains, `None` and `""` groups are accepted |
| Few groups | One test group or one row raises `ValueError` |
| Order | Shuffling rows within every split gives the same report within 1e-9 |
| Bootstrap | (a) Unequal groups where both models are always right: delta 0, ci `[0, 0]`. (b) One large B-right group, small A-right groups, agreeing groups: delta exact and ci within 0.04 of an independent 20000-draw group resampling with another seed. When widths differ clearly, it also checks that the CI is closer to group resampling than to row resampling |
| Fixtures | For `digits-v2` and `wine-v2`: `B.reference` agrees on selected, temperature, test accuracy, gate and coverage at 0.65; test_groups matches an independent count |

## Assumptions about unspecified items

- Tests rely on the following; these are the first things to check if they fail:
  - `accuracy` layout is accepted as `accuracy[heldout][model]` or `accuracy[model][heldout]`, with heldout keys `validation` and `test`.
  - `B.partitions` returns four splits (a dict keyed `fit/validation/calibration/test`, or a sequence in that order) of `(label, features, group)` rows.
  - `raw` for digits is the tuple `(train_bytes, test_bytes)`.
  - `reasons` is only asserted non-empty and made of strings when the gate fails.
  - Tests do not depend on the exact set of curve thresholds beyond 0, 1 and the cutoff.
  - Tests do not depend on repeat resplit internals.
- Group-less test rows count as one bootstrap unit each. Fewer than 2 units is refused.
- The CI is the nearest-rank 2.5th and 97.5th percentiles of 2000 ratio draws (sum of paired differences over sum of rows).
- Fixture comparisons against `B.reference` use tolerance 1e-6 on temperature and 1e-9 elsewhere. If the release pipeline legitimately differs in tie-breaking, loosen them.

## Practical critique

- **Small samples.** With 100 digits test rows or a few dozen wine rows, one error moves accuracy by 1 to 3 points. The 0.65 and 0.70 thresholds sit well below typical accuracy here, so the gate is lenient and a pass says little.
- **Bootstrap with few units.** With only a handful of groups, group resampling is coarse and the CI is lumpy. The refusal threshold of 2 is a floor, not a recommendation. The unequal-size test uses 14 units and a loose 0.04 tolerance for that reason.
- **Validation selection is noisy.** A and B often tie within one or two rows, and A wins ties. The repeats exist to show this; a gate that ignored repeat spread would be misleading, but the gate does not use it by design.
- **Calibration is grid-bound.** Temperature is limited to `B.grid` and uses a small calibration split, so confident-error counts (confidence >= 0.9) are sensitive to it. The adversarial test therefore requires well-separated synthetic data.
- **Subgroups are by true label only.** A subgroup warning is not a gate failure, and tests assert exactly that. Per-label risk at the cutoff is not reported.
- **Oracle independence is partial.** The oracle shares the backend, so a backend bug would pass here. The majority baseline and the independent bootstrap are the checks that do not.
- **Randomized tests.** Synthetic seeds are fixed, but the disagreement-search tests skip if the models never disagree. A skip should be treated as a gap, not a pass.
