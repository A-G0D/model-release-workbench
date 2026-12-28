# Reliability comparison

MIT License. Copyright (c) 2026 Project contributors.

## Data
Fixtures sit beside the code: `train.csv` (300) and `test.csv` (100) are UCI Optdigits, 8x8 pixels, label last, classes 0..9. `wine.data` is UCI Wine, 178 rows, label first, classes 1..3. None have headers. Rows reach `analytics.py` already parsed as `(label, features tuple, group or None)`.

## Procedure
1. Rows are linked when they share features or a nonempty group. Components are transitive. A component spanning two splits raises `ValueError` (leakage). Empty splits are rejected.
2. Both models are fit once on the original fit split. Validation accuracy selects the model, and A (`shrunk_centroid`) wins ties.
3. Each model's temperature minimizes calibration log-loss over `B.grid`, with the earliest grid value winning ties. Test data never tunes anything.
4. Five grouped, stratified resplits of fit+validation are seeded and must be distinct. They keep every class in both parts, and impossible requests raise a clear `ValueError`. They report validation accuracy only and never touch calibration or test.
5. `delta` is test accuracy of B minus A. `paired()` resamples whole test groups with replacement (2000 draws, fixed seed) and pools rows per draw. It needs at least 2 groups. With fewer than 10 groups the interval is reported as the uninformative `[-1, 1]` rather than a falsely tight one, and a warning is added.
6. The risk-coverage curve uses the calibrated selected model on test, at thresholds 0, 0.1..0.9, 1 and the cutoff. A threshold of 1 always abstains. Risk is `null` when nothing is accepted.

## Report notes
- The baseline predicts the fit-majority label (lowest label on ties). Its accuracy is under key `baseline` in both `accuracy` dicts.
- `calibration` holds, per model, test NLL and multiclass Brier before and after temperature scaling, plus errors at confidence >= 0.9. Test labels unseen in fit get probability 0, with NLL floored at 1e-12.
- `subgroups` are by true test label, with n, groups, accuracy, coverage and accepted accuracy. `warning` is true when n < 20 or groups < 10.
- The gate needs selected validation and test accuracy >= 0.65, accepted accuracy >= 0.70 and coverage >= 0.5 at the cutoff. `reasons` lists each failed condition. `warnings` (few groups, small subgroups, unstable selection) never affect the gate. The workbench's existing gate is untouched.
- The report holds aggregates only, with no raw rows.

## Limits
Small samples give wide uncertainty, and the 5 resplits are a stability check, not an estimate of generalization. The adapter (`backend.py`) supplies `fit`, `standardize`, `scores`, `grid` and `partitions`.
