# Offline ML release workbench v2

MIT License, Copyright (c) 2026 Project contributors. Authored by Claude Code. Python 3.12, standard library only, no network, no file or process access. v1 is kept separately.

## API (`pipeline.py`)
- `evaluate(schema, raw, holdout=None, cutoff=0.65) -> dict` with exactly: `schema, data_sha256, counts, groups, balance, validation, selected, temperature, cutoff, test_accuracy, accepted_accuracy, coverage, gate, reasons`.
- `release(...) -> (model_json, provenance_json, pin)`. It raises `ValueError` unless the gate passes. The pin is 64 lowercase hex characters and must be stored outside the artifacts.
- `verify(model, provenance, pin) -> opaque object`, `predict(verified, x: list) -> {label|None, confidence, abstain}`. All rejections are `ValueError`.

## Schemas
- `digits-v2`: headerless UCI Optdigits `train.csv` (exactly 300 rows) plus a required `test.csv` (exactly 100 rows). Each row is 64 integers 0..16, then the digit.
- `wine-v2`: UCI `wine.data` (exactly 178 rows) with no holdout. Each row is a label 1..3, then 13 numeric features.
- Either schema may carry a trailing ASCII alphanumeric group id (1-32 characters). It must be present in all rows or in none, and in both files or neither.
- Input is strict ASCII with no whitespace, blank lines or BOM. Total rows are at most 500 and bytes at most 1 MB.

## Method
1. Rows sharing a group id or an identical feature vector are merged into one component, so a component never spans splits.
2. Components are placed greedily, largest first, ordered by a content hash. This makes the split independent of row order. It is stratified by label and splits Optdigits train 60/20/20 into fit/validation/calibration. Wine is split 50/15/15/20 into fit/validation/calibration/test.
3. If any split lacks a label, the run is rejected.
4. The Optdigits holdout is the test set. It is rejected if it shares a group or feature vector with train, or contains a label unseen in train.
5. Z-score mean and std come from fit rows only. Scale is `max(std, 0.1*mean(std))`, and z is clipped to ±10.
6. Two CPU classifiers are fit on fit rows: shrunk nearest centroid (shrink k=5, pooled variance) and diagonal Gaussian (variance shrunk toward 1 with k=4, floor 0.05, class priors).
7. Selection is by validation accuracy, with ties going to the centroid model. There is no refit.
8. Softmax temperature is chosen from the grid 2^(k/2), k=-4..12, by minimum NLL on the calibration split only.
9. The cutoff is in [0, 1]. A prediction abstains if `confidence < cutoff`, and at cutoff 1 it always abstains. Gate (frozen): selected validation accuracy ≥ 0.65, test accuracy ≥ 0.65, accepted accuracy ≥ 0.70, coverage ≥ 0.50. The test set is touched only for this gate.

## Artifacts and guarantees
- The model is canonical JSON holding only inference state: standardiser, class aggregates, temperature and cutoff.
- The provenance is detached canonical JSON holding the summary metrics plus data, split, config and model SHA-256 fingerprints.
- No rows, group ids, paths or predictions appear in either artifact. Fingerprints are hashes only.
- The pin is `SHA-256("pin-v2\0" || H(model) || H(provenance))`.
- `verify` checks the pin first, in constant time. It then requires canonical JSON, with no duplicate keys, NaN or Infinity. It checks exact keys, types, shapes and finite bounded parameters. It re-derives the gate, the selection, the config fingerprint and the model hash. Tampering that is consistently re-pinned still fails these semantic checks.
- Holdout rows never influence standardisation, fitting, selection or calibration. Mutating the holdout changes only the test metrics and the data fingerprint, not the model bytes.

## Limits
- The pin protects against accidental or hostile edits only if it is stored and transmitted separately. Someone who can forge a valid-looking model with a fresh pin can still do so, since there is no signature or secret.
- The gate reflects at most 100 test rows (digits) or about 36 (wine), so its estimates are noisy and not a deployment guarantee.
- Group handling covers only declared ids and exact feature equality. Near-duplicates and unlabeled correlation are not detected.
- Float results are deterministic for identical input bytes on the same Python and platform build. Different row order may change the last float digits of fitted values, though not the split.
- `predict` accepts any numbers in the schema's range. It does not detect out-of-distribution inputs beyond the confidence cutoff.

## Tests
`python3 -m unittest test_pipeline`. Real-data oracle tests need `PIPELINE_DATA` (default project root) containing `train.csv`, `test.csv` and `wine.data`, and are skipped if the files are missing. The oracle re-implements standardisation, both classifiers, selection, calibration and prediction with the `statistics` module.

## Data
UCI Optdigits: E. Alpaydin, C. Kaynak (1998), DOI 10.24432/C50P49. UCI Wine: S. Aeberhard, M. Forina (1991), DOI 10.24432/C5PC7J. Both are CC BY 4.0, public data only.
