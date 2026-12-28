# Digit ML release workbench: method

SPDX-License-Identifier: MIT. Copyright (c) 2026 Project contributors. Implemented with Claude Code.

Data: `train.csv` (300 rows) and `test.csv` (100 rows) are subsets of UCI Optdigits.
E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository,
DOI 10.24432/C50P49, licensed CC BY 4.0. The CSV files are bundled separately from this
code and must sit beside `test_core.py`; if they are missing, the `Real` test class fails
loudly instead of skipping.

Python 3.12, standard library only. No network, no pickle, no eval.

## Input format (strict)

- `bytes`, ASCII, 1..200000 bytes. At most 400 training and 200 test rows.
- Each row has 64 pixels, then a digit label, then an optional group id (column 66).
  A file is either all 65-column or all 66-column.
- Pixels are canonical integers 0..16 (no signs, no leading zeros, no spaces). The label is a
  single digit. A group id is 1..24 ASCII alphanumerics and is case-sensitive.
- LF line endings, with one optional trailing newline. A single trailing CR per line is tolerated.
  Blank lines and quoting are rejected. Any violation raises `ValueError`.

## Pipeline

1. **Leakage.** Any pixel vector (exact SHA-256 of the 64 values) or group id that appears in
   both files raises `ValueError`.
2. **Groups.** Within a file, rows are united transitively (union-find) when they share exact
   pixels or a group id. Each connected component is an indivisible unit.
   `diagnose().groups` is the component count of train plus test. `duplicates` counts the extra
   copies of repeated pixel vectors within each file.
3. **Split.** Each component is keyed by the minimum SHA-256 of its row strings. Components are
   ordered by a hash of that key, so the split does not depend on row order. Components are
   greedily added to validation while validation stays at most floor(n/4) rows. All training
   labels are retained in fit or validation. A split with an empty validation set is an error.
4. **Models**, using exact arithmetic with no floats:
   - Nearest centroid with rational means (integer sums and counts, squared distance as a
     `Fraction`).
   - Euclidean 1-NN on integer squared distance.
   - Ties go to the lowest label.
5. **Selection.** Both models are fit on the fit part and scored on validation. The higher
   validation accuracy wins, and ties go to centroid. The test data is not read for
   selection. The winner is refit on all training rows. Only then is the selected model scored
   on test (`test_accuracy`, a `Fraction`).
6. **Gate.** The gate passes when the selected validation accuracy is at least 7/10 and test
   accuracy is at least 7/10. `release` raises `ValueError` if the gate fails.

## Package

`release` emits canonical JSON (sorted keys, no whitespace, ASCII) containing the format tag,
config, the raw train and test text, `data_sha256`, `rows_sha256`, split indices, results
(fractions as `"a/b"`), the model, and `fingerprint`. The fingerprint is the SHA-256 of the
canonical body without the fingerprint field. The package is inert data and contains no code.

`verify(package, pin)` takes the pin as the expected fingerprint (64 lowercase hex characters,
obtained out of band). It parses the package and re-runs `release` on the embedded data. It
accepts only if the embedded fingerprint equals the pin and the rebuilt bytes equal the supplied
bytes exactly. Every field (model, split, config, rows, results, hashes) is therefore
reconstructed and compared, not trusted. Recomputing the fingerprint after editing a field
("repinning") does not help, because the reconstruction no longer matches. `predict` accepts only
the opaque object returned by `verify` and a list of 64 ints in 0..16.
`data_sha256` is SHA-256 of `b"digit-data-v1\n"` followed by `len:bytes` for the train bytes and
then for the test bytes.

## Threat boundaries

- The pin is the root of trust. An attacker who controls both the package and the pin can
  publish a different, internally consistent release (different data, same code). Distribute the
  pin through a separate channel.
- Verification protects integrity and reproducibility only. It does not give authenticity,
  confidentiality, or protection against poisoned but clean-looking training data.
- Verification costs one full retrain, with bounded sizes of at most 400 rows and 4 MB.
  Pure-Python 1-NN is O(train x test x 64), which is acceptable at these limits.
- `predict` returns a label for any valid pixel list, with no out-of-distribution detection.
- The opaque object is a Python-level guard, not a security sandbox. A process that can run
  arbitrary code can bypass it.

## Limitations

- The split is a deterministic hash order with a greedy cap, so validation may be smaller than
  25% when components are large. Validation accuracy is a coarse estimate on about 75 rows.
- Group ids are case-sensitive. Exact pixel equality is the only near-duplicate notion, so
  perturbed copies are not detected.
- Only digits 0..9, 64 pixels, and a single optional group column are supported. Gate thresholds
  are fixed.
- Classes absent from the fit part cannot be predicted by the models trained for validation.

## Adversarial review (covered in `test_core.py`)

- Malformed CSV: bad pixels (17, -1, 07, 1.0, space, empty), bad labels, wrong column counts, bad
  group ids, mixed widths, blank lines, non-ASCII, bad types, row and byte limits.
- Leakage: identical pixels or shared group across files, transitive chains through pixels and
  groups kept on one side of the split, row-order invariance.
- Test independence: changing test labels or pixels leaves validation, selection and split
  unchanged.
- Low performance: rotated test labels and inconsistent training labels fail the gate, and
  `release` refuses.
- Oracle: an independent Fraction-based reference (the `csv` module, rational means, sorted 1-NN)
  reproduces validation accuracies, selection and test accuracy on the real files.
- Tampering: edits to model, split, results, config, data, hashes and format, with stale or
  recomputed pins. Also malformed JSON, deep nesting, whitespace changes, bad pins, bad predict
  inputs and forged verified objects.

Residual risk: the tests were authored without executing them. Run them once before relying on
them.

## Run

    python3 -m unittest -v test_core
