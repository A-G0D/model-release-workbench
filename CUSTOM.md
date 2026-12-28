# Custom CSV extension (`custom-v1`)

License: MIT, Copyright (c) 2026 Project contributors.

The server uses custom.py with pipeline.py and analytics.py. The browser controls are embedded in studio.html.

[Seeds benchmark and browser workflow](SEEDS.md)

## API (`CustomMixin.custom(b)`, one POST `/api/custom`, called under the caller's lock)

Fields must match each op exactly (extra or missing fields are rejected). Failures raise `ValueError`. Every op except `preview` needs the current `rev`; a wrong or stale `rev` is rejected. `train`, `activate` and `rollback` increment `rev`; `package` and `predict` do not.

| op | fields | returns |
|---|---|---|
| `preview` | `text` | `headers`, `rows` (first 5, cells cut to 40 chars), `n_rows`, `n_cols`, `numeric`, `integer`, `rev`, `release`, `limits` |
| `train` | `text, spec, cutoff, rev` | `report`, `diagnostics`, `passed`, `dataset`, `rev`; `digest` and `pin` only if the gate passed |
| `package` | `rev` | `package`, `digest`, `pin` of the current passed model only |
| `activate` | `package, pin, rev` | `rev`, `release` |
| `rollback` | `rev` | `rev`, `release` (swaps active and previous verified release) |
| `predict` | `x, rev` | `label` (null if abstaining), `confidence`, `abstain`, `cutoff`, `digest`, `rev` |

`spec` has exactly `features` (ordered list), `label`, `group` (name or null), `label_type`, `group_type` (`'int'` or `'str'`).

`partition(text, spec)` returns four lists (fit, validation, calibration, test) of `(label, tuple_of_floats, group)`. Groups are tagged strings (`i:0`, `s:abc`, or `r:<row>` when no group column exists), so an integer group `0` is never falsy. `train` further replaces tags with `g:<n>` before calling `analyze`, so reports cannot echo raw IDs.

## Validation

- UTF-8, at most 300,000 bytes, 1000 data rows, 24 columns, cells up to 128 chars.
- Strict CSV quoting. Any cell containing a `"` or a line break is rejected, as are ragged rows and blank lines.
- Unsafe control, format, surrogate and line/paragraph-separator characters are rejected. One leading BOM is stripped.
- Headers must be non-empty, trimmed and unique.
- Feature cells must be decimals (including .28 and optional exponent), finite, with absolute value at most 1e6. `-0` becomes `0.0`.
- Missing cells are rejected in every column the spec uses. Unused columns only need to be rectangular and safe.
- Int labels and groups must be canonical integers (no `+`, leading zeros or `-0`, absolute value at most 9007199254740991). Text labels and groups must be non-empty with no edge whitespace.
- 2 to 10 distinct labels. With an explicit group column, a group containing more than one label is rejected.
- Identical feature vectors with different labels are rejected, never dropped. The error gives the count and data-row numbers, not values.

## Splitting

Rows are merged into connected components through identical feature vectors and shared group tags, so transitive duplicates never straddle splits. Within each label, components are ordered by a SHA-256 of a row-order-independent key. The first four go to fit, validation, calibration and test, and the rest go greedily toward the target ratios 50/15/15/20. A label with fewer than 4 components is rejected. Each split must contain every label. An explicit pairwise check of group and feature-vector overlap is reported in `diagnostics.overlap`, and any overlap aborts.

## Release lifecycle

1. `train` runs `analyze(*four_lists, cutoff=cutoff)`. If `gate` is true it refits with `fit(fit_rows, sorted_labels)` and builds a canonical JSON package: version, schema, dataset fingerprint, selected model kind and params only, labels, mean, scale, temperature and cutoff. It holds no rows or IDs.
2. `digest` is the SHA-256 of the package. `pin` is an HMAC-SHA256 under a random per-instance key, so rehashing an edited package cannot produce a valid pin.
3. `activate` requires the pin to verify the supplied string and the string to be byte-identical to the current passed candidate. It then re-parses the package strictly (no duplicate keys, no NaN, exact keys) and checks it against the bound schema and fingerprint.
4. A failed gate clears the candidate and leaves the active model untouched. A cutoff of 1 never passes, even if the analyzer says otherwise.
5. `predict` abstains when confidence is below the cutoff, and always at cutoff 1.

## Data

- Iris (Fisher, 1936), UCI Machine Learning Repository, CC BY 4.0, DOI 10.24432/C56C76. Fixture `iris.csv` has header `x,y,label` (petal length and width; versicolor=0, virginica=1). Use `label_type=int`, no group.
- Wine (Aeberhard and Forina), UCI Machine Learning Repository, CC BY 4.0, DOI 10.24432/C5PC7J. `wine.data` has no header and the class comes first. Prepend `target,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,f12,f13` as the first line, set label `target` (int) and use the 13 features.

I expect the two-feature Iris fixture to contain identical (petal length, petal width) pairs labelled both versicolor and virginica. If so, `train` rejects it with a conflicting-vector message and drops nothing. I have not checked this, so treat it as a likelihood rather than a result. Wine was not checked either.

## Limitations

- State (revision, HMAC key, candidate, active and previous release) lives in memory per instance. A restart or a second process loses it, and tabs only learn the state after a `preview`.
- `preview` needs a file, so the UI cannot show the active release until a CSV is chosen.
- Only one previous release is kept. There is no authentication beyond the host app's.
- The pin is displayed in the UI and returned by `package`. It authenticates one exact string and is not a secret.
- Duplicate or group clusters can be large, which skews the split ratios. Labels with few clusters are rejected rather than weakened.
- Numeric, canonical-integer and no-quote rules reject some legitimate CSVs, such as currency symbols, thousands separators and quoted text with commas.
- Limits are fixed constants, not configurable.

## Self-critique

- The released model is refit by `fit` on the fit block and paired with the analyzer's temperature. I assume `fit` is deterministic and matches what `analyze` evaluated internally, and I cannot verify that. If the two differ, the gate evaluates a slightly different model from the one shipped.
- I treat `analyze` output as untrusted only for shape and JSON-safety, not for correctness. Anything it returns inside the report reaches the client.
- Package `params` are validated only as non-null JSON. Their real validity depends on the ENGINE, and the HMAC binding is what protects them.
- The error-handling branch in `_op_train` that decides which `ValueError`s to pass through relies on message text and is clumsy. A custom exception type would be cleaner.
- `decide` and `fit` argument shapes (tuple vs list, row format) follow my reading of the brief.
- The fingerprint hashes the sorted full dataset, so low-entropy data could in principle be guessed from it.
