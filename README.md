## [Custom CSV model](CUSTOM.md)

[Try the 210-row UCI Seeds workflow](SEEDS.md). Custom models have their own in-memory activation and rollback slots.

# Model Comparison: Quick Start

1. Select a v2 dataset and click **Load and evaluate**. The comparison uses **A** (shrunk centroid) and **B** (diagonal Gaussian).
2. Click **Run comparison**. The app scores both models on the same holdout items.
3. Read the result: `delta` is accuracy of B minus A (positive favors B), with a paired 95% percentile interval.

## How the interval works

- It is a **whole-group bootstrap**: groups are resampled with replacement, never individual items, so correlated items stay together.
- At least two groups are required; a single group raises `ValueError`.
- With 2–9 groups the report uses full bounds of [-1, 1]. See [method](ANALYSIS.md) and [fixture reports](reports/).
- Swapping A and B negates `delta` and the interval.

## Release gate

The existing release gate is **not altered**. The comparison is informational and does not change pass/fail logic or thresholds.

## Holdout reuse risks

- Repeated comparisons on the same holdout leak information into model choices and make intervals optimistic.
- Picking the best of many comparisons inflates apparent gains; treat the interval as valid only for a pre-chosen pair.
- Refresh or rotate the holdout when you iterate heavily.

## Privacy

No writer IDs are collected, stored, or shown. Groups are opaque identifiers supplied by the caller.

## Release safety quick reference

- **Trace export** is redacted by default. Raw export is explicit, local only; keep it outside any sync folder.
- **Live inputs** (64) are volatile and never persisted.
- **Live replay** is available for the current session only.
- **Model/provenance pin** must be obtained independently, through a separate trusted channel (not from the same page, download or message as the artifact). Trust comes from the external pin, never from the bundle itself.
- **Manifest** is optional; when supplied it is verified against the pin.
- **Manual rollback** is limited to the previous distinct verified release in the current session.
- **Errors:** stale version returns `409`; invalid domain or no deployment returns `422`.
- **v1 releases** refuse migration: they embed data, lack transforms and use unsupported model families. A trusted local retrain is required; v1 is never converted automatically.

## Quick start (v2)

```sh
python3 workbench.py --port 8765
# open http://127.0.0.1:8765/
python3 -m unittest discover -v
```

Place the inputs in the project root: UCI digits `train.csv` and `test.csv`, and `wine.data`.

See [GUIDE.md](GUIDE.md) and [PIPELINE.md](PIPELINE.md) for details.

### v1 vs v2

- **v1 (legacy):** `python3 app.py` runs the old app, and its output **includes raw rows**.
- **v2:** releases are **aggregate-only**. Provenance is kept in a separate document, and pins must come from a trusted source.

### Notes

- **Trace exports can contain raw inference features.** Treat them as sensitive.
- The source citation describes the reference schema only. It is **not** a license for your custom data.

# Digit release workbench

Local-first browser workbench for the Optdigits release workflow: load data, inspect, compare centroid vs k-NN, gate, package, verify, serve, predict, trace and replay. Python 3.12 standard library only; no external assets, no network use.

Authored with Claude Code. Files: `app.py` (server), `index.html` (UI), `test_app.py` (tests), `README.md`. It relies on `core.py`, `train.csv` and `test.csv` in the same directory.

## Start

    python3 app.py --port 8765      # then open http://127.0.0.1:8765/
    python3 -m unittest discover -v

The server binds `127.0.0.1` only. `app.make_server(port=0)` returns an unstarted-loop `ThreadingHTTPServer` for tests (`server_address[1]` is the port; call `serve_forever()` and `shutdown()`).

## Workflow

1. Load the bundled pair or import two local CSVs (read in the browser, sent as text).
2. Inspect counts, groups, duplicates, the class chart and the data SHA-256.
3. Run the comparison. The validation winner is shown separately from the final test accuracy, which is computed for the selected model only. The gate needs both to be >= 0.7.
4. Build the package; export package and pin (or import both).
5. Activate explicitly (verifies package against pin), then send an editable 8x8 digit over loopback HTTP.
6. Export the trace, edit or re-import it, and replay it; the server recomputes and compares.

Choosing a different file, or any load, clears the experiment, selection and serving on both server and UI. A failed activation also leaves nothing serving.

# Package Pinning

Activation checks a package at two layers. The package embeds its own data, and this document makes no claim about who authored it.

## Layer 1: external pin

The caller supplies a SHA-256 hex digest of the **whole package file**, obtained out-of-band. The server hashes the exact bytes it received and compares them to the pin **before** parsing anything. A mismatch is rejected.

## Layer 2: inner fingerprint

After the external pin passes, the package is strictly parsed and its `fingerprint` field is read. `core.verify` uses it to fully rebuild the package contents and byte-check them against the received file. This catches a package whose parts are inconsistent with each other.

## Trust limitation

The inner fingerprint lives inside the file, so it proves only internal consistency, not origin. Anyone who can edit the file can also recompute it. Only the external pin ties the package to something trusted, so security rests on obtaining that pin through a separate, trustworthy channel. If an attacker can replace both the package and the pin, neither layer helps.

## Endpoint contract

All bodies are JSON objects (`application/json`, at most 1 MiB). POST needs `Origin: http://127.0.0.1:<port>`; every request needs `Host: 127.0.0.1:<port>`. Errors are `{"error": "..."}`.

| Endpoint | Request | Success |
|---|---|---|
| `GET /` | none | HTML page |
| `GET /api/state` | none | `{version, loaded, diagnostics, experiment, active:{id,pin}\|null}` |
| `POST /api/load` | `{mode:"bundled"}` or `{mode:"files", train, test}` | state |
| `POST /api/reset` | `{}` | state |
| `POST /api/experiment` | `{version}` | state (with `experiment`) |
| `POST /api/release` | `{version}` | `{package, pin}` |
| `POST /api/activate` | `{package, pin}` | state |
| `POST /api/deactivate` | `{}` | state |
| `POST /api/predict` | `{activation, pixels[64 ints 0..16]}` | `{digit, trace}` |
| `POST /api/replay` | `{trace: "<trace JSON text>"}` | `{ok:true, digit, pin}` |

Status codes: 400 invalid input (`core` `ValueError`, bad JSON, bad pin or package); 403 host, origin or fetch-site refused; 404 unknown path; 409 stale `version` or `activation`, or nothing active; 411/413/415 body framing, size or type; 422 replay mismatch.

`pin` is the SHA-256 hex digest of the package bytes, computed by `app.py`; `core.verify(package, pin)` is expected to accept exactly that. Trace is `{v:1, pin, pixels, digit, digest}` where `digest = sha256(json([1, pin, pixels, digit]))`. It is deterministic and has no timestamp. Replay rejects any changed field, extra field, foreign pin, or digit that the active model does not reproduce.

## Limits

- **Concurrency:** each server instance runs at most 8 handler threads. Connections beyond that get an immediate `503 Service Unavailable` and are closed.
- **Timeout:** sockets time out after 6 seconds, so stalled or incomplete requests free their slot.
- **Headers:** duplicate `Content-Length`, `Content-Type`, `Host` or `Origin` headers are rejected with `400 ambiguous headers`.
- **Body size:** a `Content-Length` string longer than 9 characters is rejected with `413 body too large` before it is converted to an integer.
- **JSON input:** duplicate fields, `NaN`/`Infinity`, invalid UTF-8 and nesting deeper than 32 levels are rejected.
- **JSON output:** exact `Fraction` values are converted to `float` only when serialized. The model keeps exact arithmetic internally.

## Privacy and safety

Data stays in this process's memory and in files you export. There is no request logging, no telemetry, no external requests, and strict CSP (nonce-based, `default-src 'none'`). The server reads only its own fixed bundled files and `index.html`; clients cannot supply paths. Single user: state is global behind one lock, and versioned or activation-id checks stop stale requests from racing newer input. The pin is only as trustworthy as the channel you keep it in.

## Limits

Max 400 train and 200 test rows (enforced by `core`), 1 MiB request bodies, 6 s socket timeout, one active package, no persistence across restarts. Hand-drawn UI samples are illustrative and may be misclassified.

## Data license

`train.csv` (300 rows) and `test.csv` (100 rows) are subsets of the Optical Recognition of Handwritten Digits data: E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository, DOI 10.24432/C50P49, licensed CC BY 4.0. Changes: subsetting only.

## License

MIT License. Copyright (c) 2026 Project contributors. Authored with Claude Code.

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files, to deal in the software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies, subject to inclusion of this notice. The software is provided "as is", without warranty of any kind.
