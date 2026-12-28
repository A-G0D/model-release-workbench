# Release Workbench v2 Guide

MIT License. Copyright (c) 2026 Project contributors. Authored by Claude Code.
Python 3.12, standard library plus `pipeline` only. v1 is retained separately.

## Commands

    python3 workbench.py --port 8765     # then open http://127.0.0.1:8765/
    python3 -m unittest -v test_studio   # loopback tests, synthetic data, offline

`workbench.py` imports `Server` and `strict_json` from `app`.

## Basics

1. **Experiment.** Pick `digits-v2` (train file plus required test file) or `wine-v2` (single file). Use bundled data or choose local CSVs. Bundled files are read from `{train.csv,test.csv}` and `wine.data`; if absent, the Bundled option is disabled. Set the cutoff (0 to 1) and load. "Refusal demo (1.0)" re-evaluates at cutoff 1 so you can watch the gate refuse.
2. **Results.** Class balance, validation comparison, selected model, temperature, held-out accuracy, accepted accuracy, coverage, and the gate verdict with reasons.
3. **Release.** Package (only when the gate passes), then download model, provenance and pin as three separate files. Activate the packaged release, or upload all three files. Every activation goes through `pipeline.verify`.
4. **Predict.** Edit features (sample values are drawn from the loaded data or built-in defaults); the answer is a label or an abstention. Export the trace, and replay it: every entry is recomputed by the active model and compared, so edited traces show mismatches. A trace is bound to the pin and carries no model material.

## Safeguards

- Any data or cutoff change, or a new load, invalidates the active model, packaged release and live trace. Activation also starts a fresh trace.
- Each request carries a state version; a stale one is rejected with 409 and the page refreshes.
- Activation while an experiment is loaded must match its data hash. Tick "Independent" for fresh activation; the pin is still verified.
- The data hash is read from the verified provenance (or model) `data_sha256`; if it is missing, in-context activation is refused.
- Server binds 127.0.0.1 only; Host and Origin are checked; POSTs need a per-run token header, JSON content type and a 2 MB body limit. The page has no external assets, a nonce-based CSP, and renders all data as text.

## Privacy and limits

## Limits

- **Raw input is local-only.** Raw inputs live in volatile session memory, a rolling window of the last 64 entries. They are never persisted and are lost on restart.
- **Exports are redacted by default.** Raw inputs are included only when explicitly requested.
- **Hashes are not authentication.** Commit hashes detect accidental change or mismatch. They do not prove who produced a trace.
- **Cross-session verification proves less.** Recomputing a trace from another session with resupplied inputs shows the results are consistent with those inputs. It does not prove the inputs are the originals.
- **`digit-release-v1` is incompatible.** It has no normalization calibration, so activation fails with an explicit error. The original artifact is untouched. Retrain locally.
- **Rollback.** Rollback restores the previous distinct verified artifact.
- **No automatic migration.** Legacy artifacts are never converted or re-labelled.

- Nothing leaves your machine: no network calls, no telemetry. Data lives in server memory only and vanishes on exit; files are written only by your browser downloads.
- Live traces retain features in memory. Default exports omit them.
- One shared state per server process, no authentication beyond loopback and the token; do not expose the port. Trace limit is 64 entries.
- The workbench measures and verifies; it does not certify real-world fitness. Small public datasets give noisy estimates.

## Data credit

- Optdigits: E. Alpaydin, C. Kaynak (1998), UCI, CC BY 4.0, DOI 10.24432/C50P49.
- Wine: S. Aeberhard, M. Forina (1991), UCI, CC BY 4.0, DOI 10.24432/C5PC7J.
