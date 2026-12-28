# Review: test_reliability.py


## Assumptions the contract leaves open
Each of these may need a one-line fix in the test if the implementation differs.
- `make_server(port=0)` returns an `http.server`-style object with `server_address`, `serve_forever`, `shutdown` and `server_close`.
- `package`, `export` and `replay` responses carry `model`/`provenance`/`pin`/`manifest`, `trace` and `replay` at top level. The `package` response may also wrap them in a `package` key.
- Request key names: `inputs` for replay inputs, `raw` and `local_only` for export. `package` takes only `version`.
- `state.active.pin` equals the package's detached `pin`.
- Packages built on one server instance activate on a fresh instance. Each test uses a new server, and packages are built once in `setUpModule`.
- Activating a different pin, rolling back, or loading leaves no trace entries from the previous pin. The contract states this only for `load`. The tests treat it as the meaning of "no trace bleed".
- Cross-schema activation without `independent:true` is rejected with 422.
- Tampered packages and manifests return 422, not 400. Malformed JSON and invalid bytes return 400.
- Header failures (token, Origin, content type) return some 4xx. The exact code is unspecified.
- A `predict` that hits a stale version returns 409, and one past the trace cap returns 200 or 422.

## Known limitations of the tests
- Black-box only. They cannot show that rollback re-verifies the older snapshot. They check only that the snapshot is usable and correctly pinned after intervening predictions and rejected activations. A real re-verification test needs an internal hook or a corrupted stored snapshot.
- Races are probabilistic. A barrier releases both threads together but does not force an interleaving. Assertions are written as invariants over all legal orderings (old pin or 409, exactly one 200). A pass does not prove the lock is correct. A fail is real.
- The 413 check sends the declared `Content-Length` with no body, to avoid connection-reset flakiness. A server that only enforces the limit while reading the body would hang until the 30 s guard and fail.
- Not covered: `source:"release"`, `cutoff` values other than 0.65, and numeric range limits for `x` (for example digit values above 16). Also not covered: NaN/Inf, unknown routes, HTTP methods other than GET and POST, and Host-header (DNS-rebinding) checks.
- The volatile live-input bound for redacted replay (eviction after the cap, or after `load`) is not tested directly. Only explicit `inputs` and live replay within the cap are checked.
- Replay tampering covers `result` and `pin` only. It does not cover `mode` flips, dropped, reordered or duplicated entries, or raw `x` edits.
- The cap-64 test makes about 66 predictions. CPU load is mild, but it is the heaviest single test.

## Adversarial assumptions
- The attacker is a local process or a web page in the user's browser. It can forge Origin, send raw bytes, and omit or duplicate headers. It does not hold the session token, except in the stale-client cases.
- Package content is untrusted: swapped halves, mutated hashes, wrong schema labels, and the incompatible v1 raw-data release.
- Clients may be stale or concurrent, so every state transition must go through the version guard.
- Request smuggling is modelled by conflicting, duplicate, malformed or chunked length headers. The test checks that the body is not executed, using unchanged `version` and `trace`.
- Out of scope: memory exhaustion, slow-loris, DoS, filesystem side effects, and the correctness of the model or pipeline hashes. The test relies on the existing pipeline for the last of these.
- "No guarantees of exactly once" is respected. The tests never assert that a retry is safe, only that a version token admits at most one winner per version.
