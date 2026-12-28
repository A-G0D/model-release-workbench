# Safety notes

MIT License, Copyright (c) 2026 Project contributors.

## Hashes are not authentication
- The pin and the manifest hashes are integrity bindings. Anyone can build a model, a provenance string and a matching pin. A passing `pipeline.verify` shows the three parts are consistent, not that a trusted party produced them.
- Trust needs the pin to arrive out of band (a signed release or a value you recorded yourself). `activate` verifies the supplied detached pin on its own. Any manifest is only compared against hashes recomputed from the supplied strings, and the pin inside it is never trusted.
- Manifest hashes are plain SHA-256 of the UTF-8 strings. The pipeline's domain-separated pin is a different value.
- Only `digits-v2` and `wine-v2` activate. `digit-release-v1` carries raw data and is rejected.
- Activating a different schema than the loaded one needs `independent:true`.
- Failed activation, including a schema or pin mismatch after verification, leaves `active`, `trace` and `version` unchanged. Rollback reverifies the prior artifact before swapping and advances `version`.

## Trace privacy
- A redacted export has no feature values. It still reveals predictions, labels, abstentions, entry count, pin and schema, and timing if file times are kept.
- Each entry carries an HMAC commitment keyed with a random per-session secret that is never exported. It does not allow offline guessing of inputs, but it only proves anything against the same session.
- After a restart the key is gone. Redacted replay then works only with locally supplied inputs and compares recomputed results.
- Raw export needs both `raw:true` and `local_only:true`. It writes feature values to disk, so treat the file as sensitive: keep it off shared folders, sync clients and backups, and delete it after use. The panel makes consent one-shot.
- Trace data is a cap-64 volatile buffer, cleared on load, activate and rollback. Anything already downloaded stays on disk.
- Commitments and session ids are not signatures. Whoever holds a trace file can edit it and rewrite its session id, which only skips the commit check. Replay still recomputes each result.

## Replay semantics
- Replay checks the entry count, order (`i`), results, and the commitment when the session matches. Mismatches are returned as indices. A wrong pin raises `ValueError`.
Replay recomputes predictions from the supplied inputs and compares them to the recorded outputs by exact numeric equality of finite values, with no tolerance; only the int versus float representation is ignored, so 1 and 1.0 match but 1.0 and 1.0000001 do not. The redacted trace stores commitments that are bound to the same session that produced it, so a trace verifies only against its own session's count and identifiers, and altering the count, the session format, or even a confidence value by 1e-6 causes verification to fail. Because the trace does not retain raw inputs, explicit inputs must be supplied for every replay, including across restarts or on a fresh instance, and replay then only recomputes and rechecks the results; omitting inputs raises ValueError. A successful replay shows that the supplied inputs reproduce the recorded outputs and commitments, but it is not proof that they are the same inputs the original session received.
- Replay checks reproducibility. It does not prove the trace came from a real session.

## Operations
- All mixin methods assume the server's existing lock. `version` guards stale writers (409).
- There is no exactly-once guarantee. A client that retries after a timeout may apply an action twice. The version check turns most duplicates into 409s, but `predict` appends one entry per accepted call.
- `guards.check_headers` and `guards.bounded` run before JSON parsing. They reject duplicate sensitive headers, `Transfer-Encoding`, bad lengths, a non-JSON media type, bodies over 2 MiB, nesting over 24 and more than 100k tokens. The server must still check Host and Origin against loopback and require `X-Workbench-Token` on POST.
- Size caps are 128 KiB for the model and 32 KiB for provenance, applied before verification.
