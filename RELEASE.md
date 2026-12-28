# Release notes and runbook

License: MIT, Copyright (c) 2026 Project contributors. Ship a LICENSE file with the archive if the tree does not already have one.

**Status: nothing described here has been executed by the author of these files.** They were written without local access. Treat every expected result below as an expectation, not an observation.

## Contents added

| File | Purpose |
| --- | --- |
| `launch.py` | Starts the app via `workbench.main()`, independent of the current directory |
| `release_check.py` | Stdlib-only smoke tests on all three fixtures; writes nothing |
| `keyboard_check.py` | Optional Playwright keyboard and accessibility-heuristic check |
| `RELEASE.md` | This file |

## Placeholders to replace locally

The files use the names from the interface description; substitute the real ones before use:
`workbench`, `pipeline`, `custom`, `digits-v2`, `wine-v2`, `train.csv`, `test.csv`, `wine.data`, `seeds.csv`, and the selectors `#load`, `#compare-run`, `#compare-gate`, `#cut`, `#refuse`.

Also review `PASS_RE` / `FAIL_RE` in `keyboard_check.py`. They must match the real gate wording.

## Install (no dependencies)

1. Requires Python 3.12 or newer. No pip install, no network.
2. Copy or extract the project directory anywhere. Keep the directory free of stray modules such as `json.py`: running a script by path puts its directory first on `sys.path`, so such a file would shadow the standard library.
3. The fixtures must sit next to `release_check.py`, or set `RELEASE_DATA_DIR=/path/to/fixtures`.

## Launch

    python launch.py

Stop with Ctrl-C. The launcher changes into its own directory and prepends it to `sys.path`, so it can be started from anywhere (`python /path/to/launch.py`). The app should bind loopback only. That is `workbench`'s responsibility, so verify it, for example by checking the printed address.

## Checks

    python -B release_check.py          # standalone smoke tests, exit 0 on success
    python -B -m unittest discover      # existing unit tests, run from the project root
    BROWSER_PATH=/path/to/chromium python -B keyboard_check.py   # optional

- `-B` avoids writing `.pyc` files. The scripts also set this themselves.
- `release_check.py` and `keyboard_check.py` do not match unittest's default `test*.py` pattern, so `discover` does not collect them. Keep it that way, since the keyboard check needs a browser.
- Exit codes: `0` pass, `1` failure, `2` setup problem (import error, non-loopback server), `77` skipped (Playwright or Chromium unavailable).
- `keyboard_check.py` writes no files itself, but Chromium creates a temporary profile directory.

## What passing means

`release_check.py` prints, per fixture, accuracy, coverage and a majority-class baseline side by side. Baselines are computed from the data, not hard-coded:

- Digits: the training majority class applied to the 100 holdout rows.
- Wine: majority share of all 178 rows, which is 71/178, about 0.399. There is no holdout, so this is only a rough yardstick.
- Seeds: majority share of all 210 rows, about 0.333 if the classes are balanced (70 each).

The check requires accuracy above baseline and coverage above 0. It does not compare against a published benchmark. Also printed is `accuracy*coverage`, which treats abstentions as wrong, because accuracy over answered rows alone can flatter a model that abstains a lot.

Lifecycle assertions on Seeds, all using exact digest equality:

- Repeated predict returns the same digest.
- After each rejected action (bad op, wrong input size, corrupt activation, refusal), the active digest equals the original.
- After rollback, the digest equals the original.
- If retraining produces a byte-identical package, the recovery digest equals the original.

Each corrupt-activation case uses a fresh candidate, and an intact-package activation serves as a positive control. This is so a rejection cannot be blamed on a missing candidate.

## Distribution

    git status                      # must be clean; archives contain only committed files
    git archive --format=zip --prefix=NAME-VERSION/ -o ../NAME-VERSION.zip HEAD
    unzip -l ../NAME-VERSION.zip    # inspect contents
    shasum -a 256 ../NAME-VERSION.zip    # sha256sum on Linux

If the tree is not yet a git repository, run `git init`, add the files and commit first. Use `export-ignore` lines in `.gitattributes` to keep dev-only files out. Extract the archive into a new empty directory and run the checks there, from another directory, before publishing.

## Manual accessibility checklist

Automated results are heuristics. A person should go through these items:

- [ ] Unplug the mouse. Complete load, set cutoff, compare, refusal and compare again using the keyboard only.
- [ ] Focus order follows the visual and logical order. Nothing is skipped or trapped.
- [ ] The focus indicator is visible on every control against every background (also in dark mode and forced-colors mode).
- [ ] Every input has a visible label that is programmatically associated with it.
- [ ] With a screen reader (VoiceOver, NVDA or Orca), the gate result is announced without moving focus. Control names, roles and states are sensible.
- [ ] Gate pass/fail is conveyed by text, not only by colour.
- [ ] Text and control contrast was checked with a contrast tool.
- [ ] At 200% zoom and 400% zoom / 320 px width, content stays usable without two-dimensional scrolling for text.
- [ ] Error and refusal messages are understandable and reachable by keyboard.
- [ ] Safari and Firefox were spot-checked (the automated check covers headless Chromium only, and macOS Safari has its own Tab rules).

None of this amounts to a conformance claim. A formal accessibility evaluation needs a qualified reviewer.

## Failure recovery

| Symptom | Action |
| --- | --- |
| `launch.py`: cannot import `workbench` | Check that the placeholder was replaced and the file is in the same directory as `launch.py` |
| Port already in use | Find and stop the other process, or use the port option of `main()` if it has one |
| `release_check.py` exit 2 | Fix the imports of `pipeline` / `custom` |
| FAIL on a fixture row/column count | The fixture file is wrong, truncated, or has different delimiter/header handling. Compare with the UCI original |
| FAIL on digest unchanged after a rejected action | Real defect candidate. Active state was altered by a failed operation. Do not ship |
| FAIL on corrupt-activation rejected | Either activation does not verify the package or pin (defect), or failures are signalled in a way the check does not recognise (see critique) |
| Keyboard check exit 77 | Install Playwright, or set `BROWSER_PATH`. Skipped is not passed |
| Keyboard check stuck at compare | Gate text did not change within 60 s. Verify selectors and the PASS/FAIL patterns |
| App state looks wrong at runtime | Use the app's rollback operation to return to the previous active package, or restart. Confirm locally whether active state persists across restarts, as this is not covered here |

## Self-critique

The checks rest on assumptions that I could not verify and that you should confirm:

1. **Return shapes.** I assumed `custom()` returns dicts with the named keys (or sequences in the stated order, or a bare rev). `fld()` tolerates a few shapes, but a different structure will produce an exception, which is reported as a FAIL.
2. **Failure signalling.** "Rejected" means an exception or a dict with a truthy `error` or `ok: False`. If the app signals failure differently (a status string, or `None`), the safe-failure checks will fail even though the app is behaving safely.
3. **Rev handling.** I assumed `rev` is a counter threaded through train, package, activate and rollback (train receives the last active rev, starting at 0; package and activate receive the candidate's report rev; predict and rollback receive the active rev). A different rev model will break the lifecycle section.
4. **Digest semantics.** I assumed the digest depends on model and input, not on the rev counter. If it includes the rev, the rollback and recovery equalities will fail spuriously.
5. **Deterministic training** is assumed only in a conditional way (digests compared only when packages are byte-identical). Digits `evaluate` determinism is asserted outright and may be too strict if the evaluator uses unseeded randomness.
6. **Baseline comparison.** Accuracy over answered rows is compared with a baseline over all rows, which is not strictly like for like. The printed `accuracy*coverage` is there to help judge this. For Wine and Seeds, the internal evaluation split is invisible to the check, so the baseline is an approximation.
7. **Gate checks** use `rep['gate']` only for presence and for inequality between pass and refusal, because its representation is unknown. The browser check uses regexes whose defaults are guesses.
8. **Fixture formats.** Comma delimiter is assumed. Digits has no header, Wine's label is first, Seeds has a header with the label last, and labels are 0–9 or 1–3. Wine counts 59/71/48 and the 300/100/178/210 row counts are asserted as fixture-integrity checks.
9. **Selectors and element kinds.** `#refuse` may be a button, a checkbox or a text field. I handle those cases, but I guessed at its semantics. After any change to the page, re-confirm the flow.
10. **Accessibility heuristics** are shallow. The name computation is simplified, focus visibility looks only at outline and box-shadow, radio groups and inline-only event handlers are not understood, and nothing measures contrast, zoom or screen-reader output.
11. **Timing.** Waiting uses `networkidle` and text-change polling. A page that updates the gate text without changing it, or that is slow beyond 60 s, will time out.
12. **Process safety.** The scripts spawn no subprocesses and the browser check blocks non-loopback requests, but the guarantee that the production server binds loopback depends on `workbench`.

## Limitations

- Smoke tests, not a test suite. They do not cover concurrency, large inputs, persistence across restarts, or performance.
- Only headless Chromium is covered, and only with the keyboard flow described.
- Windows paths and consoles have not been considered.
- No dependency, licence or security audit was performed. Product code was not changed.
- Nothing has been run, so every line of the scripts may contain a mistake that a first execution would reveal.
