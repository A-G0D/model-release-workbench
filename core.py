"""Local-first digit ML release workbench. Python 3.12 standard library only.

SPDX-License-Identifier: MIT
Copyright (c) 2026 Project contributors. Implemented with Claude Code.

Data: subsets of UCI Optdigits, E. Alpaydin and C. Kaynak (1998),
UCI Machine Learning Repository, DOI 10.24432/C50P49, license CC BY 4.0.

Public API: diagnose, experiment, release, verify, predict. Every failure
on bad input raises ValueError.
"""
import hashlib
import json
import re
from fractions import Fraction

MAX_TRAIN, MAX_TEST = 400, 200
MAX_BYTES = 200_000
MAX_PACKAGE = 4_000_000
GATE = Fraction(7, 10)
_PIX = re.compile(r"0|[1-9]|1[0-6]")
_LAB = re.compile(r"[0-9]")
_GRP = re.compile(r"[A-Za-z0-9]{1,24}")
_PIN = re.compile(r"[0-9a-f]{64}")


def _h(s):
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def _digest(train, test):
    m = hashlib.sha256(b"digit-data-v1\n")
    for b in (train, test):
        m.update(b"%d:" % len(b))
        m.update(b)
    return m.hexdigest()


def _parse(data, limit):
    """Strict CSV: ASCII, 64 pixels (0..16, no leading zeros), digit, optional group."""
    if type(data) is not bytes or not data or len(data) > MAX_BYTES:
        raise ValueError("input must be non-empty bytes within the size limit")
    try:
        lines = data.decode("ascii").split("\n")
    except UnicodeDecodeError:
        raise ValueError("input must be ASCII") from None
    if lines[-1] == "":
        lines.pop()
    if not 1 <= len(lines) <= limit:
        raise ValueError("row count out of range")
    rows, width = [], None
    for line in lines:
        if line.endswith("\r"):
            line = line[:-1]
        f = line.split(",")
        if len(f) not in (65, 66) or width not in (None, len(f)):
            raise ValueError("bad or inconsistent column count")
        width = len(f)
        if not (all(_PIX.fullmatch(p) for p in f[:64]) and _LAB.fullmatch(f[64])
                and (len(f) == 65 or _GRP.fullmatch(f[65]))):
            raise ValueError("bad field")
        rows.append((tuple(int(p) for p in f[:64]), int(f[64]),
                     f[65] if len(f) == 66 else None))
    return rows


def _phash(r):
    return _h(",".join(map(str, r[0])))


def _rowhash(r):
    return _h(",".join(map(str, r[0])) + "|" + str(r[1]) + "|" + (r[2] or ""))


def _load(train, test):
    tr, te = _parse(train, MAX_TRAIN), _parse(test, MAX_TEST)
    if {_phash(r) for r in tr} & {_phash(r) for r in te}:
        raise ValueError("identical pixels in train and test (leakage)")
    if {r[2] for r in tr if r[2]} & {r[2] for r in te if r[2]}:
        raise ValueError("shared group id in train and test (leakage)")
    return tr, te


def _components(rows):
    """Transitive union of rows sharing exact pixels or a group id."""
    p = list(range(len(rows)))

    def find(i):
        while p[i] != i:
            p[i] = p[p[i]]
            i = p[i]
        return i

    seen = {}
    for i, r in enumerate(rows):
        keys = [("p", _phash(r))] + ([("g", r[2])] if r[2] else [])
        for k in keys:
            p[find(i)] = find(seen.setdefault(k, i))
    out = {}
    for i in range(len(rows)):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def _split(rows):
    """Order-independent, group-safe split; validation holds at most n//4 rows."""
    comps = sorted((_h("split-v1|" + min(_rowhash(rows[i]) for i in c)), c)
                   for c in _components(rows))
    target, val = len(rows) // 4, []
    for _, c in comps:
        if len(val) + len(c) <= target:
            val += c
    if not val:
        raise ValueError("cannot form a group-safe validation split")
    vs = set(val)
    return [i for i in range(len(rows)) if i not in vs], sorted(val)


def _fit(kind, rows):
    if kind == "knn":
        return {"kind": "knn", "rows": [[r[1], list(r[0])] for r in rows]}
    acc = {}
    for r in rows:
        c = acc.setdefault(r[1], [0, [0] * 64])
        c[0] += 1
        for k, v in enumerate(r[0]):
            c[1][k] += v
    return {"kind": "centroid",
            "classes": [{"label": l, "count": acc[l][0], "sum": acc[l][1]}
                        for l in sorted(acc)]}


def _predict(m, x):
    """Exact arithmetic; ties go to the lowest label."""
    if m["kind"] == "knn":
        return min((sum((a - b) ** 2 for a, b in zip(x, p)), l)
                   for l, p in m["rows"])[1]
    return min((Fraction(sum((c["count"] * a - s) ** 2
                             for a, s in zip(x, c["sum"])), c["count"] ** 2),
                c["label"]) for c in m["classes"])[1]


def _acc(m, rows):
    return Fraction(sum(_predict(m, r[0]) == r[1] for r in rows), len(rows))


def _run(train, test):
    tr, te = _load(train, test)
    fit, val = _split(tr)
    fr, vr = [tr[i] for i in fit], [tr[i] for i in val]
    v = {k: _acc(_fit(k, fr), vr) for k in ("centroid", "knn")}
    sel = "knn" if v["knn"] > v["centroid"] else "centroid"  # validation only
    model = _fit(sel, tr)                                    # refit all training
    ta = _acc(model, te)                                     # test touched last
    return {"tr": tr, "te": te, "fit": fit, "val": val, "validation": v,
            "selected": sel, "model": model, "test_accuracy": ta,
            "gate": v[sel] >= GATE and ta >= GATE,
            "data_sha256": _digest(train, test)}


def diagnose(train, test):
    tr, te = _load(train, test)
    bal = [0] * 10
    for r in tr:
        bal[r[1]] += 1
    dup = sum(len(x) - len({_phash(r) for r in x}) for x in (tr, te))
    return {"train_n": len(tr), "test_n": len(te),
            "groups": len(_components(tr)) + len(_components(te)),
            "duplicates": dup, "balance": bal,
            "data_sha256": _digest(train, test)}


def experiment(train, test):
    r = _run(train, test)
    return {"validation": r["validation"], "fit_n": len(r["fit"]),
            "val_n": len(r["val"]), "selected": r["selected"],
            "test_accuracy": r["test_accuracy"], "gate": r["gate"],
            "data_sha256": r["data_sha256"]}


def _canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def _frac(f):
    return "%d/%d" % (f.numerator, f.denominator)


def release(train, test):
    r = _run(train, test)
    if not r["gate"]:
        raise ValueError("quality gate failed; refusing to release")
    body = {
        "format": "digit-release-v1",
        "config": {"algorithms": ["centroid", "knn"], "gate": _frac(GATE),
                   "split": "group-hash-v1, validation <= floor(n/4)",
                   "tie": "lowest label"},
        "data": {"train": train.decode("ascii"), "test": test.decode("ascii")},
        "data_sha256": r["data_sha256"],
        "rows_sha256": _h("\n".join(_rowhash(x) for x in r["tr"]) + "\n--\n"
                          + "\n".join(_rowhash(x) for x in r["te"])),
        "split": {"fit": r["fit"], "val": r["val"]},
        "results": {"validation": {k: _frac(v) for k, v in r["validation"].items()},
                    "selected": r["selected"],
                    "test_accuracy": _frac(r["test_accuracy"]), "gate": True},
        "model": r["model"],
    }
    body["fingerprint"] = hashlib.sha256(_canon(body)).hexdigest()
    return _canon(body)


_TOKEN = object()


class _Verified:
    __slots__ = ("_t", "_m")

    def __init__(self, token, model):
        if token is not _TOKEN:
            raise ValueError("use core.verify to obtain a verified object")
        self._t, self._m = token, model


def verify(package, pin):
    """Rebuild the whole release from the embedded data; require byte equality."""
    if type(package) is not bytes or len(package) > MAX_PACKAGE:
        raise ValueError("package must be bytes within the size limit")
    if type(pin) is not str or not _PIN.fullmatch(pin):
        raise ValueError("pin must be 64 lowercase hex characters")
    try:
        obj = json.loads(package.decode("ascii"))
        rebuilt = release(obj["data"]["train"].encode("ascii"),
                          obj["data"]["test"].encode("ascii"))
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise ValueError("malformed or non-reproducible package") from None
    if obj.get("fingerprint") != pin or rebuilt != package:
        raise ValueError("pin mismatch or package differs from reconstruction")
    return _Verified(_TOKEN, json.loads(rebuilt)["model"])


def predict(verified, pixels):
    if type(verified) is not _Verified or verified._t is not _TOKEN:
        raise ValueError("not a verified object")
    if (type(pixels) is not list or len(pixels) != 64
            or not all(type(p) is int and 0 <= p <= 16 for p in pixels)):
        raise ValueError("pixels must be a list of 64 ints in 0..16")
    return _predict(verified._m, pixels)
