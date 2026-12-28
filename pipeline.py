"""Offline ML release workbench v2 (Python 3.12, standard library only).

MIT License, Copyright (c) 2026 Project contributors.
Authored by Claude Code.
Data: UCI Optdigits (Alpaydin & Kaynak 1998, DOI 10.24432/C50P49) and
UCI Wine (Aeberhard & Forina 1991, DOI 10.24432/C5PC7J), both CC BY 4.0.
"""
import hashlib
import hmac
import json
import math
import re

MAX_ROWS, MAX_BYTES, CLIP = 500, 1_000_000, 10.0
GRID = [2.0 ** (k / 2) for k in range(-4, 13)]
GATE = {"validation": 0.65, "test": 0.65, "accepted": 0.70, "coverage": 0.50}
SHRINK_K, VAR_K, VAR_FLOOR = 5.0, 4.0, 0.05
MODELS = ("shrunk_centroid", "diag_gaussian")
SCHEMAS = {
    "digits-v2": dict(nf=64, lo=0, hi=16, ints=True, labels=range(10), rows=300, hold=100,
                      first=False, ratios=(0.6, 0.2, 0.2),
                      src="UCI Optdigits, Alpaydin & Kaynak 1998, DOI 10.24432/C50P49, CC BY 4.0"),
    "wine-v2": dict(nf=13, lo=-1e6, hi=1e6, ints=False, labels=range(1, 4), rows=178, hold=None,
                    first=True, ratios=(0.5, 0.15, 0.15, 0.2),
                    src="UCI Wine, Aeberhard & Forina 1991, DOI 10.24432/C5PC7J, CC BY 4.0"),
}
_INT = re.compile(r"[0-9]{1,3}", re.A)
_FLT = re.compile(r"-?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.A)
_GRP = re.compile(r"[A-Za-z0-9]{1,32}", re.A)
_HEX = re.compile(r"[0-9a-f]{64}", re.A)
_TOKEN = object()


def _canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _h(b):
    return hashlib.sha256(b).hexdigest()


def _isint(v):
    return type(v) is int


def _isnum(v, lo, hi):
    return type(v) in (int, float) and lo <= v <= hi  # NaN fails; inf is out of range


def _need(c, msg):
    if not c:
        raise ValueError(msg)


def _cfg(schema, cutoff):
    return _h(_canon({"v": 2, "schema": schema, "ratios": list(SCHEMAS[schema]["ratios"]), "grid": GRID,
                      "gate": GATE, "clip": CLIP, "shrink_k": SHRINK_K, "var_k": VAR_K,
                      "var_floor": VAR_FLOOR, "cutoff": cutoff}).encode())


def _pin(ms, ps):
    return _h(b"pin-v2\0" + bytes.fromhex(_h(ms.encode())) + bytes.fromhex(_h(ps.encode())))


def _parse(sc, raw, count):
    _need(type(raw) is bytes and len(raw) <= MAX_BYTES, "input must be bytes <= 1 MB")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise ValueError("non-ASCII input") from None
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    _need(len(lines) == count, f"expected {count} rows, got {len(lines)}")
    nf, rows, grouped = sc["nf"], [], None
    for n, ln in enumerate(lines, 1):
        f = (ln[:-1] if ln.endswith("\r") else ln).split(",")
        g = len(f) - nf - 1
        _need(g in (0, 1) and grouped in (None, g), f"row {n}: bad field count")
        grouped = g
        _need(not g or _GRP.fullmatch(f[-1]), f"row {n}: bad group id")
        body = f[:nf + 1]
        lab = body.pop(0) if sc["first"] else body.pop()
        _need(_INT.fullmatch(lab) and int(lab) in sc["labels"], f"row {n}: bad label")
        feats = []
        for t in body:
            _need((_INT if sc["ints"] else _FLT).fullmatch(t), f"row {n}: bad number")
            v = float(t)
            _need(sc["lo"] <= v <= sc["hi"], f"row {n}: value out of range")
            feats.append(v)
        rows.append((int(lab), tuple(feats), f[-1] if g else None))
    return rows, bool(grouped)


def _rdig(r):
    return _h(repr(r).encode())


def _split(rows, ratios):
    """Deterministic, order-independent, stratified split keeping group/equal-feature components whole."""
    par = list(range(len(rows)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    seen = {}
    for i, (_, x, g) in enumerate(rows):
        for k in [("f", x)] + ([("g", g)] if g is not None else []):
            par[find(i)] = find(seen.setdefault(k, i))
    comps = {}
    for i in range(len(rows)):
        comps.setdefault(find(i), []).append(i)
    dig = [_rdig(r) for r in rows]
    comps = sorted(comps.values(), key=lambda c: (-len(c), _h("".join(sorted(dig[i] for i in c)).encode())))
    labels = sorted({r[0] for r in rows})
    tot = {l: sum(1 for r in rows if r[0] == l) for l in labels}
    out, asg = [[] for _ in ratios], [{l: 0 for l in labels} for _ in ratios]
    for c in comps:
        cnt = {}
        for i in c:
            cnt[rows[i][0]] = cnt.get(rows[i][0], 0) + 1

        def score(s):
            return sum(n * (ratios[s] * tot[l] - asg[s][l]) / max(ratios[s] * tot[l], 1.0)
                       for l, n in cnt.items())

        s = max(range(len(ratios)), key=lambda s: (score(s), -s))
        out[s] += c
        for l, n in cnt.items():
            asg[s][l] += n
    for o in out:
        _need({rows[i][0] for i in o} == set(labels), "cannot keep every label in every split")
    return [sorted(o) for o in out], len(comps)


def _z(x, mean, scale):
    return [max(-CLIP, min(CLIP, (x[j] - mean[j]) / scale[j])) for j in range(len(mean))]


def _fit(fit, labels):
    """Standardiser and both classifiers use fit rows only."""
    n, D = len(fit), len(fit[0][1])
    mean = [math.fsum(r[1][j] for r in fit) / n for j in range(D)]
    sd = [math.sqrt(math.fsum((r[1][j] - mean[j]) ** 2 for r in fit) / n) for j in range(D)]
    avg = math.fsum(sd) / D
    _need(avg > 1e-12, "degenerate features")
    scale = [max(s, 0.1 * avg) for s in sd]  # floor protects zero/rare-variance columns
    cls, within = [], 0.0
    for l in labels:
        zs = [_z(r[1], mean, scale) for r in fit if r[0] == l]
        k = len(zs)
        m = [math.fsum(z[j] for z in zs) / k for j in range(D)]
        v = [math.fsum((z[j] - m[j]) ** 2 for z in zs) / k for j in range(D)]
        within += k * math.fsum(v)
        cls.append((k, m, v))
    a = {"class_mean": [[k / (k + SHRINK_K) * x for x in m] for k, m, _ in cls],
         "s2": max(within / (n * D), 1e-3)}
    b = {"class_mean": [m for _, m, _ in cls],
         "class_var": [[max(VAR_FLOOR, (k * q + VAR_K) / (k + VAR_K)) for q in v] for k, _, v in cls],
         "log_prior": [math.log(k / n) for k, _, _ in cls]}
    return mean, scale, {"shrunk_centroid": a, "diag_gaussian": b}


def _logits(kind, p, z):
    if kind == "shrunk_centroid":
        return [-math.fsum((a - b) ** 2 for a, b in zip(z, m)) / (2 * p["s2"]) for m in p["class_mean"]]
    return [lp - 0.5 * math.fsum((a - m) ** 2 / v + math.log(v) for a, m, v in zip(z, mu, vr))
            for lp, mu, vr in zip(p["log_prior"], p["class_mean"], p["class_var"])]


def _probs(lg, T):
    s = [x / T for x in lg]
    mx = max(s)
    e = [math.exp(x - mx) for x in s]
    t = math.fsum(e)
    return [x / t for x in e]


def _decide(m, x):
    p = _probs(_logits(m["kind"], m["params"], _z(x, m["mean"], m["scale"])), m["temperature"])
    i = max(range(len(p)), key=p.__getitem__)
    return m["labels"][i], p[i]


def _abstain(conf, cutoff):
    return cutoff >= 1.0 or conf < cutoff


def _run(schema, raw, holdout, cutoff, parts_only=False):
    sc = SCHEMAS.get(schema) if type(schema) is str else None
    _need(sc is not None, "unknown schema")
    _need(type(cutoff) in (int, float) and 0.0 <= cutoff <= 1.0, "cutoff must be a number in [0, 1]")
    cutoff = float(cutoff)
    _need((holdout is None) != bool(sc["hold"]), "holdout required" if sc["hold"] else "holdout not allowed")
    rows, g1 = _parse(sc, raw, sc["rows"])
    labels = sorted({r[0] for r in rows})
    _need(len(labels) >= 2, "need at least two labels")
    hr = []
    if holdout is not None:
        hr, g2 = _parse(sc, holdout, sc["hold"])
        _need(g1 == g2, "group column present in only one file")
        tf, tg = {r[1] for r in rows}, {r[2] for r in rows if r[2]}
        _need(not any(r[1] in tf or (r[2] and r[2] in tg) for r in hr), "holdout overlaps training data")
        _need({t[0] for t in hr} == set(labels), "holdout label coverage mismatch")
    _need(len(rows) + len(hr) <= MAX_ROWS, "too many rows")
    parts, ncomp = _split(rows, sc["ratios"])
    sets = [[rows[i] for i in p] for p in parts] + ([hr] if hr else [])
    if parts_only:
        return tuple(sets)
    fit, val, cal, test = sets
    mean, scale, params = _fit(fit, labels)

    def mk(kind, T=1.0):
        return {"format": "model-v2", "schema": schema, "kind": kind, "labels": labels, "mean": mean,
                "scale": scale, "params": params[kind], "temperature": T, "cutoff": cutoff}

    validation = {k: sum(_decide(mk(k), r[1])[0] == r[0] for r in val) / len(val) for k in MODELS}
    sel = max(MODELS, key=lambda k: validation[k])
    zs = [(_logits(sel, params[sel], _z(r[1], mean, scale)), labels.index(r[0])) for r in cal]

    def nll(T):
        t = 0.0
        for lg, y in zs:
            s = [x / T for x in lg]
            mx = max(s)
            t += math.log(math.fsum(math.exp(x - mx) for x in s)) + mx - s[y]
        return t / len(zs)

    T = min(GRID, key=nll)
    model = mk(sel, T)
    res = [_decide(model, r[1]) for r in test]
    ok = [l == r[0] for (l, _), r in zip(res, test)]
    acc = [not _abstain(c, cutoff) for _, c in res]
    na = sum(acc)
    tacc = sum(ok) / len(test)
    aacc = sum(o and a for o, a in zip(ok, acc)) / na if na else None
    cov = na / len(test)
    reasons = []
    if validation[sel] < GATE["validation"]:
        reasons.append("validation accuracy below 0.65")
    if tacc < GATE["test"]:
        reasons.append("test accuracy below 0.65")
    if aacc is None or aacc < GATE["accepted"]:
        reasons.append("accepted accuracy below 0.70")
    if cov < GATE["coverage"]:
        reasons.append("coverage below 0.50")
    h = hashlib.sha256()
    for part in (schema.encode(), raw, holdout or b""):
        h.update(len(part).to_bytes(8, "big") + part)
    bal = {}
    for r in rows + hr:
        bal[str(r[0])] = bal.get(str(r[0]), 0) + 1
    rep = {"schema": schema, "data_sha256": h.hexdigest(),
           "counts": dict(zip(("fit", "validation", "calibration", "test"), map(len, sets))),
           "groups": ncomp, "balance": bal, "validation": validation, "selected": sel, "temperature": T,
           "cutoff": cutoff, "test_accuracy": tacc, "accepted_accuracy": aacc, "coverage": cov,
           "gate": not reasons, "reasons": reasons}
    split = _h(_canon([sorted(_rdig(r) for r in s) for s in sets]).encode())
    return rep, {"model": model, "split_sha256": split}


def evaluate(schema, raw, holdout=None, cutoff=0.65):
    return _run(schema, raw, holdout, cutoff)[0]


def release(schema, raw, holdout=None, cutoff=0.65):
    rep, core = _run(schema, raw, holdout, cutoff)
    _need(rep["gate"], "release refused: " + "; ".join(rep["reasons"]))
    ms = _canon(core["model"])
    prov = {"format": "provenance-v2", "source": SCHEMAS[schema]["src"], "split_sha256": core["split_sha256"],
            "config_sha256": _cfg(schema, rep["cutoff"]), "model_sha256": _h(ms.encode()), **rep}
    ps = _canon(prov)
    return ms, ps, _pin(ms, ps)


def _loads(s):
    def pairs(kv):
        d = dict(kv)
        _need(len(d) == len(kv), "duplicate key")
        return d

    def const(c):
        raise ValueError("non-finite constant")

    try:
        o = json.loads(s, object_pairs_hook=pairs, parse_constant=const)
    except RecursionError:
        raise ValueError("too deeply nested") from None
    _need(_canon(o) == s, "not canonical JSON")
    return o


def _vec(v, n, lo, hi):
    return type(v) is list and len(v) == n and all(_isnum(x, lo, hi) for x in v)


_MK = {"format", "schema", "kind", "labels", "mean", "scale", "params", "temperature", "cutoff"}
_PK = {"format", "source", "split_sha256", "config_sha256", "model_sha256", "schema", "data_sha256",
       "counts", "groups", "balance", "validation", "selected", "temperature", "cutoff",
       "test_accuracy", "accepted_accuracy", "coverage", "gate", "reasons"}


class _Verified:
    __slots__ = ("_m",)

    def __init__(self, m, tok=None):
        if tok is not _TOKEN:
            raise TypeError("use verify()")
        self._m = m


def _verify(model, prov, pin):
    _need(all(type(s) is str for s in (model, prov, pin)), "arguments must be str")
    _need(len(model) <= MAX_BYTES and len(prov) <= MAX_BYTES, "artifact too large")
    _need(_HEX.fullmatch(pin) and hmac.compare_digest(pin, _pin(model, prov)), "pin mismatch")
    m, p = _loads(model), _loads(prov)
    _need(type(m) is dict and type(p) is dict and set(m) == _MK and set(p) == _PK, "bad keys")
    _need(type(m["schema"]) is str and m["schema"] in SCHEMAS and p["schema"] == m["schema"], "bad schema")
    _need(m["format"] == "model-v2" and p["format"] == "provenance-v2", "bad format")
    sc = SCHEMAS[m["schema"]]
    D, L = sc["nf"], m["labels"]
    _need(type(L) is list and 2 <= len(L) <= len(sc["labels"]) and all(_isint(x) and x in sc["labels"] for x in L)
          and L == sorted(set(L)), "bad labels")
    K = len(L)
    _need(_vec(m["mean"], D, sc["lo"], sc["hi"]) and _vec(m["scale"], D, 1e-13, 1e6), "bad standardiser")
    kind, q = m["kind"], m["params"]
    _need(kind in MODELS and type(q) is dict, "bad kind")
    _need(set(q) == ({"class_mean", "s2"} if kind == MODELS[0] else {"class_mean", "class_var", "log_prior"}),
          "bad params")
    cm = q["class_mean"]
    _need(type(cm) is list and len(cm) == K and all(_vec(r, D, -CLIP, CLIP) for r in cm), "bad class means")
    if kind == MODELS[0]:
        _need(_isnum(q["s2"], 1e-3, 1e3), "bad s2")
    else:
        cv = q["class_var"]
        _need(type(cv) is list and len(cv) == K and all(_vec(r, D, VAR_FLOOR, 1e3) for r in cv), "bad variances")
        _need(_vec(q["log_prior"], K, -1e3, 0.0) and abs(math.fsum(math.exp(x) for x in q["log_prior"]) - 1) < 1e-9,
              "bad priors")
    T = m["temperature"]
    _need(_isnum(T, 0.1, 100) and any(math.isclose(T, g, rel_tol=1e-12) for g in GRID), "bad temperature")
    _need(_isnum(m["cutoff"], 0, 1) and p["cutoff"] == m["cutoff"] and p["temperature"] == T, "config mismatch")
    tot = sc["rows"] + (sc["hold"] or 0)
    c, v, b = p["counts"], p["validation"], p["balance"]
    _need(type(c) is dict and set(c) == {"fit", "validation", "calibration", "test"}
          and all(_isint(x) and 1 <= x <= MAX_ROWS for x in c.values()) and sum(c.values()) == tot
          and (not sc["hold"] or c["test"] == sc["hold"]), "bad counts")
    _need(type(b) is dict and set(b) <= {str(l) for l in sc["labels"]}
          and all(_isint(x) and x > 0 for x in b.values()) and sum(b.values()) == tot, "bad balance")
    _need(_isint(p["groups"]) and 1 <= p["groups"] <= tot, "bad groups")
    _need(type(v) is dict and set(v) == set(MODELS) and all(_isnum(x, 0, 1) for x in v.values()), "bad validation")
    _need(p["selected"] == kind and v[kind] == max(v.values()), "bad selection")
    ta, aa, cov = p["test_accuracy"], p["accepted_accuracy"], p["coverage"]
    _need(_isnum(ta, 0, 1) and _isnum(aa, 0, 1) and _isnum(cov, 0, 1), "bad metrics")
    _need(v[kind] >= GATE["validation"] and ta >= GATE["test"] and aa >= GATE["accepted"]
          and cov >= GATE["coverage"] and p["gate"] is True and p["reasons"] == [], "gate not satisfied")
    _need(all(type(p[k]) is str and _HEX.fullmatch(p[k]) for k in ("data_sha256", "split_sha256")), "bad hash")
    _need(p["config_sha256"] == _cfg(m["schema"], m["cutoff"]), "config fingerprint mismatch")
    _need(p["model_sha256"] == _h(model.encode()) and p["source"] == sc["src"], "provenance mismatch")
    return _Verified(m, _TOKEN)


def verify(model, provenance, pin):
    try:
        return _verify(model, provenance, pin)
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError, RecursionError) as e:
        raise ValueError(f"malformed artifact: {type(e).__name__}") from None


def predict(verified, x):
    _need(type(verified) is _Verified, "not a verified object")
    m = verified._m
    sc = SCHEMAS[m["schema"]]
    _need(type(x) is list and len(x) == sc["nf"] and all(_isnum(v, sc["lo"], sc["hi"]) for v in x),
          "bad feature vector")
    label, conf = _decide(m, x)
    ab = _abstain(conf, m["cutoff"])
    return {"label": None if ab else label, "confidence": conf, "abstain": ab}
