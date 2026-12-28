# MIT License. Copyright (c) 2026 Project contributors.
"""Reliability evaluation for the stdlib ML workbench (Python 3.12, no numpy)."""
import math
import random
from collections import Counter

import backend as B

KA, KB = "shrunk_centroid", "diag_gaussian"
MODELS = (KA, KB)
MIN_ACC, MIN_ACCEPTED_ACC, MIN_COVERAGE = 0.65, 0.70, 0.5  # release gate
CONF_ERR = 0.9
BOOT_DRAWS, BOOT_SEED, MIN_BOOT_GROUPS = 2000, 20260, 10
EPS = 1e-12
NAMES = ("fit", "validation", "calibration", "test")


def _r(x):
    return x


def _components(splits):
    """Union rows with equal features or equal nonempty group; reject cross-split components."""
    rows, where = [], []
    for si, s in enumerate(splits):
        if not s:
            raise ValueError(f"empty split: {NAMES[si] if len(splits) == 4 else si}")
        for r in s:
            rows.append(r)
            where.append(si)
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}

    def link(key, i):
        j = seen.setdefault(key, i)
        if j != i:
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)

    for i, (_, feat, grp) in enumerate(rows):
        link(("f", tuple(feat)), i)
        if grp:
            link(("g", grp), i)
    owner, ids = {}, []
    for i in range(len(rows)):
        root = find(i)
        if owner.setdefault(root, where[i]) != where[i]:
            raise ValueError("leakage: a connected component (shared features or group) spans multiple splits")
        ids.append(root)
    out, k = [], 0
    for s in splits:
        out.append(ids[k:k + len(s)])
        k += len(s)
    return out


def _probs(lg, t):
    z = [x / t for x in lg]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]


def _nll(L, ys, t):
    tot = 0.0
    for lg, y in zip(L, ys):
        p = _probs(lg, t)[y] if y is not None else 0.0
        tot -= math.log(max(p, EPS))
    return tot / len(ys)


def _brier(L, ys, t):
    tot = 0.0
    for lg, y in zip(L, ys):
        tot += sum((q - (i == y)) ** 2 for i, q in enumerate(_probs(lg, t))) + (1 if y is None else 0)
    return tot / len(ys)


def _temperature(L, ys):
    best = None
    for t in B.grid:
        v = _nll(L, ys, t)
        if best is None or v < best[0]:
            best = (v, t)
    return best[1]


def _logits(fit, labels, sets):
    mean, scale, params = B.fit(fit, labels)
    return [{k: [B.scores(k, params[k], B.standardize(r[1], mean, scale)) for r in s] for k in MODELS}
            for s in sets]


def _correct(L, rows, labels):
    return [labels[max(range(len(l)), key=l.__getitem__)] == r[0] for l, r in zip(L, rows)]


def _acc(ok):
    return sum(ok) / len(ok)


def paired(groups, a, b):
    """Paired group bootstrap. a, b: per-row correctness. Returns (acc(b)-acc(a), [lo, hi])."""
    if not (len(groups) == len(a) == len(b)):
        raise ValueError("groups, a and b must have equal length")
    st = {}
    for g, x, y in zip(groups, a, b):
        s = st.setdefault(g, [0, 0, 0])
        s[0] += 1
        s[1] += bool(x)
        s[2] += bool(y)
    if len(st) < 2:
        raise ValueError("need at least 2 groups")
    cells = [st[g] for g in sorted(st, key=repr)]
    delta = (sum(c[2] for c in cells) - sum(c[1] for c in cells)) / sum(c[0] for c in cells)
    if len(cells) < MIN_BOOT_GROUPS:  # too few groups: report uninformative bounds, not false precision
        return delta, [-1.0, 1.0]
    rng = random.Random(BOOT_SEED)
    G, rg, ds = len(cells), range(len(cells)), []
    for _ in range(BOOT_DRAWS):
        n = d = 0
        for j in rng.choices(rg, k=G):
            c = cells[j]
            n += c[0]
            d += c[2] - c[1]
        ds.append(d / n)
    ds.sort()
    lo = ds[int(0.025 * (BOOT_DRAWS - 1))]
    hi = ds[math.ceil(0.975 * (BOOT_DRAWS - 1))]
    return (delta, [lo, hi])


def _resplit(pool, frac, seed):
    """Seeded grouped stratified fit/validation assignment keeping every class in both parts."""
    comp = _components([pool])[0]
    members = {}
    for i, c in enumerate(comp):
        members.setdefault(c, []).append(i)
    cnt = {c: Counter(pool[i][0] for i in m) for c, m in members.items()}
    total = Counter(r[0] for r in pool)
    need = {l: frac * n for l, n in total.items()}
    order = sorted(members)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda c: -len(members[c]))
    fitc, valc, val = Counter(total), Counter(), set()

    def safe(c):
        return all(fitc[l] - k >= 1 for l, k in cnt[c].items())

    def move(c):
        val.add(c)
        for l, k in cnt[c].items():
            fitc[l] -= k
            valc[l] += k

    for c in order:
        if safe(c) and sum(min(k, need[l] - valc[l]) for l, k in cnt[c].items()) > 0:
            move(c)
    for l in sorted(total):
        if valc[l] == 0:
            cand = [c for c in order if c not in val and l in cnt[c] and safe(c)]
            if not cand:
                raise ValueError(f"cannot resplit: class {l} needs at least 2 independent groups to appear in both parts")
            move(cand[0])
    f = [pool[i] for i, c in enumerate(comp) if c not in val]
    v = [pool[i] for i, c in enumerate(comp) if c in val]
    return f, v, frozenset(val)


def _repeats(fit, validation):
    pool = sorted([*fit, *validation], key=repr)
    frac = len(validation) / len(pool)
    seen, out = set(), []
    for attempt in range(60):
        f, v, key = _resplit(pool, frac, 2026000 + attempt)
        if key in seen:
            continue
        seen.add(key)
        labels = sorted({r[0] for r in f})
        (L,) = _logits(f, labels, [v])
        out.append({k: _r(_acc(_correct(L[k], v, labels))) for k in MODELS})
        if len(out) == 5:
            return out
    raise ValueError("fewer than 5 distinct grouped resplits are possible with these data")


def _point(conf, ok, t):
    kept = [o for c, o in zip(conf, ok) if t < 1 and c >= t]  # threshold 1 always abstains
    n = len(kept)
    return {"threshold": t, "coverage": _r(n / len(ok)), "risk": _r(1 - sum(kept) / n) if n else None}


def analyze(fit, validation, calibration, test, cutoff=0.65):
    if not 0 <= cutoff <= 1:
        raise ValueError("cutoff must be within [0, 1]")
    fit, validation, calibration, test = (list(s) for s in (fit, validation, calibration, test))
    gid = _components([fit, validation, calibration, test])[3]
    labels = sorted({r[0] for r in fit})
    idx = {l: i for i, l in enumerate(labels)}
    lv, lc, lt = _logits(fit, labels, [validation, calibration, test])
    ycal = [idx.get(r[0]) for r in calibration]
    yte = [idx.get(r[0]) for r in test]
    okv = {k: _correct(lv[k], validation, labels) for k in MODELS}
    okt = {k: _correct(lt[k], test, labels) for k in MODELS}
    accv = {k: _acc(okv[k]) for k in MODELS}
    acct = {k: _acc(okt[k]) for k in MODELS}
    cnt = Counter(r[0] for r in fit)
    top = max(cnt.values())
    maj = min(l for l, n in cnt.items() if n == top)
    base_v = _acc([r[0] == maj for r in validation])
    base_t = _acc([r[0] == maj for r in test])
    sel = KB if accv[KB] > accv[KA] else KA
    temps = {k: _temperature(lc[k], ycal) for k in MODELS}
    calib = {}
    for k in MODELS:
        t = temps[k]
        errs = sum(1 for l, ok in zip(lt[k], okt[k]) if not ok and max(_probs(l, t)) >= CONF_ERR)
        calib[k] = {"temperature": t,
                    "nll_before": _r(_nll(lt[k], yte, 1.0)), "nll_after": _r(_nll(lt[k], yte, t)),
                    "brier_before": _r(_brier(lt[k], yte, 1.0)), "brier_after": _r(_brier(lt[k], yte, t)),
                    "confident_errors": errs}
    delta, ci = paired(gid, okt[KA], okt[KB])
    conf = [max(_probs(l, temps[sel])) for l in lt[sel]]
    ok = okt[sel]
    ths = sorted({0.0, 1.0, float(cutoff)} | {i / 10 for i in range(1, 10)})
    curve = [_point(conf, ok, t) for t in ths]
    acc_i = [i for i, c in enumerate(conf) if cutoff < 1 and c >= cutoff]
    op_cov = len(acc_i) / len(ok)
    op_acc = sum(ok[i] for i in acc_i) / len(acc_i) if acc_i else None
    subgroups = []
    for lab in sorted({r[0] for r in test}):
        ii = [i for i, r in enumerate(test) if r[0] == lab]
        kept = [i for i in ii if cutoff < 1 and conf[i] >= cutoff]
        g = len({gid[i] for i in ii})
        subgroups.append({"label": lab, "n": len(ii), "groups": g,
                          "accuracy": _r(sum(ok[i] for i in ii) / len(ii)),
                          "coverage": _r(len(kept) / len(ii)),
                          "accepted_accuracy": _r(sum(ok[i] for i in kept) / len(kept)) if kept else None,
                          "warning": len(ii) < 20 or g < 10})
    reps = _repeats(fit, validation)
    test_groups = len(set(gid))
    reasons = []
    if accv[sel] < MIN_ACC:
        reasons.append(f"selected validation accuracy {accv[sel]:.3f} is below {MIN_ACC}")
    if acct[sel] < MIN_ACC:
        reasons.append(f"selected test accuracy {acct[sel]:.3f} is below {MIN_ACC}")
    if op_acc is None:
        reasons.append(f"no test examples accepted at cutoff {cutoff}")
    elif op_acc < MIN_ACCEPTED_ACC:
        reasons.append(f"accepted accuracy {op_acc:.3f} is below {MIN_ACCEPTED_ACC}")
    if op_cov < MIN_COVERAGE:
        reasons.append(f"coverage {op_cov:.3f} is below {MIN_COVERAGE}")
    warnings = []
    if test_groups < MIN_BOOT_GROUPS:
        warnings.append(f"only {test_groups} test groups: confidence interval reported as uninformative [-1, 1]")
    small = [s["label"] for s in subgroups if s["warning"]]
    if small:
        warnings.append(f"low-support subgroups (n<20 or <10 groups): {small}")
    flips = sum(1 for r in reps if (KB if r[KB] > r[KA] else KA) != sel)
    if flips >= 3:
        warnings.append(f"model selection unstable: {flips} of 5 grouped resplits prefer the other model")
    return {
        "selected": sel,
        "temperatures": temps,
        "accuracy": {"validation": {**{k: _r(accv[k]) for k in MODELS}, "baseline": _r(base_v)},
                     "test": {**{k: _r(acct[k]) for k in MODELS}, "baseline": _r(base_t)}},
        "delta": delta,
        "ci": ci,
        "test_groups": test_groups,
        "repeats": reps,
        "calibration": calib,
        "curve": curve,
        "operational": {"cutoff": cutoff, "coverage": _r(op_cov), "accuracy": _r(op_acc)},
        "subgroups": subgroups,
        "confident_errors": calib[sel]["confident_errors"],
        "gate": not reasons,
        "reasons": reasons,
        "warnings": warnings,
    }


class CompareMixin:
    def compare(self, b):
        self.fresh(b)
        e = self._need_exp()
        fit, validation, calibration, test = B.partitions(e["schema"], e["raw"], e["hold"], e["cutoff"])
        return {"comparison": analyze(fit, validation, calibration, test, cutoff=e["cutoff"])}
