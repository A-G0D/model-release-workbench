#!/usr/bin/env python3
"""Independent release smoke tests. Standard library only; reads fixtures, writes nothing.

Run: python -B release_check.py
Exit codes: 0 all checks passed, 1 at least one check failed, 2 setup problem.
Optional: RELEASE_DATA_DIR=<dir> if the fixtures are not next to this script.
Passing means "smoke-level sane", not "model is good". See RELEASE.md.
MIT License - Copyright (c) 2026 Project contributors
"""
import sys
sys.dont_write_bytecode = True  # keep the check read-only
import csv, io, json, math, os, traceback
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("RELEASE_DATA_DIR") or HERE)
sys.path.insert(0, str(HERE))
CUT = 0.65
FIX = {"train": "train.csv", "hold": "test.csv", "wine": "wine.data", "seeds": "seeds.csv"}
FAILS = []


def check(name, cond, detail=""):
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", name, " -- %s" % (detail,) if detail != "" else ""))
    if not cond:
        FAILS.append(name)
    return bool(cond)


def read(key):
    return (DATA / FIX[key]).read_bytes()


def load(raw, label_idx, header=False):
    """Parse CSV bytes/str -> (header, features, int labels, width). Strict: ragged rows give empty output."""
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw
    body = [r for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    hdr = body.pop(0) if header and body else None
    w = len(body[0]) if body else 0
    X, y = [], []
    if body and all(len(r) == w for r in body):
        for r in body:
            X.append([float(v) for i, v in enumerate(r) if i != label_idx % w])
            y.append(int(float(r[label_idx])))
    return hdr, X, y, w


def sanity(tag, X, y, w, n, width, labels, rng=None):
    cnt = Counter(y)
    check("%s: %d rows" % (tag, n), len(y) == n, "got %d" % len(y))
    check("%s: %d columns incl. label" % (tag, width), w == width, "got %d" % w)
    check("%s: labels within %s and >=2 classes" % (tag, sorted(labels)),
          set(cnt) <= labels and len(cnt) >= 2, dict(sorted(cnt.items())))
    flat = [v for r in X for v in r]
    check("%s: features finite%s" % (tag, " and within %s" % (rng,) if rng else ""),
          bool(flat) and all(math.isfinite(v) and (not rng or rng[0] <= v <= rng[1]) for v in flat))
    return cnt


def unit(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0 <= v <= 1


def metrics(tag, r, base, how):
    ok = isinstance(r, dict) and unit(r.get("test_accuracy")) and unit(r.get("coverage"))
    check("%s: test_accuracy and coverage are numbers in [0,1]" % tag, ok, "" if ok else repr(r)[:100])
    if not ok:
        return
    a, c = r["test_accuracy"], r["coverage"]
    print("  %s: accuracy=%.4f coverage=%.4f | majority baseline=%.4f (%s) | delta=%+.4f | accuracy*coverage=%.4f"
          % (tag, a, c, base, how, a - base, a * c))
    print("    (accuracy is presumably over answered rows only; accuracy*coverage treats abstentions as wrong)")
    check("%s: accuracy beats majority baseline" % tag, a > base)
    check("%s: coverage > 0" % tag, c > 0)


def fld(res, name, idx=0):
    """Tolerate dict / sequence / bare-scalar return shapes (interface is only loosely specified)."""
    if isinstance(res, dict):
        return res[name]
    if isinstance(res, (list, tuple)):
        return res[idx]
    return res


def fails(fn):
    """(True, why) if fn raises Exception or returns an error-shaped dict."""
    try:
        res = fn()
    except Exception as e:
        return True, "raised %s" % type(e).__name__
    if isinstance(res, dict) and (res.get("error") or res.get("ok") is False):
        return True, "error result"
    return False, "returned %r" % str(res)[:60]


def section(title, fn, *args):
    print("\n== " + title)
    try:
        return fn(*args)
    except Exception:
        FAILS.append(title + " (exception)")
        print("  [FAIL] unexpected exception:")
        traceback.print_exc(limit=-3, file=sys.stdout)
        return None


def sec_digits(evaluate):
    raw, hold = read("train"), read("hold")
    _, X, y, w = load(raw, -1)
    _, Xh, yh, wh = load(hold, -1)
    sanity("digits train", X, y, w, 300, 65, set(range(10)), (0, 16))
    sanity("digits holdout", Xh, yh, wh, 100, 65, set(range(10)), (0, 16))
    maj = Counter(y).most_common(1)[0][0]
    base = sum(v == maj for v in yh) / len(yh)
    r = evaluate("digits-v2", raw, hold, CUT)
    metrics("digits", r, base, "train-majority class %d on holdout" % maj)
    check("digits: evaluate is deterministic", evaluate("digits-v2", raw, hold, CUT) == r)


def sec_wine(evaluate):
    raw = read("wine")
    _, X, y, w = load(raw, 0)
    cnt = sanity("wine", X, y, w, 178, 14, {1, 2, 3})
    check("wine: class counts 59/71/48 (UCI)", dict(cnt) == {1: 59, 2: 71, 3: 48}, dict(sorted(cnt.items())))
    base = max(cnt.values()) / len(y) if y else 1.0
    metrics("wine", evaluate("wine-v2", raw, None, CUT), base, "majority share of all rows; no holdout")


def sec_safe(evaluate):
    raw = read("wine")
    cases = {"unknown schema": ("NO_SUCH_SCHEMA", raw, None, CUT),
             "empty data": ("wine-v2", b"", None, CUT),
             "binary garbage": ("wine-v2", bytes(range(256)) * 4, None, CUT),
             "non-numeric rows": ("wine-v2", b"a,b,c\nd,e,f\n", None, CUT)}
    for name, args in cases.items():
        ok, why = fails(lambda a=args: evaluate(*a))
        check("evaluate rejects %s" % name, ok, why)


def sec_seeds(_):
    text = read("seeds").decode("utf-8-sig")
    hdr, X, y, w = load(text, -1, header=True)
    sanity("seeds", X, y, w, 210, 8, {1, 2, 3})
    check("seeds: header has 8 columns", hdr is not None and len(hdr) == 8, hdr)
    spec = dict(features=hdr[:-1], label=hdr[-1], group=None, label_type="int", group_type="int")
    return text, spec, X, y


def sec_lifecycle(Mix, text, spec, X, y):
    obj, st = Mix(), {"rev": 0}

    def c(**kw):
        return obj.custom(kw)

    def train(cut):
        response = c(op="train", rev=st["rev"], text=text, spec=spec, cutoff=cut)
        if not response.get("report"):
            raise RuntimeError(f"train failed: {response!r}")
        st["rev"] = response["rev"]
        return {**response["report"], "rev": st["rev"]}

    def cand(cut=0.65):
        rep = train(cut)
        p = c(op="package", rev=rep["rev"])
        return rep, p["package"], p["pin"]

    def activate(rev, pkg, pin):
        st["rev"] = fld(c(op="activate", rev=rev, package=pkg, pin=pin), "rev")

    def digest(x=X[0]):
        return fld(c(op="predict", rev=st["rev"], x=x), "digest", 0)

    cnt = Counter(y)
    maj = cnt.most_common(1)[0][0]
    rep, pkgA, pinA = cand()
    sel = rep["selected"]
    print("  gate=%r selected=%r report rev=%r" % (rep["gate"], sel, rep["rev"]))
    metrics("seeds", {"test_accuracy": rep["accuracy"]["test"][sel], "coverage": rep["operational"]["coverage"]},
            cnt[maj] / len(y), "majority share of all rows; plugin's internal split not visible here")
    check("package is JSON text, pin is non-empty", isinstance(pkgA, str) and json.loads(pkgA) is not None and bool(pinA))
    activate(rep["rev"], pkgA, pinA)
    p = c(op="predict", rev=st["rev"], x=X[0])
    d1, l1 = fld(p, "digest", 0), fld(p, "label", 1)
    check("predict returns a non-empty digest string", isinstance(d1, str) and bool(d1), d1)
    check("predict digest is repeatable for same input", digest() == d1)
    check("predicted label is a known class or abstention", l1 is None or int(l1) in cnt, l1)

    idx = range(0, len(X), max(1, len(X) // 60))  # strided: file is sorted by class
    labs = [fld(c(op="predict", rev=st["rev"], x=X[i]), "label", 1) for i in idx]
    right = sum(l is not None and int(l) == y[i] for l, i in zip(labs, idx))
    bs = sum(y[i] == maj for i in idx) / len(idx)
    print("  strided sample (training rows): n=%d answered=%d correct=%d accuracy=%.3f baseline=%.3f"
          % (len(idx), sum(l is not None for l in labs), right, right / len(idx), bs))
    check("sample accuracy beats majority (abstentions count wrong)", right / len(idx) > bs)

    def unchanged(tag):
        d = digest()
        check("%s: active digest unchanged" % tag, d == d1, "%s vs %s" % (d, d1))

    bad = {"unknown op": dict(op="no_such_op", rev=st["rev"]),
           "x too short": dict(op="predict", rev=st["rev"], x=X[0][:-1]),
           "x too long": dict(op="predict", rev=st["rev"], x=X[0] + [0.0]),
           "x non-numeric": dict(op="predict", rev=st["rev"], x=["a"] * len(X[0]))}
    for name, kw in bad.items():
        ok, why = fails(lambda kw=kw: obj.custom(dict(kw)))
        check("safe failure: %s rejected" % name, ok, why)
        unchanged(name)

    for name in ("truncated", "tampered", "wrong pin"):  # fresh candidate each time: rejection must be due to corruption
        r2, pk, pn = cand(0.70)
        if name == "truncated":
            pk = pk[:-7]
        elif name == "tampered":
            i = next(k for k in range(len(pk) // 2, len(pk)) if pk[k].isdigit())
            pk = pk[:i] + str((int(pk[i]) + 1) % 10) + pk[i + 1:]
        else:
            pn = "0" * len(str(pn))
        ok, why = fails(lambda: c(op="activate", rev=r2["rev"], package=pk, pin=pn))
        check("corrupt activation (%s) rejected" % name, ok, why)
        unchanged("corrupt activation (%s)" % name)

    r3, pkgB, pinB = cand(0.70)  # positive control: an intact package does activate
    activate(r3["rev"], pkgB, pinB)
    d2 = digest()
    check("control: intact package activates and predicts", isinstance(d2, str) and bool(d2), d2)
    if pkgB == pkgA:
        check("identical package -> identical digest", d2 == d1, "%s vs %s" % (d2, d1))
    else:
        print("  note: retraining produced a different package; digests of A and B not compared")
    st["rev"] = fld(c(op="rollback", rev=st["rev"]), "rev")
    check("rollback restores previous active digest", digest() == d1, "rev now %r" % st["rev"])

    try:
        ref = train(1)
    except Exception as e:
        ref = e
        print("  cutoff=1 raised %s: %s" % (type(e).__name__, e))
    if isinstance(ref, dict):
        print("  refusal gate=%r (passing gate was %r)" % (ref.get("gate"), rep["gate"]))
        check("refusal gate differs from passing gate", ref.get("gate") != rep["gate"])
    rr = ref["rev"] if isinstance(ref, dict) and "rev" in ref else st["rev"]
    ok, why = fails(lambda: c(op="package", rev=rr))
    check("refusal cleared the candidate (package rejected)", ok, why)
    unchanged("after refusal")

    r4, pkgC, pinC = cand(0.60)
    activate(r4["rev"], pkgC, pinC)
    d3 = digest()
    check("recovery: new candidate activates and predicts", isinstance(d3, str) and bool(d3), d3)
    if pkgC == pkgA:
        check("recovery digest equals original digest", d3 == d1, "%s vs %s" % (d3, d1))


def main():
    print("Python %s; fixtures in %s" % (sys.version.split()[0], DATA))
    check("Python >= 3.12", sys.version_info >= (3, 12))
    try:
        from pipeline import evaluate
        from custom import CustomMixin
    except Exception as e:
        print("setup error: cannot import modules: %r" % (e,))
        return 2
    section("digits fixture + evaluate", sec_digits, evaluate)
    section("wine fixture + evaluate", sec_wine, evaluate)
    section("evaluate safe failures", sec_safe, evaluate)
    s = section("seeds fixture", sec_seeds, None)
    if s:
        section("seeds train/package/activate/predict/corrupt/rollback/refusal/recovery", sec_lifecycle, CustomMixin, *s)
    print("\n" + ("ALL CHECKS PASSED (smoke level only)" if not FAILS else "%d FAILED: %s" % (len(FAILS), "; ".join(FAILS))))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
