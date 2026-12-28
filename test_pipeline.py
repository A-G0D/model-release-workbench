"""Tests for pipeline.py. MIT License, Copyright (c) 2026 Project contributors. Authored by Claude Code.

Real-data tests read train.csv, test.csv (Optdigits subsets) and wine.data from $PIPELINE_DATA
(default directory next to this file) and are skipped when absent.
"""
import copy
import hashlib
import json
import math
import os
import statistics
import unittest

import pipeline as P

DATA = os.environ.get('PIPELINE_DATA', os.path.dirname(os.path.abspath(__file__)))


def rng(seed):
    s = seed
    while True:
        s = (s * 6364136223846793005 + 1442695040888963407) % 2 ** 64
        yield (s >> 33) / 2 ** 31


def bit(c, j):
    return hashlib.sha256(bytes([c, j])).digest()[0] & 1


def digits(n, seed, pre=None, k=3):
    r, out = rng(seed), []
    for i in range(n):
        c = i % 10
        px = [min(16, max(0, 3 + 10 * bit(c, j) + int(next(r) * 5) - 2)) for j in range(64)]
        out.append(",".join(map(str, px + [c] + ([f"{pre}{i // k}"] if pre else []))))
    return ("\n".join(out) + "\n").encode()


def wine(n, seed, pre=None, k=3):
    r, out = rng(seed), []
    for i in range(n):
        c = i % 3
        f = ["%.3f" % (1 + 5 * bit(c, j) + next(r) - 0.5) for j in range(13)]
        out.append(",".join([str(c + 1)] + f + ([f"{pre}{i // k}"] if pre else [])))
    return ("\n".join(out) + "\n").encode()


def put(o, path, v):
    for k in path[:-1]:
        o = o[k]
    o[path[-1]] = v


def bind(m, p):
    p["model_sha256"] = P._h(P._canon(m).encode())
    ms, ps = P._canon(m), P._canon(p)
    return ms, ps, P._pin(ms, ps)


def oracle(fit, labels):
    """Independent re-implementation using the statistics module."""
    D = len(fit[0][1])
    mu = [statistics.fmean(r[1][j] for r in fit) for j in range(D)]
    sd = [statistics.pstdev([r[1][j] for r in fit], mu[j]) for j in range(D)]
    sc = [max(s, 0.1 * statistics.fmean(sd)) for s in sd]
    z = lambda x: [max(-10.0, min(10.0, (x[j] - mu[j]) / sc[j])) for j in range(D)]
    n, cls, ss = len(fit), [], 0.0
    for l in labels:
        cols = list(zip(*[z(r[1]) for r in fit if r[0] == l]))
        k = len(cols[0])
        m = [statistics.fmean(c) for c in cols]
        v = [statistics.pvariance(c, a) for c, a in zip(cols, m)]
        ss += k * sum(v)
        cls.append((k, m, v))
    s2 = max(ss / (n * D), 1e-3)
    cent = lambda zz: [-sum((a - b * k / (k + 5)) ** 2 for a, b in zip(zz, m)) / (2 * s2) for k, m, v in cls]
    gaus = lambda zz: [math.log(k / n) - 0.5 * sum((a - b) ** 2 / w + math.log(w) for a, b, w in
                       zip(zz, m, [max(0.05, (k * q + 4) / (k + 4)) for q in v])) for k, m, v in cls]
    return {"shrunk_centroid": cent, "diag_gaussian": gaus}, z, mu


def soft(l, T):
    e = [math.exp((x - max(l)) / T) for x in l]
    return [x / sum(e) for x in e]


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.d, self.h, self.w = digits(300, 1), digits(100, 2), wine(178, 3)

    def test_contract_and_roundtrip(self):
        rep = P.evaluate("digits-v2", self.d, self.h)
        self.assertEqual(set(rep), {"schema", "data_sha256", "counts", "groups", "balance", "validation", "selected",
                                    "temperature", "cutoff", "test_accuracy", "accepted_accuracy", "coverage",
                                    "gate", "reasons"})
        self.assertEqual(rep["counts"]["test"], 100)
        self.assertTrue(rep["gate"])
        for args in (("digits-v2", self.d, self.h), ("wine-v2", self.w)):
            a = P.release(*args)
            self.assertEqual(a, P.release(*args))
            self.assertRegex(a[2], r"^[0-9a-f]{64}$")
            v = P.verify(*a)
            out = P.predict(v, [float(t) for t in (self.d if len(args) == 3 else self.w).split(b"\n")[0].split(b",")[
                                                  (0 if len(args) == 2 else 0):(13 if len(args) == 2 else 64) + (1 if len(args) == 2 else 0)]][(1 if len(args) == 2 else 0):])
            self.assertEqual(set(out), {"label", "confidence", "abstain"})
            self.assertIn(out["label"], (0, 1, 2, 3, 4, 5, 6, 7, 8, 9) if len(args) == 3 else (1, 2, 3))

    def test_group_isolation_and_determinism(self):
        sc = P.SCHEMAS["digits-v2"]
        rows, _ = P._parse(sc, digits(300, 1, "Qz"), 300)
        rows[7] = (rows[7][0], rows[40][1], rows[7][2])  # equal features across groups
        parts, nc = P._split(rows, sc["ratios"])
        self.assertEqual(sorted(i for p in parts for i in p), list(range(300)))
        for i in range(3):
            for j in range(i + 1, 3):
                for key in (1, 2):
                    self.assertFalse({rows[a][key] for a in parts[i]} & {rows[b][key] for b in parts[j]})
        parts2, _ = P._split(rows[::-1], sc["ratios"])
        rev = rows[::-1]
        self.assertEqual([sorted(rows[i] for i in p) for p in parts], [sorted(rev[i] for i in p) for p in parts2])
        bad = [(0, (0.0,) * 64, "same")] * 300  # one unresolvable component
        with self.assertRaises(ValueError):
            P._split(bad, sc["ratios"])

    def test_heldout_isolation(self):
        base = P.evaluate("digits-v2", self.d, self.h)
        lines = self.h.split(b"\n")
        lines[0] = lines[0].rsplit(b",", 1)[0] + b",%d" % ((int(lines[0].rsplit(b",", 1)[1]) + 1) % 10)
        h2 = b"\n".join(lines)
        mut = P.evaluate("digits-v2", self.d, h2)
        for k in ("validation", "selected", "temperature", "counts", "groups"):
            self.assertEqual(base[k], mut[k])
        self.assertLess(mut["test_accuracy"], base["test_accuracy"])
        a, b = P.release("digits-v2", self.d, self.h), P.release("digits-v2", self.d, h2)
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
        self.assertNotEqual(a[2], b[2])
        with self.assertRaises(ValueError):  # holdout copied from train
            P.evaluate("digits-v2", self.d, b"\n".join(self.d.split(b"\n")[:100]) + b"\n")

    def test_rejections(self):
        L = self.d.split(b"\n")
        px17 = b"\n".join([b"17" + L[0][L[0].index(b","):]] + L[1:])
        lab10 = b"\n".join([L[0].rsplit(b",", 1)[0] + b",10"] + L[1:])
        grp = b"\n".join([L[0] + b",a"] + L[1:])
        cases = [("digits-v2", self.d, None), ("wine-v2", self.w, self.h), ("nope", self.d, self.h),
                 ("digits-v2", self.d, self.h.split(b"\n", 1)[1]), ("digits-v2", digits(301, 1), self.h),
                 ("digits-v2", px17, self.h), ("digits-v2", lab10, self.h), ("digits-v2", grp, self.h),
                 ("digits-v2", self.d.replace(b",", b", ", 1), self.h), ("digits-v2", b"\xff" + self.d, self.h),
                 ("digits-v2", bytearray(self.d), self.h), ("wine-v2", b"4" + self.w[1:], None),
                 ("digits-v2", self.d, digits(100, 2, "Zq"))]
        for c in cases:
            with self.assertRaises(ValueError, msg=repr(c[0])):
                P.evaluate(*c)
        for c in (-0.1, 1.1, True, float("nan"), "0.5", None):
            with self.assertRaises(ValueError):
                P.evaluate("wine-v2", self.w, None, c)

    def test_abstention(self):
        r1 = P.evaluate("wine-v2", self.w, None, 1.0)
        self.assertFalse(r1["gate"])
        self.assertEqual((r1["coverage"], r1["accepted_accuracy"]), (0.0, None))
        with self.assertRaises(ValueError):
            P.release("wine-v2", self.w, None, 1.0)
        self.assertEqual(P.evaluate("wine-v2", self.w, None, 0.0)["coverage"], 1.0)
        self.assertTrue(P._abstain(1.0, 1.0) and not P._abstain(0.0, 0.0))
        v = P.verify(*P.release("wine-v2", self.w))
        xs = [[float(t) for t in ln.split(b",")[1:14]] for ln in self.w.split(b"\n")[:6]]
        for cut, want in ((1.0, True), (0.0, False)):
            m = copy.deepcopy(v._m)
            m["cutoff"] = cut
            v2 = P._Verified(m, P._TOKEN)
            for x in xs:
                o = P.predict(v2, x)
                self.assertEqual(o["abstain"], want)
                self.assertEqual(o["label"] is None, want)
        for bad in ([1.0] * 12, [float("nan")] * 13, [True] * 13, tuple(xs[0]), "x"):
            with self.assertRaises(ValueError):
                P.predict(v, bad)
        with self.assertRaises(ValueError):
            P.predict(object(), xs[0])
        with self.assertRaises(TypeError):
            P._Verified({})

    def test_tamper(self):
        ms, ps, pin = P.release("digits-v2", self.d, self.h)
        other = P.release("wine-v2", self.w)
        P.verify(ms, ps, pin)
        for a in ((ms + " ", ps, pin), (ms, ps + " ", pin), (ms, ps, pin.upper()), (ms, ps, "0" * 64),
                  (ms, ps, pin[:-1]), (other[0], ps, pin), (ms, other[1], pin), (ms, ps, other[2]),
                  (ms, ps, None), (b"x", ps, pin), (ms, ps.replace("true", "false"), pin)):
            with self.assertRaises(ValueError):
                P.verify(*a)
        m0, p0 = json.loads(ms), json.loads(ps)
        sel = p0["selected"]
        cases = [("m", ["params", "class_mean", 0, 0], 99.0), ("m", ["params", "class_mean", 0], [0.0]),
                 ("m", ["temperature"], 3.0), ("m", ["scale", 0], 0.0), ("m", ["mean", 0], 1e9),
                 ("m", ["kind"], "bogus"), ("m", ["labels"], [0, 0]), ("m", ["schema"], "wine-v2"),
                 ("m", ["format"], "x"), ("m", ["cutoff"], 0.5), ("m", ["extra"], 1),
                 ("p", ["gate"], False), ("p", ["coverage"], 0.1), ("p", ["test_accuracy"], 0.2),
                 ("p", ["accepted_accuracy"], None), ("p", ["selected"], "other"), ("p", ["reasons"], ["x"]),
                 ("p", ["counts", "fit"], 999), ("p", ["cutoff"], 0.5), ("p", ["extra"], 1),
                 ("p", ["validation", sel], 0.1), ("p", ["config_sha256"], "0" * 64),
                 ("p", ["data_sha256"], "A" * 64), ("p", ["balance", "0"], 1), ("p", ["groups"], True)]
        for which, path, val in cases:
            m, p = copy.deepcopy(m0), copy.deepcopy(p0)
            put(m if which == "m" else p, path, val)
            with self.assertRaises(ValueError, msg=str(path)):
                P.verify(*bind(m, p))
        nan = ms.replace('"cutoff":0.65', '"cutoff":NaN')
        dup = ms[:-1] + ',"kind":"x"}'
        pretty = json.dumps(m0, indent=1)
        for bad in (nan, dup, pretty):
            p = json.loads(ps)
            p["model_sha256"] = P._h(bad.encode())
            with self.assertRaises(ValueError):
                P.verify(bad, P._canon(p), P._pin(bad, P._canon(p)))

    def test_privacy(self):
        d, h = digits(300, 1, "Qz"), digits(100, 2, "Zq")
        ms, ps, pin = P.release("digits-v2", d, h)
        art = ms + ps
        for ln in (d + h).decode().split("\n"):
            if ln:
                self.assertNotIn(ln, art)
                self.assertNotIn(ln.rsplit(",", 1)[1], art)
        m = json.loads(ms)
        p = json.loads(ps)
        self.assertEqual(set(m), {'cutoff', 'format', 'kind', 'labels', 'mean', 'params', 'scale', 'schema', 'temperature'})
        src = p.pop('source')
        self.assertIn('10.24432/', src)
        t = ms + json.dumps(p, sort_keys=True, separators=(',', ':'))
        for bad in ('/', '\\', 'Qz', 'Zq'):
            self.assertNotIn(bad, t)
        for bad in ('example', 'prediction'):
            self.assertNotIn(bad, t.lower())
        self.assertEqual({"mean", "scale", "params"} & set(json.loads(ps)), set())


class RealData(unittest.TestCase):
    def check(self, schema, raw, hold):
        sc = P.SCHEMAS[schema]
        rows, _ = P._parse(sc, raw, sc["rows"])
        parts, _ = P._split(rows, sc["ratios"])
        sets = [[rows[i] for i in p] for p in parts] + ([P._parse(sc, hold, sc["hold"])[0]] if hold else [])
        fit, val, cal, test = sets
        labels = sorted({r[0] for r in rows})
        fs, z, mu = oracle(fit, labels)
        am = lambda l: max(range(len(l)), key=l.__getitem__)
        va = {k: sum(labels[am(f(z(r[1])))] == r[0] for r in val) / len(val) for k, f in fs.items()}
        sel = max(P.MODELS, key=va.get)

        def nll(T):
            t = 0.0
            for r in cal:
                l = fs[sel](z(r[1]))
                t += math.log(sum(math.exp((x - max(l)) / T) for x in l)) - (l[labels.index(r[0])] - max(l)) / T
            return t / len(cal)

        T = min(P.GRID, key=nll)
        rep = P.evaluate(schema, raw, hold)
        self.assertEqual((rep["selected"], rep["temperature"]), (sel, T))
        for k in va:
            self.assertAlmostEqual(rep["validation"][k], va[k], places=12)
        ms, ps, pin = P.release(schema, raw, hold)
        for a, b in zip(json.loads(ms)["mean"], mu):
            self.assertAlmostEqual(a, b, places=9)
        v, right = P.verify(ms, ps, pin), 0
        for r in test:
            p = soft(fs[sel](z(r[1])), T)
            i = am(p)
            out = P.predict(v, list(r[1]))
            self.assertAlmostEqual(out["confidence"], p[i], places=9)
            self.assertEqual(out["abstain"], p[i] < 0.65)
            self.assertEqual(out["label"], None if p[i] < 0.65 else labels[i])
            right += labels[i] == r[0]
        self.assertAlmostEqual(rep["test_accuracy"], right / len(test), places=12)
        self.assertTrue(rep["gate"])

    def read(self, name):
        path = os.path.join(DATA, name)
        if not os.path.exists(path):
            self.skipTest(f"{path} not found")
        with open(path, "rb") as f:
            return f.read()

    def test_digits(self):
        self.check("digits-v2", self.read("train.csv"), self.read("test.csv"))

    def test_wine(self):
        self.check("wine-v2", self.read("wine.data"), None)

    def test_digits_heldout_mutation(self):
        d, h = self.read("train.csv"), self.read("test.csv")
        L = h.split(b"\n")
        L[0] = L[0].rsplit(b",", 1)[0] + b",%d" % ((int(L[0].rsplit(b",", 1)[1]) + 1) % 10)
        a, b = P.release("digits-v2", d, h), P.release("digits-v2", d, b"\n".join(L))
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[2], b[2])


if __name__ == "__main__":
    unittest.main()
