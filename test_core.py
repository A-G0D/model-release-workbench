# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Project contributors. Implemented with Claude Code.
# Run: python3 -m unittest -v test_core   (train.csv and test.csv must sit beside this file)
import csv
import hashlib
import io
import json
import os
import sys
import unittest
from collections import Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core  # noqa: E402


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":")).encode()


def repin(o):
    o = dict(o)
    o.pop("fingerprint")
    fp = hashlib.sha256(canon(o)).hexdigest()
    o["fingerprint"] = fp
    return canon(o), fp


# ---------------- synthetic data ----------------
def px(d, s):
    x = [16 if i % 10 == d else 0 for i in range(64)]
    for k in range(3):
        i = (s * 7 + k * 13 + d) % 64
        x[i] = (x[i] + 1 + s % 15) % 17
    return x


def line(x, y, g=None):
    return ",".join(str(v) for v in x + [y] + ([g] if g is not None else []))


def blob(lines):
    return ("\n".join(lines) + "\n").encode()


def mk(rows):
    return blob([line(*r) for r in rows])


TRAIN_ROWS = [(px(d, s), d) for s in range(8) for d in range(10)]
TEST_ROWS = [(px(d, s), d) for s in (8, 9) for d in range(10)]
TRAIN, TEST = mk(TRAIN_ROWS), mk(TEST_ROWS)


def fails(tc, train, test):
    for fn in (core.diagnose, core.experiment, core.release):
        with tc.assertRaises(ValueError):
            fn(train, test)


# ---------------- independent reference (Fractions, csv module) ----------------
def ref_rows(b):
    out = []
    for r in csv.reader(io.StringIO(b.decode("ascii"))):
        out.append(([int(v) for v in r[:64]], int(r[64]), r[65] if len(r) > 65 else None))
    return out


def ref_cents(rows):
    cents = {}
    for c in sorted({y for _, y, _ in rows}):
        pts = [x for x, y, _ in rows if y == c]
        cents[c] = [Fraction(sum(col), len(pts)) for col in zip(*pts)]
    return cents


def ref_pred_centroid(cents, x):
    return min(sorted(cents), key=lambda c: (sum((Fraction(a) - m) ** 2 for a, m in zip(x, cents[c])), c))


def ref_pred_knn(rows, x):
    return sorted((sum((a - b) ** 2 for a, b in zip(x, p)), y) for p, y, _ in rows)[0][1]


def ref_acc(pred, rows):
    return Fraction(sum(pred(x) == y for x, y, _ in rows), len(rows))


class Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            with open(os.path.join(HERE, "train.csv"), "rb") as f:
                cls.train = f.read()
            with open(os.path.join(HERE, "test.csv"), "rb") as f:
                cls.test = f.read()
        except OSError as e:
            raise AssertionError("bundled train.csv/test.csv missing: %s" % e)
        cls.exp = core.experiment(cls.train, cls.test)
        cls.pkg = core.release(cls.train, cls.test)
        cls.obj = json.loads(cls.pkg)

    def test_diagnose(self):
        d = core.diagnose(self.train, self.test)
        tr = ref_rows(self.train)
        self.assertEqual((d["train_n"], d["test_n"]), (300, 100))
        self.assertEqual(d["balance"], [sum(1 for r in tr if r[1] == c) for c in range(10)])
        want = hashlib.sha256(b"digit-data-v1\n" + b"%d:" % len(self.train) + self.train
                              + b"%d:" % len(self.test) + self.test).hexdigest()
        self.assertEqual(d["data_sha256"], want)
        self.assertEqual(self.exp["data_sha256"], want)
        self.assertEqual(self.obj["data_sha256"], want)
        self.assertEqual(d["duplicates"], 300 - len({tuple(r[0]) for r in tr})
                         + 100 - len({tuple(r[0]) for r in ref_rows(self.test)}))

    def test_oracle(self):
        tr, te = ref_rows(self.train), ref_rows(self.test)
        sp = self.obj["split"]
        fit, val = [tr[i] for i in sp["fit"]], [tr[i] for i in sp["val"]]
        # independent split properties
        self.assertEqual(sorted(sp["fit"] + sp["val"]), list(range(300)))
        self.assertTrue(0 < len(val) <= 75)
        self.assertEqual(Counter(r[1] for r in fit + val), Counter(r[1] for r in tr))
        self.assertFalse({tuple(r[0]) for r in fit} & {tuple(r[0]) for r in val})
        self.assertFalse({r[2] for r in fit if r[2]} & {r[2] for r in val if r[2]})
        # oracle accuracies
        cents = ref_cents(fit)
        vc = ref_acc(lambda x: ref_pred_centroid(cents, x), val)
        vk = ref_acc(lambda x: ref_pred_knn(fit, x), val)
        e = self.exp
        self.assertEqual(e["validation"], {"centroid": vc, "knn": vk})
        sel = "knn" if vk > vc else "centroid"
        self.assertEqual(e["selected"], sel)
        self.assertEqual((e["fit_n"], e["val_n"]), (len(fit), len(val)))
        full = ref_cents(tr)
        pred = (lambda x: ref_pred_knn(tr, x)) if sel == "knn" else (lambda x: ref_pred_centroid(full, x))
        ta = ref_acc(pred, te)
        self.assertEqual(e["test_accuracy"], ta)
        self.assertEqual(e["gate"], max(vc, vk) >= Fraction(7, 10) and ta >= Fraction(7, 10))
        self.assertTrue(e["gate"])
        self.assertEqual(self.obj["results"]["test_accuracy"], "%d/%d" % (ta.numerator, ta.denominator))
        self.verified_pred = pred

    def test_verify_predict_and_repinned_tamper(self):
        v = core.verify(self.pkg, self.obj["fingerprint"])
        tr, te = ref_rows(self.train), ref_rows(self.test)
        sel = self.exp["selected"]
        full = ref_cents(tr)
        for x, _, _ in te[:8]:
            want = ref_pred_knn(tr, x) if sel == "knn" else ref_pred_centroid(full, x)
            self.assertEqual(core.predict(v, x), want)
        o = json.loads(self.pkg)
        o["split"]["fit"].append(o["split"]["val"].pop(0))
        o["split"]["fit"].sort()
        pkg, fp = repin(o)
        with self.assertRaises(ValueError):
            core.verify(pkg, fp)


class Synthetic(unittest.TestCase):
    def test_diagnose_and_duplicates(self):
        d = core.diagnose(TRAIN, TEST)
        self.assertEqual((d["train_n"], d["test_n"], d["groups"], d["duplicates"]), (80, 20, 100, 0))
        self.assertEqual(d["balance"], [8] * 10)
        d2 = core.diagnose(mk(TRAIN_ROWS + [TRAIN_ROWS[0]]), TEST)
        self.assertEqual((d2["duplicates"], d2["groups"]), (1, 100))

    def test_malformed(self):
        base = line(*TRAIN_ROWS[0]).split(",")

        def with_(i, v):
            f = list(base)
            f[i] = v
            return ",".join(f)

        bad_lines = [with_(0, "17"), with_(0, "-1"), with_(0, "07"), with_(0, "1.0"), with_(0, " 1"),
                     with_(0, ""), with_(64, "10"), with_(64, "a"), with_(64, "-1"),
                     ",".join(base[:63] + base[64:]), ",".join(base + ["1", "2"]),
                     ",".join(base + [""]), ",".join(base + ["x" * 25]), ",".join(base + ["a-b"]),
                     ",".join(base).replace("0", "1\r,", 1)]
        for bl in bad_lines:
            fails(self, blob([bl] + [line(*r) for r in TRAIN_ROWS[1:]]), TEST)
            fails(self, TRAIN, blob([bl] + [line(*r) for r in TEST_ROWS[1:]]))
        g0, g1 = line(*TRAIN_ROWS[0], g="a"), line(*TRAIN_ROWS[1])
        fails(self, blob([g0, g1] + [line(*r) for r in TRAIN_ROWS[2:]]), TEST)  # mixed width
        fails(self, blob([line(*TRAIN_ROWS[0]), "", line(*TRAIN_ROWS[1])]), TEST)  # blank line
        fails(self, TRAIN + b"\n", TEST)
        fails(self, TRAIN[:-1] + b"\xc3\xa9\n", TEST)
        for bad in (b"", b"\n", None, "text", bytearray(TRAIN), 5):
            fails(self, bad, TEST)
            fails(self, TRAIN, bad)
        fails(self, (line(*TRAIN_ROWS[0]) + "\n").encode() * 401, TEST)
        fails(self, TRAIN, (line(*TEST_ROWS[0]) + "\n").encode() * 201)
        fails(self, b"0" * 200_001, TEST)
        # CRLF is accepted
        self.assertEqual(core.diagnose(TRAIN.replace(b"\n", b"\r\n"), TEST)["train_n"], 80)

    def test_leakage(self):
        fails(self, TRAIN, mk(TEST_ROWS[:5] + [(TRAIN_ROWS[0][0], 9)]))
        gtr = mk([(x, y, "g%d" % i) for i, (x, y) in enumerate(TRAIN_ROWS)])
        gte = mk([(x, y, "h%d" % i) for i, (x, y) in enumerate(TEST_ROWS)])
        self.assertEqual(core.diagnose(gtr, gte)["groups"], 100)
        fails(self, gtr, mk([(TEST_ROWS[0][0], 0, "g0")] + [(x, y, "h%d" % i) for i, (x, y) in enumerate(TEST_ROWS[1:])]))
        ci = mk([(TEST_ROWS[0][0], 0, "G0")] + [(x, y, "h%d" % i) for i, (x, y) in enumerate(TEST_ROWS[1:])])
        self.assertEqual(core.diagnose(gtr, ci)["test_n"], 20)  # case-sensitive ids

    def test_transitive_groups_and_split(self):
        for off in range(0, 60, 10):
            rows = [(x, y, "u%d" % i) for i, (x, y) in enumerate(TRAIN_ROWS)]
            rows[off] = (rows[off][0], rows[off][1], "c1")
            rows[off + 1] = (rows[off + 1][0], rows[off + 1][1], "c1")
            rows.append((rows[off + 1][0], rows[off + 1][1], "c2"))  # same pixels, other group
            rows[off + 2] = (rows[off + 2][0], rows[off + 2][1], "c2")
            tr_b = mk(rows)
            self.assertEqual(core.diagnose(tr_b, TEST)["groups"], 78 + 20)
            tr, _ = core._load(tr_b, TEST)
            fit, val = core._split(tr)
            side = {i in set(val) for i in (off, off + 1, off + 2, 80)}
            self.assertEqual(len(side), 1)
            self.assertTrue(0 < len(val) <= 20 and sorted(fit + val) == list(range(81)))
            rev, _ = core._load(mk(rows[::-1]), TEST)
            _, rval = core._split(rev)
            self.assertEqual({tr[i] for i in val}, {rev[i] for i in rval})

    def test_deterministic(self):
        self.assertEqual(core.experiment(TRAIN, TEST), core.experiment(TRAIN, TEST))
        self.assertEqual(core.release(TRAIN, TEST), core.release(TRAIN, TEST))

    def test_test_independence(self):
        base = core.experiment(TRAIN, TEST)
        self.assertEqual(set(base), {"validation", "fit_n", "val_n", "selected", "test_accuracy", "gate", "data_sha256"})
        self.assertEqual(set(base["validation"]), {"centroid", "knn"})
        rot = mk([(x, (y + 1) % 10) for x, y in TEST_ROWS])
        alt = mk([(px(d, 30 + s), d) for s in (0, 1) for d in range(10)])
        for t in (rot, alt):
            e = core.experiment(TRAIN, t)
            for k in ("validation", "fit_n", "val_n", "selected"):
                self.assertEqual(e[k], base[k])
        e = core.experiment(TRAIN, rot)
        self.assertLess(e["test_accuracy"], Fraction(7, 10))
        self.assertFalse(e["gate"])
        self.assertEqual(base["test_accuracy"], Fraction(1))

    def test_low_performance_rejected(self):
        with self.assertRaises(ValueError):
            core.release(TRAIN, mk([(x, (y + 1) % 10) for x, y in TEST_ROWS]))
        scr = mk([(px(d, s), (d + s) % 10) for s in range(8) for d in range(10)])
        e = core.experiment(scr, TEST)
        self.assertLess(e["validation"][e["selected"]], Fraction(7, 10))
        self.assertFalse(e["gate"])
        with self.assertRaises(ValueError):
            core.release(scr, TEST)

    def test_package_and_tamper(self):
        pkg = core.release(TRAIN, TEST)
        obj = json.loads(pkg)
        pin = obj["fingerprint"]
        v = core.verify(pkg, pin)
        self.assertEqual(core.predict(v, px(3, 50)), 3)
        self.assertEqual(pkg, canon(obj))  # canonical
        for bad in ("0" * 64, pin.upper(), pin[:-1], pin + "0", "", None, 5, pin + "\n"):
            with self.assertRaises(ValueError):
                core.verify(pkg, bad)
        for bad in (None, "x", bytearray(pkg), b"", b"{", b"[]", b"null", b"[" * 100000,
                    pkg[:-1], pkg + b" ", pkg.replace(b"{", b"{ ", 1), b'{"data":{"train":1,"test":2}}'):
            with self.assertRaises(ValueError):
                core.verify(bad, pin)

        def m_model(o):
            m = o["model"]
            if "classes" in m:
                m["classes"][0]["sum"][0] += 1
            else:
                m["rows"][0][0] = (m["rows"][0][0] + 1) % 10

        def m_split(o):
            o["split"]["fit"].append(o["split"]["val"].pop(0))
            o["split"]["fit"].sort()

        def m_data(o):
            o["data"]["train"] = o["data"]["train"].rsplit("\n", 2)[0] + "\n"

        muts = [m_model, m_split, m_data,
                lambda o: o["results"].__setitem__("test_accuracy", "0/1"),
                lambda o: o["results"].__setitem__("selected", "knn" if o["results"]["selected"] == "centroid" else "centroid"),
                lambda o: (o["results"]["validation"].__setitem__("centroid", "0/1" if o["results"]["validation"]["centroid"] == "1/1" else "1/1"), o)[1],
                lambda o: o["results"].__setitem__("gate", False),
                lambda o: o["config"].__setitem__("gate", "1/2"),
                lambda o: o.__setitem__("data_sha256", "0" * 64),
                lambda o: o.__setitem__("rows_sha256", "0" * 64),
                lambda o: o.__setitem__("format", "x"),
                lambda o: o.__setitem__("extra", 1)]
        for i, mut in enumerate(muts):
            o = json.loads(pkg)
            mut(o)
            stale = canon(o)
            with self.assertRaises(ValueError, msg="stale pin, mutation %d" % i):
                core.verify(stale, pin)
            rp, fp = repin(o)
            with self.assertRaises(ValueError, msg="repinned, mutation %d" % i):
                core.verify(rp, fp)

    def test_predict_guards(self):
        v = core.verify(core.release(TRAIN, TEST), json.loads(core.release(TRAIN, TEST))["fingerprint"])
        good = px(5, 60)
        self.assertEqual(core.predict(v, good), 5)
        for bad in (good[:63], good + [0], [17] + good[1:], [-1] + good[1:], [True] + good[1:],
                    [1.0] + good[1:], ["1"] + good[1:], tuple(good), None, "x" * 64):
            with self.assertRaises(ValueError):
                core.predict(v, bad)
        for bad in (None, object(), {"kind": "centroid"}):
            with self.assertRaises(ValueError):
                core.predict(bad, good)
        with self.assertRaises(ValueError):
            core._Verified(object(), {})


if __name__ == "__main__":
    unittest.main()
