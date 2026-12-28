# MIT License
# Copyright (c) 2026 Project contributors
"""Adversarial black-box tests for the custom numeric-CSV extension.

Only public surfaces are used: custom.preview, custom.partition,
CustomMixin().custom(b) and REPORT.analyze. The numerical oracle for the
shrunk_centroid validation accuracy is written from scratch below.

Optional data (skipped if absent), looked up in $CUSTOM_TEST_DATA, this
directory, then the cwd: iris.csv (header x,y,label) and wine.data (UCI Wine,
no header, class first).

QA CRITIQUE is at the bottom of this file.
"""
import base64
import csv
import hashlib
import io
import json
import math
import os
import random
import unittest

import custom
from custom import CustomMixin
from analytics import analyze

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = object()
FEATS = ("a", "b")
ORIGIN, FAR = [0.0, 0.0], [5.0, -5.0]


def find(name):
    for base in (os.environ.get("CUSTOM_TEST_DATA", ""), HERE, os.getcwd()):
        if base and os.path.isfile(os.path.join(base, name)):
            return os.path.join(base, name)
    return None


# ----------------------------------------------------------------- fixtures
def fmt(v):
    v = round(v, 4)
    return repr(v if v != 0 else 0.0001)  # never "-0.0", never scientific


def synth(n=60, classes=(0, 1), seed=1, nfeat=2, sep=5.0):
    """Shuffled [label_str, [feature_str]] rows with unique feature vectors."""
    rnd, seen, rows = random.Random(seed), set(), []
    for ci, c in enumerate(classes):
        k = 0
        while k < n:
            f = [fmt(rnd.gauss(sep * ci * (1 if j % 2 == 0 else -1), 1.0)) for j in range(nfeat)]
            if tuple(f) in seen:
                continue
            seen.add(tuple(f))
            rows.append([str(c), f])
            k += 1
    rnd.shuffle(rows)
    return rows


def to_csv(rows, feats=FEATS, groups=None):
    head = list(feats) + ["label"] + (["grp"] if groups else [])
    out = [",".join(head)]
    for i, (lab, f) in enumerate(rows):
        out.append(",".join(list(f) + [lab] + ([groups[i]] if groups else [])))
    return "\n".join(out) + "\n"


def with_groups(rows, size=4, name=lambda i: "SECRET-GROUP-%03d" % i):
    """Label-pure groups of `size`; returns (rows, group_strings)."""
    out, gs, i = [], [], 0
    for lab in sorted({r[0] for r in rows}):
        sub = [r for r in rows if r[0] == lab]
        for k, r in enumerate(sub):
            out.append(r)
            gs.append(name(i + k // size))
        i += (len(sub) + size - 1) // size
    return out, gs


def extra_class(n, seed=8):
    return [r for r in synth(n, classes=(0, 1, 2), seed=seed) if r[0] == "2"]


def spec(feats=FEATS, label="label", group=None, lt="int", gt="str"):
    return {"features": list(feats), "label": label, "group": group,
            "label_type": lt, "group_type": gt}


def mutate(text, row, col, val):
    lines = text.split("\n")
    cells = lines[row].split(",")
    cells[col] = val
    lines[row] = ",".join(cells)
    return "\n".join(lines)


def src_rows(text, feats, label):
    return [(int(r[label]), tuple(float(r[f]) for f in feats))
            for r in csv.DictReader(io.StringIO(text))]


def contradiction(text, feats, label):
    seen = {}
    for r in csv.DictReader(io.StringIO(text)):
        seen.setdefault(tuple(float(r[f]) for f in feats), set()).add(r[label])
    return any(len(v) > 1 for v in seen.values())


def flip(s, i):
    return s[:i] + ("A" if s[i] != "A" else "B") + s[i + 1:]


def sha256hex(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def views(pkg):
    """Plain text of a package under common encodings, with a re-encoder."""
    out = [(pkg, lambda t: t)]
    for dec, enc in ((base64.b64decode, base64.b64encode),
                     (base64.urlsafe_b64decode, base64.urlsafe_b64encode)):
        try:
            txt = dec(pkg.encode("ascii")).decode("utf-8")
        except Exception:
            continue
        out.append((txt, lambda t, enc=enc: enc(t.encode("utf-8")).decode("ascii")))
    return out


BASE = to_csv(synth(60))
FLIP = to_csv(synth(60, classes=(1, 0)))  # same features, swapped labels


class Sess:
    def __init__(self):
        self.m = CustomMixin()

    def raw(self, b):
        return self.m.custom(b)

    def rev(self):
        return self.m.custom({"op": "preview", "text": BASE})["rev"]

    def call(self, op, **kw):
        if op != "preview" and "rev" not in kw:
            kw["rev"] = self.rev()
        kw["op"] = op
        return self.m.custom(kw)

    def train(self, text, sp=DEFAULT, cutoff=0.7, **kw):
        return self.call("train", text=text, spec=spec() if sp is DEFAULT else sp,
                         cutoff=cutoff, **kw)

    def release(self, text, sp=DEFAULT, cutoff=0.7):
        self.train(text, sp, cutoff)
        return self.call("package")

    def activate(self, p):
        return self.call("activate", package=p["package"], pin=p["pin"])

    def predict(self, x):
        return self.call("predict", x=list(x))["label"]


# ------------------------------------------------------------------- oracle
def oracle(fit, val, reverse=False):
    """shrunk_centroid validation accuracy, from scratch."""
    d, n = len(fit[0][1]), len(fit)
    mean = [math.fsum(r[1][j] for r in fit) / n for j in range(d)]
    sd = [math.sqrt(math.fsum((r[1][j] - mean[j]) ** 2 for r in fit) / n) for j in range(d)]
    floor = 0.1 * math.fsum(sd) / d
    scale = [max(s, floor) for s in sd]

    def z(x):
        return [(x[j] - mean[j]) / scale[j] for j in range(d)]

    labels = sorted({r[0] for r in fit})
    cent = {}
    for c in labels:
        zs = [z(r[1]) for r in fit if r[0] == c]
        k = len(zs)
        cent[c] = [math.fsum(v[j] for v in zs) / k * (k / (k + 5)) for j in range(d)]
    order = list(reversed(labels)) if reverse else labels
    hit = 0
    for lab, x, _ in val:
        zx, best, pick = z(x), None, None
        for c in order:
            dist = sum((zx[j] - cent[c][j]) ** 2 for j in range(d))
            if best is None or dist < best:
                best, pick = dist, c
        hit += pick == lab
    return hit / len(val)


def sym_lists():
    """Point-symmetric splits so that (0,0) is an exact centroid tie."""
    rnd = random.Random(3)
    vec = [(-4 + (k % 17 - 8) / 4, -2 + (k // 17 - 8) / 4) for k in rnd.sample(range(289), 68)]

    def block(vs, tag):
        return ([(0, v, "%s%d" % (tag, i)) for i, v in enumerate(vs)] +
                [(1, (-v[0], -v[1]), "%sm%d" % (tag, i)) for i, v in enumerate(vs)])

    fit, val = block(vec[:20], "f"), block(vec[20:28], "v") + [(0, (0.0, 0.0), "tie")]
    return fit, val, block(vec[28:48], "c"), block(vec[48:68], "t")


# ---------------------------------------------------------- schema and CSV
class SchemaCsvTests(unittest.TestCase):
    def rejects(self, text, sp=DEFAULT):
        sp = spec() if sp is DEFAULT else sp
        with self.assertRaises(ValueError):
            custom.partition(text, sp)
        s = Sess()
        with self.assertRaises(ValueError):
            s.train(text, sp)
        self.assertEqual(s.rev(), 0)  # failure leaves state untouched

    def test_baseline_shape_order_determinism(self):
        four = custom.partition(BASE, spec())
        self.assertIsInstance(four, tuple)
        self.assertEqual(len(four), 4)
        rows = [r for p in four for r in p]
        self.assertEqual(sorted((l, f) for l, f, _ in rows), sorted(src_rows(BASE, FEATS, "label")))
        for p in four:
            self.assertIsInstance(p, list)
            self.assertEqual({l for l, _, _ in p}, {0, 1})
            for l, f, g in p:
                self.assertIs(type(l), int)
                self.assertIsInstance(f, tuple)
                self.assertTrue(all(type(v) is float for v in f))
        self.assertEqual(four, custom.partition(BASE, spec()))
        rev = custom.partition(BASE, spec(feats=("b", "a")))
        self.assertEqual(sorted((l, f) for p in rev for l, f, _ in p),
                         sorted(src_rows(BASE, ("b", "a"), "label")))

    def test_preview(self):
        r = custom.preview(BASE)
        self.assertEqual(list(r["headers"]), ["a", "b", "label"])
        json.dumps(r)
        for bad in ("", None, 5, b"a,b\n1,2\n", to_csv(synth(60, nfeat=3), feats=("a", "b", "b")),
                    BASE.replace("a,b,label", "a,b\x00,label", 1)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                custom.preview(bad)

    def test_bad_cells(self):
        feat_bad = ["", " ", "nan", "NaN", "inf", "-inf", "Infinity", "+inf", "1e999", "-1e999",
                    "1000000.1", "-1000000.1", "1e7", "abc", "1.5\x00", "1.5\x01", "\x1b1.5",
                    "1.5\x7f", '1.5"x', '"1.5"x', '"1.5']
        for v in feat_bad:
            with self.subTest(feature=v):
                self.rejects(mutate(BASE, 1, 0, v))
        for v in ["", "01", "+1", "1.0", " 1", "1 ", "-0", "1e0", "0x1", "\uff11", "abc", "1\x00"]:
            with self.subTest(label=v):
                self.rejects(mutate(BASE, 1, 2, v))

    def test_structure_and_bounds(self):
        lines = BASE.split("\n")
        big = [[str(i % 2), ["0.%d%s" % (i, "1" * 300), "0.%d%s" % (i + 1000, "2" * 300)]]
               for i in range(900)]
        f24 = tuple("f%d" % i for i in range(24))
        cases = {
            "empty": "", "header only": lines[0] + "\n",
            "ragged long": BASE.replace(lines[1], lines[1] + ",9", 1),
            "ragged short": BASE.replace(lines[1], lines[1].rsplit(",", 1)[0], 1),
            "dup header": to_csv(synth(60, nfeat=3), feats=("a", "b", "b")),
            "ctrl header": BASE.replace("a,b,label", "a,b\x07,label", 1),
            "missing column": BASE.replace("a,b,label", "a,c,label", 1),
            "1001 rows": to_csv(synth(501)[:1001]),
            "oversize >300KB": to_csv(big),
        }
        self.assertGreater(len(cases["oversize >300KB"].encode()), 300 * 1024)
        for name, text in cases.items():
            with self.subTest(name):
                self.rejects(text)
        self.rejects(to_csv(synth(30, nfeat=24), feats=f24), spec(feats=f24))  # 25 columns
        f23 = f24[:23]
        four = custom.partition(to_csv(synth(30, nfeat=23), feats=f23), spec(feats=f23))
        self.assertEqual(sum(map(len, four)), 60)  # 24 columns accepted
        four = custom.partition(to_csv(synth(500)), spec())
        self.assertEqual(sum(map(len, four)), 1000)  # exactly 1000 rows accepted

    def test_value_boundary_accepted(self):
        t = mutate(mutate(BASE, 1, 0, "1000000.0"), 2, 0, "-1000000.0")
        vals = {f[0] for p in custom.partition(t, spec()) for _, f, _ in p}
        self.assertIn(1e6, vals)
        self.assertIn(-1e6, vals)

    def test_label_counts(self):
        self.rejects(to_csv(synth(60, classes=(0,))))
        self.rejects(to_csv(synth(24, classes=tuple(range(11)))))
        four = custom.partition(to_csv(synth(24, classes=tuple(range(10)))), spec())
        for p in four:
            self.assertEqual({l for l, _, _ in p}, set(range(10)))

    def test_label_types(self):
        text = to_csv(synth(60, classes=("cat", "dog")))
        four = custom.partition(text, spec(lt="str"))
        self.assertEqual({l for p in four for l, _, _ in p}, {"cat", "dog"})
        self.rejects(text, spec(lt="int"))

    def test_group_cells(self):
        rows, gs = with_groups(synth(60), 4, str)
        text = to_csv(rows, groups=gs)
        for v in ["", "00", "01", "+1", "-0", "1.0", " 1", "\uff11", "x"]:
            with self.subTest(int_group=v):
                self.rejects(mutate(text, 1, 3, v), spec(group="grp", gt="int"))
        rows, gs = with_groups(synth(60))
        text = to_csv(rows, groups=gs)
        for v in ["", "G\x00", "G\x1b"]:
            with self.subTest(str_group=v):
                self.rejects(mutate(text, 1, 3, v), spec(group="grp", gt="str"))

    def test_spec_exactness(self):
        good = spec(group="grp")
        text = to_csv(*[with_groups(synth(60))[0]], groups=with_groups(synth(60))[1])
        custom.partition(text, good)  # control
        bad = {"drop_" + k: {x: v for x, v in good.items() if x != k} for k in good}
        bad.update({
            "extra key": dict(good, extra=1), "list": [], "none": None, "empty": {}, "str": "x",
            "feat str": dict(good, features="a"), "feat empty": dict(good, features=[]),
            "feat dup": dict(good, features=["a", "a"]), "feat unknown": dict(good, features=["a", "zz"]),
            "feat nonstr": dict(good, features=["a", 1]), "feat has label": dict(good, features=["a", "label"]),
            "label unknown": dict(good, label="zz"), "label nonstr": dict(good, label=1),
            "label in feat": dict(good, label="a"), "group unknown": dict(good, group="zz"),
            "group is label": dict(good, group="label"), "group nonstr": dict(good, group=1),
        })
        for k in ("label_type", "group_type"):
            for v in ("float", "INT", None, 1, ["int"]):
                bad["%s=%r" % (k, v)] = dict(good, **{k: v})
        for name, sp in bad.items():
            with self.subTest(name):
                self.rejects(text, sp)
        self.rejects(BASE, spec(gt="float"))  # group_type validated even when group is None


# -------------------------------------------------------------- partitioning
class PartitionTests(unittest.TestCase):
    rejects = SchemaCsvTests.rejects

    def test_group_isolation_and_zero_group_tag(self):
        for gt, name in (("int", str), ("str", lambda i: "SECRET-GROUP-%03d" % i)):
            with self.subTest(group_type=gt):
                rows, gs = with_groups(synth(80), 4, name)
                text = to_csv(rows, groups=gs)
                four = custom.partition(text, spec(group="grp", gt=gt))
                src = {tuple(float(v) for v in f): g for (_, f), g in zip(rows, gs)}
                self.assertEqual(sum(map(len, four)), 160)
                tags, back = {}, {}
                for p in four:
                    self.assertEqual({l for l, _, _ in p}, {0, 1})
                    for _, f, g in p:
                        self.assertIsInstance(g, str)
                        self.assertTrue(g)
                        tags.setdefault(src[f], set()).add(g)
                        back.setdefault(g, set()).add(src[f])
                self.assertTrue(all(len(v) == 1 for v in tags.values()))
                self.assertTrue(all(len(v) == 1 for v in back.values()))
                sets = [{g for _, _, g in p} for p in four]
                for i in range(4):
                    for j in range(i + 1, 4):
                        self.assertFalse(sets[i] & sets[j])
                if gt == "int":
                    self.assertIn("0", tags)  # the zero group exists and has a non-empty tag
                    self.assertTrue(next(iter(tags["0"])))

    def test_mixed_label_group_rejected(self):
        rows, gs = with_groups(synth(60))
        rows[0] = ["1" if rows[0][0] == "0" else "0", rows[0][1]]
        self.rejects(to_csv(rows, groups=gs), spec(group="grp"))

    def test_transitive_components_stay_together(self):
        rows = synth(60, seed=3)
        zero = [r for r in rows if r[0] == "0"][:2]
        rest = [r for r in rows if r not in zero]
        one = [r for r in rest if r[0] == "1"][:2]
        rest = [r for r in rest if r not in one]
        (_, f1), (_, f2), (_, g1), (_, g2) = zero + one
        tri = [("0", f1, "X1"), ("0", f1, "X2"), ("0", f2, "X2"), ("0", f2, "X3"),
               ("1", g1, "Y1"), ("1", g1, "Y2"), ("1", g2, "Y2"), ("1", g2, "Y3")]
        tri += [(l, f, "U%03d" % i) for i, (l, f) in enumerate(rest)]
        text = to_csv([(l, f) for l, f, _ in tri], groups=[g for _, _, g in tri])
        four = custom.partition(text, spec(group="grp"))
        self.assertEqual(sum(map(len, four)), len(tri))
        where = {}
        for si, p in enumerate(four):
            for _, f, _ in p:
                where.setdefault(f, set()).add(si)
        k = lambda f: tuple(float(v) for v in f)
        for pair in ((f1, f2), (g1, g2)):
            self.assertEqual(len(set().union(*(where[k(f)] for f in pair))), 1)

    def test_benign_duplicates_kept_together_never_dropped(self):
        rows = synth(60, seed=6)
        four = custom.partition(to_csv(rows + [list(rows[0]), list(rows[0])]), spec())
        self.assertEqual(sum(map(len, four)), 122)
        key = tuple(float(v) for v in rows[0][1])
        self.assertEqual(len({i for i, p in enumerate(four) for _, f, _ in p if f == key}), 1)

    def test_contradictory_duplicates_rejected(self):
        rows = synth(60, seed=6)
        other = "1" if rows[0][0] == "0" else "0"
        self.rejects(to_csv(rows + [[other, rows[0][1]]]))
        grows, gs = with_groups(rows)
        self.rejects(to_csv(grows + [[other, rows[0][1]]], groups=gs + ["Z1"]), spec(group="grp"))

    def test_unseen_singleton_and_unsplittable_classes_fail_closed(self):
        base, extra = synth(60, seed=7), extra_class(40)
        self.rejects(to_csv(base + extra[:1]))
        self.rejects(to_csv(base + extra[:3]))
        grows, gs = with_groups(base)
        for n_groups in (1, 3):  # fewer components than splits
            eg = ["C%d" % (i % n_groups) for i in range(len(extra))]
            with self.subTest(components=n_groups):
                self.rejects(to_csv(grows + extra, groups=gs + eg), spec(group="grp"))


# ---------------------------------------------------------------- operations
class OpsTests(unittest.TestCase):
    def test_envelope_and_preview(self):
        s = Sess()
        for b in (None, [], "preview", 1, {}, {"op": "nope"}, {"op": 1}, {"op": None},
                  {"op": "PREVIEW"}, {"text": BASE}, {"op": "preview"},
                  {"op": "preview", "text": None}, {"op": "preview", "text": 5},
                  {"op": "preview", "text": b"a,b\n"}, {"op": "preview", "text": ""}):
            with self.subTest(b=b), self.assertRaises(ValueError):
                s.raw(b)
        r = s.raw({"op": "preview", "text": BASE})
        self.assertEqual(list(r["headers"]), ["a", "b", "label"])
        self.assertIs(type(r["rev"]), int)
        self.assertEqual(r["rev"], 0)
        self.assertEqual(s.rev(), 0)

    def test_rev_required_and_strict(self):
        s = Sess()
        fields = {"train": dict(text=BASE, spec=spec(), cutoff=0.7), "package": {},
                  "activate": dict(package="x", pin="y"), "rollback": {}, "predict": dict(x=ORIGIN)}
        for op, f in fields.items():
            with self.subTest(op=op, rev="missing"), self.assertRaises(ValueError):
                s.raw(dict(f, op=op))
            for bad in (True, False, 0.0, "0", None, -1, 1, 2 ** 40):
                with self.subTest(op=op, rev=bad), self.assertRaises(ValueError):
                    s.raw(dict(f, op=op, rev=bad))
        self.assertEqual(s.rev(), 0)

    def test_train_bumps_rev_and_stale_rev_rejected(self):
        s = Sess()
        r = s.train(BASE)
        self.assertIs(type(r["rev"]), int)
        self.assertGreater(r["rev"], 0)
        self.assertEqual(r["rev"], s.rev())
        self.assertIsInstance(r["report"], dict)
        json.dumps(r["report"])
        with self.assertRaises(ValueError):
            s.call("package", rev=0)
        with self.assertRaises(ValueError):
            s.train(BASE, rev=0)
        s.call("package")  # current rev works

    def test_train_field_validation(self):
        s = Sess()
        for bad in (None, "0.7", True, False, float("nan"), float("inf"), -0.5, 1.5, 2, []):
            with self.subTest(cutoff=bad), self.assertRaises(ValueError):
                s.train(BASE, cutoff=bad)
        for drop in ("text", "spec", "cutoff"):
            b = {"op": "train", "rev": 0, "text": BASE, "spec": spec(), "cutoff": 0.7}
            del b[drop]
            with self.subTest(missing=drop), self.assertRaises(ValueError):
                s.raw(b)
        self.assertEqual(s.rev(), 0)

    def test_release_activate_predict(self):
        s = Sess()
        with self.assertRaises(ValueError):
            s.call("package")
        with self.assertRaises(ValueError):
            s.predict(ORIGIN)
        p = s.release(BASE)
        json.dumps(p)
        for k in ("package", "pin"):
            self.assertIsInstance(p[k], str)
            self.assertTrue(p[k])
        with self.assertRaises(ValueError):
            s.predict(ORIGIN)  # packaged but not activated
        self.assertEqual(s.activate(p)["rev"], s.rev())
        self.assertEqual(s.predict(ORIGIN), 0)
        self.assertEqual(s.predict(FAR), 1)
        self.assertIs(type(s.predict(ORIGIN)), int)
        self.assertEqual(s.call("predict", x=ORIGIN), s.call("predict", x=ORIGIN))
        for bad in ([], [0.0], [0.0, 0.0, 0.0], [float("nan"), 0.0], [float("inf"), 0.0],
                    [1e7, 0.0], ["0", "0"], [None, 0.0], [True, 0.0], "0,0", None, {"a": 0}):
            with self.subTest(x=bad), self.assertRaises(ValueError):
                s.call("predict", x=bad)

    def test_package_tamper_and_rehash(self):
        s = Sess()
        p = s.release(BASE)
        pkg, pin, n = p["package"], p["pin"], len(p["package"])
        bad_pkgs = [flip(pkg, i) for i in (0, n // 4, n // 2, 3 * n // 4, n - 1)]
        bad_pkgs += [pkg + " ", pkg + "\n", pkg[:n // 2], pkg[::-1], ""]
        for bp in bad_pkgs:
            for pn in (pin, sha256hex(bp), flip(pin, 0), ""):
                with self.subTest(pkg=bp[:12], pin=pn[:8]), self.assertRaises(ValueError):
                    s.call("activate", package=bp, pin=pn)
        for bp in (None, 0, b"x", [], {}):
            with self.subTest(pkg=bp), self.assertRaises(ValueError):
                s.call("activate", package=bp, pin=pin)
        for pn in (None, 0, b"x", [], "", flip(pin, len(pin) - 1), pin + "0", pin[:-1]):
            with self.subTest(pin=pn), self.assertRaises(ValueError):
                s.call("activate", package=pkg, pin=pn)
        for arb in (json.dumps({"version": "custom-v1", "evil": True}),
                    base64.b64encode(b'{"version":"custom-v1"}').decode()):
            with self.subTest(arbitrary=arb[:20]), self.assertRaises(ValueError):
                s.call("activate", package=arb, pin=sha256hex(arb))
        with self.assertRaises(ValueError):
            s.predict(ORIGIN)  # nothing slipped through
        s.activate(p)
        with self.assertRaises(ValueError):
            s.call("activate", package=bad_pkgs[0], pin=sha256hex(bad_pkgs[0]))
        self.assertEqual(s.predict(ORIGIN), 0)

    def test_version_tamper_with_rehash_rejected(self):
        s = Sess()
        p = s.release(BASE)
        variants = []
        for txt, rebuild in views(p["package"]):
            for ver in ("custom-v2", "custom-v0"):
                if "custom-v1" in txt:
                    variants.append(rebuild(txt.replace("custom-v1", ver)))
        if not variants:
            self.skipTest("custom-v1 marker not visible in plain/base64 package encoding")
        for v in variants:
            for pn in (p["pin"], sha256hex(v)):
                with self.subTest(pin=pn[:8]), self.assertRaises(ValueError):
                    s.call("activate", package=v, pin=pn)
        with self.assertRaises(ValueError):
            s.predict(ORIGIN)

    def test_stale_release_and_pin_swap(self):
        s = Sess()
        a = s.release(BASE)
        s.activate(a)
        b = s.release(FLIP)
        self.assertNotEqual(a["package"], b["package"])
        for pkg, pin in ((a["package"], a["pin"]), (b["package"], a["pin"]), (a["package"], b["pin"])):
            with self.assertRaises(ValueError):
                s.call("activate", package=pkg, pin=pin)
        self.assertEqual(s.predict(ORIGIN), 0)  # still model A
        s.activate(b)
        self.assertEqual(s.predict(ORIGIN), 1)

    def test_rollback_swaps_last_verified(self):
        s = Sess()
        with self.assertRaises(ValueError):
            s.call("rollback")
        s.activate(s.release(BASE))
        with self.assertRaises(ValueError):
            s.call("rollback")  # only one verified release
        s.activate(s.release(FLIP))
        self.assertEqual(s.predict(ORIGIN), 1)
        self.assertEqual(s.call("rollback")["rev"], s.rev())
        self.assertEqual(s.predict(ORIGIN), 0)
        s.call("rollback")
        self.assertEqual(s.predict(ORIGIN), 1)

    def test_failed_eval_cannot_release_and_active_model_unaffected(self):
        noise = to_csv(synth(60, sep=0.0, seed=11))
        for name, text, cutoff in (("noise", noise, 0.7), ("cutoff1", BASE, 1.0)):
            with self.subTest(name):
                s = Sess()
                s.activate(s.release(BASE))
                try:
                    s.train(text, cutoff=cutoff)
                except ValueError:
                    pass  # failing closed at train time is acceptable
                else:
                    with self.assertRaises(ValueError):
                        s.call("package")
                self.assertEqual(s.predict(ORIGIN), 0)
                self.assertEqual(s.predict(FAR), 1)

    def test_malformed_train_leaves_active_model(self):
        s = Sess()
        s.activate(s.release(BASE))
        rev = s.rev()
        with self.assertRaises(ValueError):
            s.train(mutate(BASE, 1, 0, "nan"))
        self.assertEqual(s.rev(), rev)
        self.assertEqual(s.predict(ORIGIN), 0)

    def test_no_raw_rows_or_ids_in_outputs(self):
        marker = "4.12345678"
        rows = synth(60, seed=2)
        rows[0][1][0] = marker
        rows, gs = with_groups(rows)
        s = Sess()
        tr = s.train(to_csv(rows, groups=gs), spec(group="grp"))
        p = s.call("package")
        blob = json.dumps(tr) + json.dumps(p) + "".join(t for t, _ in views(p["package"]))
        for needle in ("SECRET", marker):
            self.assertNotIn(needle, blob)

    def test_instance_isolation(self):
        a, b = Sess(), Sess()
        p = a.release(BASE)
        a.activate(p)
        self.assertGreater(a.rev(), 0)
        self.assertEqual(b.rev(), 0)
        for fn in (lambda: b.predict(ORIGIN), lambda: b.activate(p), lambda: b.call("package"),
                   lambda: b.call("rollback")):
            with self.assertRaises(ValueError):
                fn()


# ------------------------------------------------------- numerical oracle
class NumericTests(unittest.TestCase):
    def check(self, text, sp):
        four = custom.partition(text, sp)
        rep = analyze(*four, cutoff=0.7)
        json.dumps(rep)
        self.assertIsInstance(rep["gate"], bool)
        self.assertIn(rep["selected"], rep["temperatures"])
        got = rep["accuracy"]["validation"]["shrunk_centroid"]
        self.assertAlmostEqual(got, oracle(four[0], four[1]), places=9)
        return four, rep

    def test_oracle_matches_two_class_and_grouped_three_class(self):
        self.check(BASE, spec())
        rows, gs = with_groups(synth(60, classes=(0, 1, 2), seed=4), 4, str)
        self.check(to_csv(rows, groups=gs), spec(group="grp", gt="int"))

    def test_oracle_tie_rule_lowest_label(self):
        fit, val, cal, test = sym_lists()
        want = oracle(fit, val)
        self.assertNotEqual(want, oracle(fit, val, reverse=True))  # fixture detects tie rule
        rep = analyze(fit, val, cal, test, cutoff=0.7)
        self.assertAlmostEqual(rep["accuracy"]["validation"]["shrunk_centroid"], want, places=9)

    def test_cutoff_one_always_refused(self):
        _, rep = self.check(BASE, spec())
        self.assertTrue(rep["gate"], "well-separated fixture should pass at 0.7")
        four = custom.partition(BASE, spec())
        for c in (1, 1.0):
            with self.subTest(cutoff=c):
                r = analyze(*four, cutoff=c)
                self.assertIs(r["gate"], False)
                self.assertTrue(r["reasons"])
        noise = custom.partition(to_csv(synth(60, sep=0.0, seed=11)), spec())
        self.assertIs(analyze(*noise, cutoff=0.7)["gate"], False)


# ----------------------------------------------------------- public datasets
WINE_FEATS = tuple("f%d" % i for i in range(1, 14))


@unittest.skipUnless(find("wine.data"), "wine.data not available")
class WineBenchmark(unittest.TestCase):
    def test_wine_with_synthetic_header(self):
        with open(find("wine.data"), encoding="utf-8") as fh:
            lines = [l.strip() for l in fh if l.strip()]
        text = "target," + ",".join(WINE_FEATS) + "\n" + "\n".join(lines) + "\n"
        sp = spec(feats=WINE_FEATS, label="target")
        if contradiction(text, WINE_FEATS, "target"):
            with self.assertRaises(ValueError):
                custom.partition(text, sp)
            return
        four = custom.partition(text, sp)
        self.assertEqual(sum(map(len, four)), len(lines))
        for p in four:
            self.assertEqual({l for l, _, _ in p}, {1, 2, 3})
        rep = analyze(*four, cutoff=0.7)
        exp = oracle(four[0], four[1])
        self.assertAlmostEqual(rep["accuracy"]["validation"]["shrunk_centroid"], exp, places=9)
        self.assertGreaterEqual(exp, 0.85)
        self.assertGreaterEqual(rep["accuracy"]["test"][rep["selected"]], 0.8)
        s = Sess()
        report = s.train(text, sp)["report"]
        if isinstance(report, dict) and "accuracy" in report:
            self.assertAlmostEqual(report["accuracy"]["validation"]["shrunk_centroid"], exp, places=9)
        gate = report.get("gate") if isinstance(report, dict) else None
        if gate is True:
            s.activate(s.call("package"))
        elif gate is False:
            with self.assertRaises(ValueError):
                s.call("package")


@unittest.skipUnless(find("iris.csv"), "iris.csv not available")
class IrisFixture(unittest.TestCase):
    def test_contradictions_disclosed_never_dropped(self):
        with open(find("iris.csv"), encoding="utf-8", newline="") as fh:
            text = fh.read()
        sp = spec(feats=("x", "y"), label="label")
        n = len(src_rows(text, ("x", "y"), "label"))
        if contradiction(text, ("x", "y"), "label"):
            with self.assertRaisesRegex(ValueError, r"(?i)contradict|duplicate|conflict|identical"):
                custom.partition(text, sp)
            with self.assertRaises(ValueError):
                Sess().train(text, sp)
        else:
            self.assertEqual(sum(map(len, custom.partition(text, sp))), n)


if __name__ == "__main__":
    unittest.main()

# ------------------------------------------------------------- QA CRITIQUE
# 1. Authored blind: never executed against an implementation. Names are
#    inferred from the brief: module `custom` exporting CustomMixin/preview/
#    partition, spec keys features/label/group/label_type/group_type, result
#    keys headers/rev/report/package/pin/label, and partition() raising
#    ValueError. A mismatch shows up as a KeyError or ImportError rather than
#    a meaningful failure.
# 2. Report shape is only assumed. The oracle is checked against
#    REPORT.analyze (accuracy.validation.shrunk_centroid), but the train
#    `report` is compared only when it contains "accuracy"/"gate". That
#    conditional check can pass silently; tighten it once the schema is fixed.
# 3. Assumed behaviours the brief leaves open: train bumps rev (>0); package,
#    activate, rollback and predict accept the current rev; rollback with one
#    verified release raises and a second rollback swaps back; a failed-gate
#    train makes package raise; bool/float revs and cutoffs are rejected; the
#    version marker is visible in plain or base64 package text, else the test
#    skips; the pin is not case-insensitive.
# 4. Weak spots: strict-quote cases mostly fail at float parsing regardless of
#    quote handling, so they do not prove csv strict mode. The oversize case
#    relies on 300-digit floats being otherwise valid. The gate-fail case
#    (zero-separation noise) and gate-pass case (well-separated blobs) depend
#    on the gate's statistics. Gate and bootstrap seeding is not checked for
#    determinism.
# 5. Not covered: lock/concurrency, time and memory bounds, multibyte UTF-8
#    byte-vs-char limits, BOM/CRLF/blank-line handling, extra top-level op
#    keys, diagnostics key names, group-count and overlap-check contents
#    (key names unspecified), cutoff 0 and the lower boundary, negative
#    labels, and exactly-four-component splits.
# 6. The oracle shares one interpretation with the spec text: SD floor is
#    max(sd, 0.1*mean(sd)). The tie fixture is built so a wrong tie rule
#    changes accuracy by 1/17, which keeps that check sensitive.
# 7. Iris and Wine are skipped when absent (set CUSTOM_TEST_DATA). Iris is
#    expected to be rejected if it holds contradictory identical petal
#    measurements, and the test derives that expectation independently from
#    the file. No personal data is used anywhere.
