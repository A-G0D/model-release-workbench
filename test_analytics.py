# MIT License. Copyright (c) 2026 Project contributors.
"""Independent tests for analytics.analyze.

Uses only the public contract: analytics.analyze, B.fit/standardize/scores/grid,
B.partitions and B.reference. The oracle below recomputes metrics directly
from the backend and a majority-class baseline, not from analytics internals.
"""

import copy
import itertools
import json
import math
import random
import unittest
from pathlib import Path

import backend as B
import analytics

HERE = Path(__file__).resolve().parent
MA, MB = "shrunk_centroid", "diag_gaussian"
MODELS = (MA, MB)
CUT = 0.65
CENTERS = {0: (0.0, 0.0, 0.0), 1: (7.0, 0.0, 0.0), 2: (0.0, 7.0, 0.0)}
SCALES = {0: 0.7, 1: 1.0, 2: 1.8}


def make_rows(rng, split, counts, per_group=None):
    per_group = per_group or {}
    rows = []
    for label, n in sorted(counts.items()):
        pg = per_group.get(label, 1)
        for i in range(n):
            f = tuple(c + rng.gauss(0, SCALES[label]) for c in CENTERS[label])
            rows.append((label, f, "%s-%d-%d" % (split, label, i // pg)))
    return rows


def base_splits(seed=11):
    rng = random.Random(seed)
    return {
        "fit": make_rows(rng, "fit", {0: 30, 1: 30, 2: 30}, {0: 3, 1: 3, 2: 3}),
        "validation": make_rows(rng, "val", {0: 15, 1: 15, 2: 15}, {0: 3, 1: 3, 2: 3}),
        "calibration": make_rows(rng, "cal", {0: 15, 1: 15, 2: 15}, {0: 3, 1: 3, 2: 3}),
        "test": make_rows(rng, "test", {0: 20, 1: 20, 2: 20}, {0: 4, 1: 4, 2: 4}),
    }


def run(sp, cutoff=CUT):
    return analytics.analyze(sp["fit"], sp["validation"], sp["calibration"], sp["test"], cutoff=cutoff)


def argmax(v):
    return max(range(len(v)), key=v.__getitem__)


def softmax(logits, t):
    s = [x / t for x in logits]
    m = max(s)
    e = [math.exp(x - m) for x in s]
    return [x / sum(e) for x in e]


class Oracle:
    """Independent recomputation from backend primitives."""

    def __init__(self, sp, cutoff=CUT):
        self.sp = sp
        self.cutoff = cutoff
        self.labels = sorted({r[0] for r in sp["fit"]})
        self.mean, self.scale, self.params = B.fit(sp["fit"], self.labels)
        self.val_acc = {k: self.acc(k, sp["validation"]) for k in MODELS}
        self.selected = MB if self.val_acc[MB] > self.val_acc[MA] else MA
        self.temps = {k: self.calibrate(k) for k in MODELS}
        self.test_acc = {k: self.acc(k, sp["test"]) for k in MODELS}

    def logits(self, kind, feats):
        z = B.standardize(feats, self.mean, self.scale)
        return list(B.scores(kind, self.params[kind], z))

    def predict(self, kind, rows):
        return [self.labels[argmax(self.logits(kind, r[1]))] for r in rows]

    def acc(self, kind, rows):
        return sum(p == r[0] for p, r in zip(self.predict(kind, rows), rows)) / len(rows)

    def calibrate(self, kind):
        best = None
        for t in B.grid:
            loss = 0.0
            for r in self.sp["calibration"]:
                p = softmax(self.logits(kind, r[1]), t)
                py = p[self.labels.index(r[0])] if r[0] in self.labels else 0.0
                loss -= math.log(max(py, 1e-12))
            if best is None or loss < best[0]:
                best = (loss, t)
        return best[1]

    def conf_pred(self, rows, kind=None, temp=None):
        kind = kind or self.selected
        temp = temp or self.temps[kind]
        out = []
        for r in rows:
            p = softmax(self.logits(kind, r[1]), temp)
            i = argmax(p)
            out.append((p[i], self.labels[i]))
        return out

    def point(self, rows, t):
        cp = self.conf_pred(rows)
        acc = [(c, p == r[0]) for (c, p), r in zip(cp, rows) if t < 1.0 and c >= t]
        cov = len(acc) / len(rows)
        risk = (sum(1 for _, g in acc if not g) / len(acc)) if acc else None
        return cov, risk

    def confident_errors(self, rows):
        return sum(1 for (c, p), r in zip(self.conf_pred(rows), rows) if c >= 0.9 and p != r[0])

    def gate(self, rows):
        cov, risk = self.point(rows, self.cutoff)
        sel_test = self.test_acc[self.selected] if rows is self.sp["test"] else self.acc(self.selected, rows)
        return (self.val_acc[self.selected] >= 0.65 and sel_test >= 0.65
                and risk is not None and (1 - risk) >= 0.70 and cov >= 0.5)


def majority_accuracy(fit, test):
    counts = {}
    for r in fit:
        counts[r[0]] = counts.get(r[0], 0) + 1
    top = max(sorted(counts), key=counts.__getitem__)
    return sum(1 for r in test if r[0] == top) / len(test)


class Base(unittest.TestCase):
    def assertClose(self, a, b, tol=1e-9, path="report"):
        if isinstance(a, dict) and isinstance(b, dict):
            self.assertEqual(sorted(a), sorted(b), path)
            for k in a:
                self.assertClose(a[k], b[k], tol, path + "." + str(k))
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            self.assertEqual(len(a), len(b), path)
            for i, (x, y) in enumerate(zip(a, b)):
                self.assertClose(x, y, tol, "%s[%d]" % (path, i))
        elif (isinstance(a, float) or isinstance(b, float)) and a is not None and b is not None \
                and not isinstance(a, bool):
            self.assertLessEqual(abs(a - b), tol, path)
        else:
            self.assertEqual(a, b, path)

    def acc_of(self, rep, which, model):
        a = rep["accuracy"]
        for get in (lambda: a[which][model], lambda: a[model][which]):
            try:
                return get()
            except (KeyError, TypeError):
                pass
        self.fail("accuracy layout not recognised; expected accuracy[heldout][model] or accuracy[model][heldout]")

    def curve_at(self, rep, t):
        hits = [c for c in rep["curve"] if abs(c["threshold"] - t) < 1e-12]
        self.assertEqual(len(hits), 1, "threshold %r missing or duplicated" % t)
        return hits[0]


class SyntheticTests(Base):
    @classmethod
    def setUpClass(cls):
        cls.sp = base_splits()
        cls.rep = run(cls.sp)
        cls.orc = Oracle(cls.sp)

    def test_structure_and_json(self):
        rep = self.rep
        for k in ("selected", "temperatures", "accuracy", "delta", "ci", "test_groups", "repeats",
                  "curve", "subgroups", "confident_errors", "gate", "reasons"):
            self.assertIn(k, rep)
        self.assertIn(rep["selected"], MODELS)
        self.assertEqual(sorted(rep["temperatures"]), sorted(MODELS))
        self.assertEqual(len(rep["ci"]), 2)
        self.assertLessEqual(rep["ci"][0], rep["ci"][1])
        self.assertEqual(rep["test_groups"], 15)
        self.assertEqual(len(rep["repeats"]), 5)
        for r in rep["repeats"]:
            for m in MODELS:
                self.assertIn(m, r)
                self.assertTrue(0.0 <= r[m] <= 1.0)
        self.assertIsInstance(rep["gate"], bool)
        self.assertIsInstance(rep["reasons"], list)
        self.assertEqual(json.loads(json.dumps(rep)), rep)
        blob = json.dumps(rep)
        self.assertNotIn(self.sp["test"][0][2], blob)  # no raw group ids leak into the report

    def test_deterministic_and_inputs_untouched(self):
        sp = copy.deepcopy(self.sp)
        r1, r2 = run(sp), run(sp)
        self.assertEqual(r1, r2)
        self.assertEqual(sp, self.sp)

    def test_matches_independent_oracle(self):
        rep, orc = self.rep, self.orc
        self.assertEqual(rep["selected"], orc.selected)
        for m in MODELS:
            self.assertAlmostEqual(rep["temperatures"][m], orc.temps[m], places=9)
            self.assertAlmostEqual(self.acc_of(rep, "validation", m), orc.val_acc[m], places=9)
            self.assertAlmostEqual(self.acc_of(rep, "test", m), orc.test_acc[m], places=9)
        self.assertAlmostEqual(rep["delta"], orc.test_acc[MB] - orc.test_acc[MA], places=9)
        self.assertEqual(rep["confident_errors"], orc.confident_errors(self.sp["test"]))
        majority = majority_accuracy(self.sp["fit"], self.sp["test"])
        self.assertGreater(orc.test_acc[orc.selected], majority)
        self.assertEqual(rep["gate"], orc.gate(self.sp["test"]))

    def test_curve_matches_oracle_and_edges(self):
        rep, orc = self.rep, self.orc
        for t in (0.0, 1.0, CUT):
            point = self.curve_at(rep, t)
            cov, risk = orc.point(self.sp["test"], t)
            self.assertAlmostEqual(point["coverage"], cov, places=9)
            if risk is None:
                self.assertIsNone(point["risk"])
            else:
                self.assertAlmostEqual(point["risk"], risk, places=9)
        self.assertEqual(self.curve_at(rep, 0.0)["coverage"], 1.0)
        one = self.curve_at(rep, 1.0)
        self.assertEqual(one["coverage"], 0.0)
        self.assertIsNone(one["risk"])
        cov = [c["coverage"] for c in sorted(rep["curve"], key=lambda c: c["threshold"])]
        self.assertEqual(cov, sorted(cov, reverse=True))
        for c in rep["curve"]:
            self.assertEqual(c["risk"] is None, c["coverage"] == 0)

    def test_extreme_cutoffs(self):
        r1 = run(self.sp, cutoff=1.0)
        self.assertFalse(r1["gate"])
        self.assertTrue(r1["reasons"])
        self.assertEqual(self.curve_at(r1, 1.0)["coverage"], 0.0)
        r0 = run(self.sp, cutoff=0.0)
        self.assertEqual(self.curve_at(r0, 0.0)["coverage"], 1.0)
        self.assertAlmostEqual(self.curve_at(r0, 0.0)["risk"], 1 - self.orc.test_acc[self.orc.selected], places=9)
        self.assertEqual(r0["selected"], self.rep["selected"])

    def test_test_relabel_changes_nothing_upstream(self):
        sp = dict(self.sp)
        sp["test"] = [((r[0] + 1) % 3, r[1], r[2]) for r in self.sp["test"]]
        rep = run(sp)
        self.assertEqual(rep["selected"], self.rep["selected"])
        self.assertEqual(rep["temperatures"], self.rep["temperatures"])
        self.assertEqual(rep["repeats"], self.rep["repeats"])
        self.assertEqual(rep["test_groups"], self.rep["test_groups"])

    def test_failed_gate_reports_reasons(self):
        sp = dict(self.sp)
        sp["test"] = [((r[0] + 1) % 3, r[1], r[2]) for r in self.sp["test"]]
        rep = run(sp)
        self.assertFalse(rep["gate"])
        self.assertTrue(rep["reasons"])
        self.assertTrue(all(isinstance(x, str) and x for x in rep["reasons"]))
        self.assertEqual(rep["gate"], Oracle(sp).gate(sp["test"]))

    def test_adversarial_relabel_creates_confident_errors(self):
        orc = self.orc
        cp = orc.conf_pred(self.sp["test"])
        new_test = []
        for (c, p), r in zip(cp, self.sp["test"]):
            label = (p + 1) % 3 if c >= 0.9 else r[0]
            new_test.append((label, r[1], r[2]))
        sp = dict(self.sp)
        sp["test"] = new_test
        expected = sum(1 for (c, p) in cp if c >= 0.9)
        self.assertGreater(expected, 0)
        rep = run(sp)
        self.assertEqual(rep["selected"], self.rep["selected"])
        self.assertEqual(rep["temperatures"], self.rep["temperatures"])
        self.assertGreaterEqual(rep["confident_errors"], expected)
        self.assertEqual(rep["confident_errors"], orc.confident_errors(new_test))

    def test_tiny_subgroup_warns_but_gate_follows_thresholds(self):
        rng = random.Random(5)
        sp = dict(self.sp)
        sp["test"] = make_rows(rng, "tt", {0: 30, 1: 25, 2: 4}, {1: 5})
        rep = run(sp)
        by = {s["label"]: s for s in rep["subgroups"]}
        self.assertEqual({k: by[k]["n"] for k in by}, {0: 30, 1: 25, 2: 4})
        self.assertFalse(by[0]["warning"])
        self.assertTrue(by[1]["warning"])   # 25 rows but only 5 groups
        self.assertTrue(by[2]["warning"])   # n < 20
        self.assertEqual(rep["gate"], Oracle(sp).gate(sp["test"]))
        self.assertTrue(all(isinstance(s["warning"], bool) for s in rep["subgroups"]))

    def test_calibration_is_fixed_and_repeats_ignore_calibration_and_test(self):
        rng = random.Random(77)
        sp = dict(self.sp)
        sp["test"] = make_rows(rng, "t2", {0: 12, 1: 12, 2: 12}, {0: 3, 1: 3, 2: 3})
        rep = run(sp)
        self.assertEqual(rep["temperatures"], self.rep["temperatures"])
        self.assertEqual(rep["repeats"], self.rep["repeats"])
        sp2 = dict(self.sp)
        sp2["calibration"] = [((r[0] + 1) % 3, r[1], r[2]) for r in self.sp["calibration"]]
        rep2 = run(sp2)
        self.assertEqual(rep2["selected"], self.rep["selected"])
        self.assertEqual(rep2["repeats"], self.rep["repeats"])

    def test_row_order_invariance(self):
        rng = random.Random(3)
        sp = {}
        for k, rows in self.sp.items():
            rows = list(rows)
            rng.shuffle(rows)
            sp[k] = rows
        self.assertClose(run(sp), self.rep, tol=1e-9)

    def test_leakage_rejected(self):
        sp = self.sp

        def mutated(name, row):
            out = {k: list(v) for k, v in sp.items()}
            out[name].append(row)
            return out

        dup = sp["fit"][0][1]
        with self.subTest("duplicate features fit/test"):
            with self.assertRaises(ValueError):
                run(mutated("test", (0, dup, "fresh")))
        with self.subTest("shared group validation/calibration"):
            g = sp["validation"][0][2]
            with self.assertRaises(ValueError):
                run(mutated("calibration", (1, (50.0, 51.0, 52.0), g)))
        for a, b in itertools.combinations(("fit", "validation", "calibration", "test"), 2):
            with self.subTest("chain %s/%s" % (a, b)):
                out = {k: list(v) for k, v in sp.items()}
                out[a].append((0, (90.0, 1.0, 1.0), "chain-g"))
                out[a].append((0, (91.0, 1.0, 1.0), "chain-g"))
                out[b].append((0, (91.0, 1.0, 1.0), "chain-z"))
                with self.assertRaises(ValueError):
                    run(out)

    def test_non_leaks_accepted(self):
        out = {k: list(v) for k, v in self.sp.items()}
        out["fit"] += [(0, (60.0, 1.0, 1.0), "w"), (0, (61.0, 1.0, 1.0), "w"), (0, (61.0, 2.0, 1.0), None)]
        out["validation"].append((0, (62.0, 1.0, 1.0), ""))
        out["calibration"].append((0, (63.0, 1.0, 1.0), ""))  # empty group is not a shared group
        out["test"].append((0, (64.0, 1.0, 1.0), None))
        run(out)

    def test_few_groups_refused(self):
        sp = dict(self.sp)
        sp["test"] = [(r[0], r[1], "only") for r in self.sp["test"]]
        with self.assertRaises(ValueError):
            run(sp)
        sp["test"] = self.sp["test"][:1]
        with self.assertRaises(ValueError):
            run(sp)

    def _models(self):
        return self.orc

    def test_bootstrap_unequal_groups_all_agree(self):
        orc = self.orc
        rng = random.Random(21)
        rows, sizes = [], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        for gi, size in enumerate(sizes):
            for j in range(size):
                label = (gi + j) % 3
                f = tuple(c + rng.gauss(0, 0.2) for c in CENTERS[label])
                rows.append((label, f, "u%d" % gi))
        for m in MODELS:
            if orc.acc(m, rows) != 1.0:
                self.skipTest("constructed rows not classified perfectly by both models")
        sp = dict(self.sp)
        sp["test"] = rows
        rep = run(sp)
        self.assertEqual(rep["test_groups"], len(sizes))
        self.assertEqual(rep["delta"], 0)
        self.assertEqual(rep["ci"], [0, 0])

    def test_bootstrap_unequal_groups_vs_independent_resampling(self):
        orc = self.orc
        rng = random.Random(5)
        disagree = []
        for _ in range(6000):
            a, b = rng.sample((0, 1, 2), 2)
            u = rng.random()
            f = tuple(CENTERS[a][i] + (CENTERS[b][i] - CENTERS[a][i]) * u + rng.gauss(0, 2.0) for i in range(3))
            row = (0, f, None)
            pa, pb = orc.predict(MA, [row])[0], orc.predict(MB, [row])[0]
            if pa != pb:
                disagree.append((f, pa, pb))
            if len(disagree) >= 11:
                break
        if len(disagree) < 11:
            self.skipTest("could not find enough points where the models disagree")
        rows = []
        for f, pa, pb in disagree[:8]:
            rows.append((pb, f, "big"))          # B right, A wrong, one large group
        for i, (f, pa, pb) in enumerate(disagree[8:11]):
            rows.append((pa, f, "single%d" % i))  # A right, B wrong
        for gi in range(10):
            for j in range(3):
                label = (gi + j) % 3
                f = tuple(c + rng.gauss(0, 0.2) for c in CENTERS[label])
                rows.append((label, f, "agree%d" % gi))
        sizes = {}
        d = {}
        for r in rows:
            sizes[r[2]] = sizes.get(r[2], 0) + 1
        pa, pb = orc.predict(MA, rows), orc.predict(MB, rows)
        for r, x, y in zip(rows, pa, pb):
            d[r[2]] = d.get(r[2], 0) + (y == r[0]) - (x == r[0])
        if any(d[g] != 0 for g in d if g.startswith("agree")):
            self.skipTest("agreeing rows were not classified identically")
        sp = dict(self.sp)
        sp["test"] = rows
        rep = run(sp)
        keys = sorted(sizes)
        self.assertEqual(rep["test_groups"], len(keys))
        self.assertAlmostEqual(rep["delta"], sum(d.values()) / len(rows), places=9)

        def mc(units, seed, draws=20000):
            r = random.Random(seed)
            out = []
            for _ in range(draws):
                pick = [units[r.randrange(len(units))] for _ in units]
                out.append(sum(x[1] for x in pick) / sum(x[0] for x in pick))
            out.sort()
            return out[int(0.025 * draws)], out[int(0.975 * draws) - 1]

        group_ci = mc([(sizes[g], d[g]) for g in keys], 99)
        row_ci = mc([(1, (d[r[2]] / sizes[r[2]])) for r in rows], 98)
        self.assertAlmostEqual(rep["ci"][0], group_ci[0], delta=0.04)
        self.assertAlmostEqual(rep["ci"][1], group_ci[1], delta=0.04)
        w, gw, rw = rep["ci"][1] - rep["ci"][0], group_ci[1] - group_ci[0], row_ci[1] - row_ci[0]
        if abs(gw - rw) > 0.02:
            self.assertLess(abs(w - gw), abs(w - rw))


class FixtureTests(Base):
    def _raw(self, schema):
        try:
            if schema == "digits-v2":
                return ((HERE / "train.csv").read_bytes(), (HERE / "test.csv").read_bytes())
            return (HERE / "wine.data").read_bytes()
        except OSError:
            self.skipTest("fixture file missing for %s" % schema)

    @staticmethod
    def _four(parts):
        names = ("fit", "validation", "calibration", "test")
        if isinstance(parts, dict):
            return tuple(parts[n] for n in names)
        return tuple(parts)[:4]

    def _check(self, schema):
        raw = self._raw(schema)
        sp = dict(zip(("fit", "validation", "calibration", "test"), self._four(B.partitions(schema, raw, None, CUT))))
        rep = analytics.analyze(sp["fit"], sp["validation"], sp["calibration"], sp["test"], cutoff=CUT)
        ref = B.reference(schema, raw, None, CUT)
        orc = Oracle(sp)
        self.assertEqual(rep["selected"], ref["selected"])
        self.assertEqual(rep["selected"], orc.selected)
        self.assertAlmostEqual(rep["temperatures"][rep["selected"]], ref["temperature"], places=6)
        self.assertAlmostEqual(self.acc_of(rep, "test", rep["selected"]), ref["test_accuracy"], places=9)
        if isinstance(ref.get("validation"), float):
            self.assertAlmostEqual(self.acc_of(rep, "validation", rep["selected"]), ref["validation"], places=9)
        self.assertEqual(rep["gate"], ref["gate"])
        self.assertAlmostEqual(self.curve_at(rep, CUT)["coverage"], ref["coverage"], places=9)
        self.assertGreaterEqual(self.acc_of(rep, "test", rep["selected"]), majority_accuracy(sp["fit"], sp["test"]))
        test = sp["test"]
        named = {r[2] for r in test if r[2]}
        expected_groups = len(named) + sum(1 for r in test if not r[2])
        self.assertEqual(rep["test_groups"], expected_groups)
        self.assertEqual(rep, analytics.analyze(sp["fit"], sp["validation"], sp["calibration"], sp["test"], cutoff=CUT))
        self.assertEqual(sum(s["n"] for s in rep["subgroups"]), len(test))

    def test_digits(self):
        self._check("digits-v2")

    def test_wine(self):
        self._check("wine-v2")


if __name__ == "__main__":
    unittest.main()
