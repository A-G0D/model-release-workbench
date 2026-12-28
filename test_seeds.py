"""Seeds CSV tests for the shrunk_centroid model.

Assumptions about the code under test (adjust if your API differs):
  * partition(text, spec) returns four lists of (label, features, group). The
    first three are train, validation and test. Every data row lands in exactly
    one of the four lists.
  * custom(...) returns a report (or a dict containing it under "report") with
    report["accuracy"]["validation"]["shrunk_centroid"] and the same for "test".
    Accuracies are fractions in [0, 1].

The seeds.csv location is taken from $SEEDS_CSV, then the directory of this
file, then the current directory. A missing file is a test error, not a skip.
"""
import csv
import io
import math
import os
import re
import unittest

from custom import CustomMixin, partition

HEADERS = ["area", "perimeter", "compactness", "length", "width",
           "asymmetry", "groove", "variety"]
CUTOFF = 0.65
JS_MAX_SAFE = 9007199254740991

NUM_RE = re.compile(
    r'\A-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z', re.ASCII)
SAFEINT_EXPR = "abs(int(s)) <= 9007199254740991"
NUMERIC_EXPR = "type(x) in (int, float) and abs(x) <= 1000000"


def load_seeds_text():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.environ.get("SEEDS_CSV"),
                  os.path.join(here, "seeds.csv"),
                  os.path.join(os.getcwd(), "seeds.csv")]
    for path in candidates:
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8", newline="") as fh:
                return fh.read()
    raise FileNotFoundError("seeds.csv not found; set SEEDS_CSV or place it next to this test")


def make_spec(text):
    headers = next(csv.reader(io.StringIO(text)))
    return dict(features=list(headers[:7]), label=headers[-1], group=None,
                label_type="int", group_type="int")


def oracle_accuracy(train, rows):
    """Independent shrunk-centroid implementation.

    Population SD per feature, floored at 0.1 * mean SD; standardize with train
    mean/SD; class means of standardized features scaled by n/(n+5); nearest
    Euclidean centroid, ties to the lowest label.
    """
    n = len(train)
    d = len(train[0][1])
    means = [sum(r[1][j] for r in train) / n for j in range(d)]
    sds = [math.sqrt(sum((r[1][j] - means[j]) ** 2 for r in train) / n)
           for j in range(d)]
    floor = 0.1 * (sum(sds) / d)
    sds = [max(s, floor) for s in sds]

    def z(f):
        return [(f[j] - means[j]) / sds[j] for j in range(d)]

    by_label = {}
    for label, feats, _g in train:
        by_label.setdefault(label, []).append(z(feats))
    centroids = {}
    for label, zs in by_label.items():
        k = len(zs)
        shrink = k / (k + 5)
        centroids[label] = [shrink * sum(v[j] for v in zs) / k for j in range(d)]

    def predict(feats):
        zf = z(feats)
        best = min(((sum((zf[j] - c[j]) ** 2 for j in range(d)), lab)
                    for lab, c in centroids.items()))
        return best[1]

    correct = sum(1 for label, feats, _g in rows if predict(feats) == label)
    return correct / len(rows)


class SeedsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = load_seeds_text()
        cls.spec = make_spec(cls.text)

    def test_file_shape(self):
        rows = list(csv.reader(io.StringIO(self.text)))
        self.assertEqual(rows[0], HEADERS)
        self.assertEqual(len(rows) - 1, 210)
        self.assertEqual(self.spec["features"], HEADERS[:7])
        self.assertEqual(self.spec["label"], "variety")

    def test_partition_covers_all_rows(self):
        parts = partition(self.text, self.spec)
        self.assertEqual(len(parts), 4)
        self.assertEqual(sum(len(p) for p in parts), 210)
        for label, feats, group in parts[0]:
            self.assertIsInstance(label, int)
            self.assertIsInstance(feats, tuple)
            self.assertEqual(len(feats), 7)
            self.assertRegex(group, r"^r:[0-9]+$")

    def test_accuracies_match_oracle(self):
        result = CustomMixin().custom(dict(op="train", rev=0, text=self.text,
                                           spec=self.spec, cutoff=CUTOFF))
        report = result.get("report", result)
        acc = report["accuracy"]
        train, val, _rest, test = partition(self.text, self.spec)
        self.assertGreater(len(train), 0)
        for name, rows in (("validation", val), ("test", test)):
            self.assertGreater(len(rows), 0)
            expected = oracle_accuracy(train, rows)
            self.assertAlmostEqual(acc[name]["shrunk_centroid"], expected,
                                   places=9, msg=name)

    def _mutate(self, col, value):
        lines = self.text.splitlines()
        fields = lines[1].split(",")
        fields[col] = value
        lines[1] = ",".join(fields)
        return "\n".join(lines) + "\n"

    def _all_rows(self, text):
        out = []
        for part in partition(text, self.spec):
            out.extend(part)
        return out

    def test_js_unsafe_integer_label_rejected(self):
        unsafe = str(JS_MAX_SAFE + 2)
        bad = self.text.replace(",1\n", "," + unsafe + "\n")
        try:
            rows = self._all_rows(bad)
        except ValueError as err:
            self.assertIn("safe integer", str(err))
            return
        self.assertNotIn(JS_MAX_SAFE + 2, [r[0] for r in rows])
        self.assertLess(len(rows), 210)

    def test_js_max_safe_integer_label_accepted(self):
        ok = self.text.replace(",1\n", "," + str(JS_MAX_SAFE) + "\n")
        rows = self._all_rows(ok)
        self.assertEqual(len(rows), 210)
        self.assertIn(JS_MAX_SAFE, [r[0] for r in rows])

    def test_dot_28_accepted_in_data(self):
        text = self._mutate(2, ".28")
        rows = self._all_rows(text)
        self.assertEqual(len(rows), 210)
        self.assertTrue(any(abs(r[1][2] - 0.28) < 1e-12 for r in rows))

    def test_regex_cases(self):
        for good in [".28", "-.28", "0", "-12", "3.14", "1e5", "1E+5",
                     "2.5e-3", ".5e2"]:
            self.assertIsNotNone(NUM_RE.match(good), good)
        for bad in ["1.", "-", ".", "+1", " 1", "1 ", "1\n", "1e", "1e+",
                    "1.e5", "--1", "\u0661\u0662", "1,5", ""]:
            self.assertIsNone(NUM_RE.match(bad), repr(bad))

    def test_safeint_expression(self):
        def f(s):
            return abs(int(s)) <= 9007199254740991
        self.assertTrue(f("9007199254740991"))
        self.assertTrue(f("-9007199254740991"))
        self.assertFalse(f("9007199254740992"))
        self.assertFalse(f("-9007199254740992"))

    def test_numeric_expression(self):
        def f(x):
            return type(x) in (int, float) and abs(x) <= 1000000
        self.assertTrue(f(0))
        self.assertTrue(f(1000000))
        self.assertTrue(f(-1e6))
        self.assertFalse(f(1000001))
        self.assertFalse(f(10 ** 400))
        self.assertFalse(f(float("inf")))
        self.assertFalse(f(float("nan")))
        self.assertFalse(f(True))
        self.assertFalse(f("1"))


if __name__ == "__main__":
    unittest.main()
