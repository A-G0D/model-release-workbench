import unittest

from analytics import paired


class PairedTests(unittest.TestCase):
    def setUp(self):
        # Group 0 has 1 item where A wins; group 1 has 9 items where B wins.
        self.groups = [0] + [1] * 9
        self.a = [True] + [False] * 9
        self.b = [False] + [True] * 9

    def test_toy_case(self):
        delta, (lo, hi) = paired(self.groups, self.a, self.b)
        self.assertAlmostEqual(delta, 0.8)
        self.assertAlmostEqual(lo, -1.0)
        self.assertAlmostEqual(hi, 1.0)

    def test_deterministic(self):
        first = paired(self.groups, self.a, self.b)
        second = paired(self.groups, self.a, self.b)
        self.assertEqual(first[0], second[0])
        self.assertEqual(list(first[1]), list(second[1]))

    def test_one_group_raises(self):
        with self.assertRaises(ValueError):
            paired(['g'] * 4, [True, False, True, False], [False, True, True, True])

    def test_label_swap_negates(self):
        d1, (l1, h1) = paired(self.groups, self.a, self.b)
        d2, (l2, h2) = paired(self.groups, self.b, self.a)
        self.assertAlmostEqual(d2, -d1)
        self.assertAlmostEqual(l2, -h1)
        self.assertAlmostEqual(h2, -l1)


if __name__ == '__main__':
    unittest.main()
