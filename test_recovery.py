import copy
import unittest
from unittest import mock

import workbench


def mk():
    a = workbench.App()
    a.load(dict(source="bundled", schema="wine-v2", cutoff=0.65))
    a.package({"version": a.version})
    a.activate({"version": a.version, "source": "release"})
    return a


def upload(a):
    c = workbench.App()
    c.load(dict(source="bundled", schema="digits-v2", cutoff=0.65))
    p = c.package({"version": c.version})
    package_dict = {k: p[k] for k in ("manifest", "model", "provenance", "pin")}
    a.activate({"source": "upload", "schema": "digits-v2", "independent": True,
                "version": a.version, **package_dict})


def trace(a):
    a.predict({"version": a.version, "x": [1.0] * a.active["features"]})
    return a.export({"version": a.version})["trace"]


def replay_ok(a, t, inputs=[[1] * 13]):
    return a.replay({"version": a.version, "trace": t, "inputs": [inputs[0]]})["replay"]["ok"]


from guards import bounded

class T(unittest.TestCase):
    def test_confidence_precision(self):
        a = mk()
        t = trace(a)
        t["entries"][0]["result"]["confidence"] += 0.000001
        self.assertFalse(replay_ok(a, t))

    def test_depth_and_token_caps(self):
        deep = b"[" * 25 + b"]" * 25
        with self.assertRaises(ValueError):
            bounded(deep)
        big = b"[" + b",".join([b"0"] * 100002) + b"]"
        with self.assertRaises(ValueError):
            bounded(big)
        with self.assertRaises((TypeError, ValueError)):
            bounded("[]")
        ok = b'{"a":"q\\"[[[{{{","b":"]]]}}}"}'
        bounded(ok)

    def test_replay_fresh_instances(self):
        t = trace(mk())
        self.assertTrue(replay_ok(mk(), t))
        self.assertTrue(replay_ok(mk(), t))
        b = mk()
        with self.assertRaises(ValueError):
            b.replay({"version": b.version, "trace": t})

    def test_tamper(self):
        t = trace(mk())
        for k, v in (("count", "x"), ("session", "bad"),
                     ("confidence", t.get("confidence", 0) + 1e-6)):
            bad = copy.deepcopy(t)
            bad[k] = v
            try:
                r = replay_ok(mk(), bad)
            except ValueError:
                continue
            self.assertFalse(r, k)

    def test_rollback_twice(self):
        a = mk()
        pa = a.active["pin"]
        upload(a)
        pb = a.active["pin"]
        a.rollback({"version": a.version})
        self.assertEqual(a.active["pin"], pa)
        a.rollback({"version": a.version})
        self.assertEqual(a.active["pin"], pb)

    def test_same_release_twice_keeps_distinct_prior(self):
        a = mk()
        upload(a)
        for _ in range(2):
            upload(a)
        self.assertNotEqual(a._prev[0]["pin"], a.active["pin"])

    def test_verify_failure_keeps_state(self):
        a = mk()
        upload(a)
        t = trace(a)
        before = (a.active, a._cur, a._prev)
        with mock.patch('pipeline.verify', side_effect=ValueError):
            with self.assertRaises(ValueError):
                a.rollback({"version": a.version})
        self.assertEqual((a.active, a._cur, a._prev), before)
        self.assertEqual(a.export({"version": a.version})["trace"], t)


if __name__ == '__main__':
    unittest.main()
