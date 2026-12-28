# MIT License. Copyright (c) 2026 Project contributors. Authored by Claude Code.
"""Loopback tests: python3 -m unittest -v test_studio (synthetic data, no network)."""
import http.client
import json
import random
import re
import threading
import unittest

import workbench


def digits_csv(per, seed):
    protos = random.Random(7)
    P = [[protos.choice((0, 16)) for _ in range(64)] for _ in range(10)]
    rnd, rows = random.Random(seed), []
    for i in range(per * 10):
        d = i % 10
        px = [(16 - p) if rnd.random() < 0.06 else min(16, max(0, p + rnd.randint(-2, 2))) for p in P[d]]
        rows.append(",".join(map(str, px + [d])))
    rnd.shuffle(rows)
    return "\n".join(rows) + "\n"


def wine_csv():
    rnd = random.Random(3)
    base = [rnd.uniform(1, 100) for _ in range(13)]
    shift = [[rnd.choice((-1, 0, 1)) for _ in range(13)] for _ in range(3)]
    rows = []
    for c, n in enumerate((59, 71, 48)):
        for _ in range(n):
            f = [base[j] * (1 + 0.5 * shift[c][j] + rnd.gauss(0, 0.04)) for j in range(13)]
            rows.append("%d," % (c + 1) + ",".join("%.3f" % v for v in f))
    rnd.shuffle(rows)
    return "\n".join(rows) + "\n"


DATA = {"digits-v2": (digits_csv(30, 1), digits_csv(10, 2)), "wine-v2": (wine_csv(), None)}


class Client:
    def __init__(self, port):
        self.port, self.token, self.state = port, None, None

    def req(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        h = {}
        data = None
        if body is not None:
            data, h["Content-Type"] = json.dumps(body).encode(), "application/json"
        if self.token:
            h["X-Workbench-Token"] = self.token
        c.request(method, path, data, h)
        r = c.getresponse()
        raw = r.read()
        c.close()
        j = json.loads(raw)
        if "state" in j:
            self.state = j["state"]
        return r.status, j

    def session(self):
        _, j = self.req("GET", "/api/session")
        self.token = j["token"]
        return self

    def post(self, path, **b):
        b.setdefault("version", self.state["version"])
        return self.req("POST", path, b)

    def load(self, schema, cutoff=0.65):
        d, h = DATA[schema]
        return self.req("POST", "/api/load", {"schema": schema, "source": "local", "data": d,
                                              "holdout": h, "cutoff": cutoff})

    def release(self, schema):
        assert self.load(schema)[0] == 200
        st, j = self.post("/api/package")
        assert st == 200, j
        return j["model"], j["provenance"], j["pin"]


def flip(s):
    i = next(k for k, ch in enumerate(s) if ch.isdigit())
    return s[:i] + ("1" if s[i] != "1" else "2") + s[i + 1:]


class StudioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = workbench.make_server(0)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.port = cls.srv.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def client(self):
        return Client(self.port).session()

    def test_full_flow_both_schemas(self):
        for schema in DATA:
            with self.subTest(schema=schema):
                c = self.client()
                st, j = c.load(schema)
                self.assertEqual(st, 200, j)
                r = c.state["experiment"]["result"]
                for k in ("schema", "data_sha256", "counts", "groups", "balance", "validation", "selected",
                          "temperature", "cutoff", "test_accuracy", "accepted_accuracy", "coverage", "gate", "reasons"):
                    self.assertIn(k, r)
                self.assertTrue(r["gate"], r["reasons"])
                st, j = c.post("/api/package")
                self.assertEqual(st, 200, j)
                self.assertRegex(j["pin"], r"^[0-9a-f]{64}$")
                self.assertEqual(c.post("/api/activate", source="release")[0], 200)
                self.assertEqual(c.state["active"]["data_sha256"], r["data_sha256"])
                x = c.state["experiment"]["samples"][0]["x"]
                st, j = c.post("/api/predict", x=x)
                self.assertEqual(st, 200, j)
                self.assertEqual(set(j["result"]), {"label", "confidence", "abstain"})
                st, j = c.post("/api/export")
                trace = j["trace"]
                self.assertEqual(len(trace["entries"]), 1)
                self.assertTrue(c.post("/api/replay")[1]["replay"]["ok"])
                self.assertTrue(c.post("/api/replay", trace=trace)[1]["replay"]["ok"])
                bad = json.loads(json.dumps(trace))
                bad["entries"][0]["result"]["abstain"] = not bad["entries"][0]["result"]["abstain"]
                self.assertEqual(c.post("/api/replay", trace=bad)[1]["replay"]["mismatched"], [0])
                bad = dict(trace, pin="0" * 64)
                self.assertEqual(c.post("/api/replay", trace=bad)[0], 422)
                m, p, n = j and (None, None, None)  # traces never carry model material
                self.assertNotIn("model", trace)

    def test_stale_rejection(self):
        c = self.client()
        c.release("wine-v2")
        c.post("/api/activate", source="release")
        old = c.state["version"]
        self.assertEqual(c.post("/api/cutoff", cutoff=0.8)[0], 200)
        self.assertIsNone(c.state["active"])
        self.assertFalse(c.state["packaged"])
        self.assertEqual(c.post("/api/cutoff", cutoff=0.7, version=old)[0], 409)
        self.assertEqual(c.post("/api/predict", x=[0]*13)[0], 422)  # current version exists but no active model is deployed
        self.assertEqual(c.post("/api/activate", source="release")[0], 422)

    def test_tamper(self):
        c = self.client()
        m, p, n = c.release("wine-v2")
        flipped_pin = n[:-1] + ("0" if n[-1] != "0" else "1")
        for args in ((flip(m), p, n), (m, flip(p), n), (m, p, flipped_pin)):
            st, j = c.post("/api/activate", source="upload", schema="wine-v2",
                           model=args[0], provenance=args[1], pin=args[2])
            self.assertEqual(st, 422, j)
            self.assertIsNone(c.state["active"])
        self.assertEqual(c.post("/api/activate", source="upload", schema="wine-v2",
                                model=m, provenance=p, pin=n + "\n")[0], 200)

    def test_failed_gate_refusal(self):
        c = self.client()
        st, j = c.load("wine-v2", cutoff=1.0)
        self.assertEqual(st, 200, j)
        r = c.state["experiment"]["result"]
        self.assertFalse(r["gate"])
        self.assertTrue(r["reasons"])
        self.assertEqual(c.post("/api/package")[0], 422)
        self.assertFalse(c.state["packaged"])

    def test_context_hash_match_and_independent(self):
        c = self.client()
        m, p, n = c.release("wine-v2")
        self.assertEqual(c.load("digits-v2")[0], 200)
        up = dict(source="upload", schema="wine-v2", model=m, provenance=p, pin=n)
        self.assertEqual(c.post("/api/activate", **up)[0], 422)
        self.assertEqual(c.post("/api/activate", independent=True, **up)[0], 200)
        self.assertEqual(c.state["active"]["schema"], "wine-v2")
        self.assertEqual(c.load("wine-v2")[0], 200)
        self.assertIsNone(c.state["active"])

    def test_stale_policy_rejected(self):
        c = self.client()
        model, prov, pin = c.release('wine-v2')
        self.assertEqual(c.post('/api/cutoff', cutoff=1.0)[0], 200)
        self.assertEqual(c.post('/api/activate', source='upload', schema='wine-v2', model=model, provenance=prov, pin=pin)[0], 422)

    def test_http_guards(self):
        c = self.client()
        s, _ = c.req("GET", "/api/session")
        self.assertEqual(s, 200)
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.putrequest("GET", "/api/session", skip_host=True)
        conn.putheader("Host", "evil.example")
        conn.endheaders()
        self.assertEqual(conn.getresponse().status, 403)
        conn.close()
        for hdrs, want in (({"Origin": "http://evil.example"}, 403), ({}, 403)):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            h = dict(hdrs, **{"Content-Type": "application/json"})
            if hdrs:
                h["X-Workbench-Token"] = c.token
            conn.request("POST", "/api/cutoff", b"{}", h)
            self.assertEqual(conn.getresponse().status, want)
            conn.close()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.putrequest("POST", "/api/load")
        for k, v in (("Content-Type", "application/json"), ("X-Workbench-Token", c.token),
                     ("Content-Length", "9000000")):
            conn.putheader(k, v)
        conn.endheaders()
        self.assertEqual(conn.getresponse().status, 413)
        conn.close()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("GET", "/")
        r = conn.getresponse()
        page = r.read().decode()
        self.assertIn("nonce-", r.getheader("Content-Security-Policy"))
        self.assertNotIn("__NONCE__", page)
        self.assertIsNone(re.search(r"https?://[^\s\"']*\.(js|css)", page))
        conn.close()


if __name__ == "__main__":
    unittest.main()
