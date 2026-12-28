"""Loopback tests for app.py (real files, real HTTP). MIT, (c) 2026 Project contributors; Claude Code.
Run: python3 -m unittest -v test_app   (needs core.py, train.csv, test.csv alongside)
"""
import contextlib
import http.client
import io
import json
import re
import threading
import unittest
from pathlib import Path

import app

D = Path(__file__).resolve().parent
TRAIN = (D / "train.csv").read_text()
TEST = (D / "test.csv").read_text()
ROWS = [[int(x) for x in ln.split(",")] for ln in TEST.splitlines() if ln.strip()]


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = app.make_server(0)
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.th.join(5)

    def setUp(self):
        self.post("/api/reset", {})

    def req(self, method, path, body=None, headers=None, raw=None):
        h = {"Origin": f"http://127.0.0.1:{self.port}"}
        if method == "POST":
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        h = {k: v for k, v in h.items() if v is not None}
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request(method, path, body=data, headers=h)
            r = c.getresponse()
            txt = r.read()
            try:
                return r.status, json.loads(txt), r
            except ValueError:
                return r.status, txt.decode("utf-8", "replace"), r
        finally:
            c.close()

    def post(self, p, b=None, **k):
        return self.req("POST", p, b, **k)

    def test_model_tamper_rejected_after_digest_refresh(self):
        import json, hashlib
        value, pin, _aid = self.active()
        obj = json.loads(value)
        obj["model"] = {}
        tampered = json.dumps(obj)
        digest = hashlib.sha256(tampered.encode("utf-8")).hexdigest()
        res = self.post("/api/activate", {"package": tampered, "pin": digest})
        self.assertEqual(res[0], 400)

    def get(self, p, **k):
        return self.req("GET", p, **k)

    def active(self):
        s, j, _ = self.post("/api/load", {"mode": "bundled"})
        self.assertEqual(s, 200)
        v = j["version"]
        self.assertEqual(self.post("/api/experiment", {"version": v})[0], 200)
        s, r, _ = self.post("/api/release", {"version": v})
        self.assertEqual(s, 200)
        s, j, _ = self.post("/api/activate", {"package": r["package"], "pin": r["pin"]})
        self.assertEqual(s, 200)
        return r["package"], r["pin"], j["active"]["id"]

    def test_bind_and_page(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")
        s, html, r = self.get("/")
        self.assertEqual(s, 200)
        self.assertIn("default-src 'none'", r.headers["Content-Security-Policy"])
        self.assertNotIn("__NONCE__", html)
        self.assertIsNone(re.search(r"(src|href)=[\"']?(https?:)?//", html))

    def test_full_flow_and_accuracy(self):
        s, j, _ = self.post("/api/load", {"mode": "bundled"})
        d = j["diagnostics"]
        self.assertEqual((d["train_n"], d["test_n"]), (300, 100))
        self.assertEqual(len(d["balance"]), 10)
        self.assertEqual(sum(d["balance"]), 300)
        s, j, _ = self.post("/api/experiment", {"version": j["version"]})
        e = j["experiment"]
        self.assertIn(e["selected"], ("centroid", "knn"))
        self.assertTrue(e["gate"])
        pkg, pin, aid = self.active()
        hits = 0
        for r in ROWS:
            s, j, _ = self.post("/api/predict", {"activation": aid, "pixels": r[:64]})
            self.assertEqual(s, 200)
            hits += j["digit"] == r[64]
        self.assertGreaterEqual(hits / len(ROWS), 0.7)

    def test_file_import_matches_bundled(self):
        a = self.post("/api/load", {"mode": "bundled"})[1]["diagnostics"]
        s, j, _ = self.post("/api/load", {"mode": "files", "train": TRAIN, "test": TEST})
        self.assertEqual(s, 200)
        self.assertEqual(j["diagnostics"]["data_sha256"], a["data_sha256"])

    def test_bad_inputs_clear_state(self):
        self.post("/api/load", {"mode": "bundled"})
        rows = TRAIN.splitlines()
        bad = [("1,2,3\n", TEST), ("\n".join((rows * 2)[:401]), TEST),
               ("17," + TRAIN.split(",", 1)[1], TEST), (TRAIN + "\u00e9", TEST), ("", "")]
        for tr, te in bad:
            s, j, _ = self.post("/api/load", {"mode": "files", "train": tr, "test": te})
            self.assertEqual(s, 400, tr[:20])
            self.assertFalse(self.get("/api/state")[1]["loaded"])
        self.assertEqual(self.post("/api/load", {"mode": "x"})[0], 400)
        self.assertEqual(self.post("/api/load", {"mode": "files", "train": 5, "test": 1})[0], 400)

    def test_failed_gate_refuses_release(self):
        wrong = "\n".join(",".join(map(str, r[:64] + [(r[64] + 1) % 10])) for r in ROWS)
        v = self.post("/api/load", {"mode": "files", "train": TRAIN, "test": wrong})[1]["version"]
        e = self.post("/api/experiment", {"version": v})[1]["experiment"]
        self.assertFalse(e["gate"])
        self.assertEqual(self.post("/api/release", {"version": v})[0], 400)

    def test_bad_pin_and_package_tamper(self):
        pkg, pin, aid = self.active()
        i = next(k for k in range(len(pkg) // 2, len(pkg)) if pkg[k].isdigit())
        flipped = pkg[:i] + ("1" if pkg[i] != "1" else "2") + pkg[i + 1:]
        cases = [(pkg, "0" * 64), (pkg, "zz"), (pkg, ""), (pkg, 5), (pkg + " ", pin),
                 (flipped, pin), ("{}", pin), ("not json", pin), (pkg[:-5], pin), (5, pin)]
        for p, n in cases:
            self.assertEqual(self.post("/api/activate", {"package": p, "pin": n})[0], 400)
            self.assertIsNone(self.get("/api/state")[1]["active"])  # failed attempt never keeps old model
        self.assertEqual(self.post("/api/activate", {"package": pkg, "pin": pin})[0], 200)

    def test_trace_replay_and_tamper(self):
        pkg, pin, aid = self.active()
        s, j, _ = self.post("/api/predict", {"activation": aid, "pixels": ROWS[0][:64]})
        tr = j["trace"]
        self.assertEqual(self.post("/api/predict", {"activation": aid, "pixels": ROWS[0][:64]})[1]["trace"], tr)
        self.assertEqual(tr["pin"], pin)
        s, j, _ = self.post("/api/replay", {"trace": json.dumps(tr)})
        self.assertEqual((s, j["ok"]), (200, True))

        def bad(**ch):
            t = dict(tr)
            t.update(ch)
            s, j, _ = self.post("/api/replay", {"trace": json.dumps(t)})
            self.assertIn(s, (400, 422), ch)
            self.assertNotEqual(j.get("ok"), True)

        bad(digit=(tr["digit"] + 1) % 10)
        bad(pin="0" * 64)
        bad(digest="0" * 64)
        bad(pixels=[(tr["pixels"][0] + 1) % 17] + tr["pixels"][1:])
        bad(pixels=tr["pixels"][:-1])
        bad(extra=1)
        bad(v=2)
        bad(digit=True)
        self.assertEqual(self.post("/api/replay", {"trace": "{nope"})[0], 400)
        self.assertEqual(self.post("/api/replay", {"trace": "[]"})[0], 422)
        self.post("/api/deactivate", {})
        self.assertEqual(self.post("/api/replay", {"trace": json.dumps(tr)})[0], 409)

    def test_stale_state(self):
        v = self.post("/api/load", {"mode": "bundled"})[1]["version"]
        self.post("/api/load", {"mode": "bundled"})
        self.assertEqual(self.post("/api/experiment", {"version": v})[0], 409)
        self.assertEqual(self.post("/api/release", {"version": v})[0], 409)
        pkg, pin, aid = self.active()
        self.post("/api/deactivate", {})
        self.assertEqual(self.post("/api/predict", {"activation": aid, "pixels": [0] * 64})[0], 409)
        pkg, pin, aid = self.active()
        self.post("/api/load", {"mode": "bundled"})  # new input drops serving
        self.assertIsNone(self.get("/api/state")[1]["active"])
        self.assertEqual(self.post("/api/predict", {"activation": aid, "pixels": [0] * 64})[0], 409)

    def test_predict_validation(self):
        pkg, pin, aid = self.active()
        for px in ([0] * 63, [17] + [0] * 63, [-1] + [0] * 63, [True] + [0] * 63,
                   ["1"] + [0] * 63, [1.5] + [0] * 63, None, "x"):
            self.assertEqual(self.post("/api/predict", {"activation": aid, "pixels": px})[0], 400)

    def test_request_hardening(self):
        port = self.port
        self.assertEqual(self.get("/", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.get("/", headers={"Host": f"localhost:{port}"})[0], 403)
        self.assertEqual(self.get("/api/state", headers={"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.post("/api/reset", {}, headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.post("/api/reset", {}, headers={"Origin": None})[0], 403)
        self.assertEqual(self.post("/api/reset", {}, headers={"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.post("/api/reset", raw=b"{bad")[0], 400)
        self.assertEqual(self.post("/api/reset", raw=b"[1]")[0], 400)
        self.assertEqual(self.post("/api/reset", raw=b"\xff\xfe")[0], 400)
        self.assertEqual(self.post("/api/nope", {})[0], 404)
        self.assertEqual(self.get("/../app.py")[0], 404)
        self.assertEqual(self.get("/train.csv")[0], 404)
        self.assertEqual(self.req("PUT", "/api/reset", {})[0], 501)
        s, _, _ = self.post("/api/reset", raw=b"{}", headers={"Content-Length": str(10**8)})
        self.assertEqual(s, 413)
        s, _, _ = self.post("/api/reset", raw=b"0\r\n\r\n", headers={"Transfer-Encoding": "chunked"})
        self.assertIn(s, (400, 411))

    def test_no_request_logging(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.get("/api/state")
            self.post("/api/load", {"mode": "bundled"})
            self.post("/api/predict", {"activation": 0, "pixels": [0] * 64})
        self.assertEqual(err.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
