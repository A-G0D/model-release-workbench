# MIT License. Copyright (c) 2026 Project contributors.
"""Black-box HTTP reliability tests for the local ML workbench (Python 3.12, stdlib only).

Real bundled data only. No files written, no sleeps. Races use barriers.
"""
import copy
import http.client
import json
import re
import socket
import threading
import unittest

import workbench

MAX_BODY = 2 * 1024 * 1024
D, W, V1 = "digits-v2", "wine-v2", "digit-release-v1"
HEX64 = re.compile(r"[0-9a-f]{64}")
# Real samples from the public digits / wine datasets (shape: 64 ints / 13 floats).
DX = [0, 0, 5, 13, 9, 1, 0, 0, 0, 0, 13, 15, 10, 15, 5, 0, 0, 3, 15, 2, 0, 11, 8, 0, 0, 4, 12, 0, 0, 8, 8, 0,
      0, 5, 8, 0, 0, 9, 8, 0, 0, 4, 11, 0, 1, 12, 7, 0, 0, 2, 14, 5, 10, 12, 0, 0, 0, 0, 6, 13, 10, 0, 0, 0]
DX2 = [0, 0, 0, 12, 13, 5, 0, 0, 0, 0, 0, 11, 16, 9, 0, 0, 0, 0, 3, 15, 16, 6, 0, 0, 0, 7, 15, 16, 16, 2, 0, 0,
       0, 0, 1, 16, 16, 3, 0, 0, 0, 0, 1, 16, 16, 6, 0, 0, 0, 0, 1, 16, 16, 6, 0, 0, 0, 0, 0, 11, 16, 10, 0, 0]
WX = [14.23, 1.71, 2.43, 15.6, 127, 2.8, 3.06, 0.28, 2.29, 5.64, 1.04, 3.92, 1065]
WX2 = [13.2, 1.78, 2.14, 11.2, 100, 2.65, 2.76, 0.26, 1.28, 4.38, 1.05, 3.4, 1050]
assert len(DX) == len(DX2) == 64 and len(WX) == len(WX2) == 13
XS = {D: (DX, DX2), W: (WX, WX2)}
PK = {}  # schema -> {model, provenance, pin, manifest}, built once in setUpModule


def start():
    srv = workbench.make_server(port=0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


def stop(srv, th):
    srv.shutdown()
    srv.server_close()
    th.join(timeout=30)


class Client:
    def __init__(self, port):
        self.port = port
        st, j = self.raw("GET", "/api/session")
        if st != 200:
            raise AssertionError(f"session {st}")
        self.token, self.state = j["token"], j["state"]

    def hdrs(self):
        return {"X-Workbench-Token": self.token, "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{self.port}"}

    def raw(self, method, path, data=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)  # timeout is only a hang guard
        try:
            c.request(method, path, body=data, headers=headers or {})
            r = c.getresponse()
            b = r.read()
            try:
                return r.status, json.loads(b)
            except ValueError:
                return r.status, None
        finally:
            c.close()

    def send(self, name, body, headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        return self.raw("POST", "/api/" + name, data, headers or self.hdrs())

    def post(self, name, body=None):
        b = dict(body or {})
        if name != "load":
            b.setdefault("version", self.state["version"])
        st, j = self.send(name, b)
        if st == 200 and isinstance(j, dict) and "state" in j:
            self.state = j["state"]
        return st, j

    def refresh(self):
        self.state = self.raw("GET", "/api/session")[1]["state"]
        return self.state


def body(which, **over):
    schema = which
    p = PK[schema]
    b = {"source": "upload", "schema": schema, "model": p["model"], "provenance": p["provenance"],
         "pin": p["pin"], "independent": True}
    b.update(over)
    return b


def flip(s):
    i = len(s) // 2
    return s[:i] + ("A" if s[i] != "A" else "B") + s[i + 1:]


def contains(obj, target):
    if obj == target:
        return True
    if isinstance(obj, dict):
        return any(contains(v, target) for v in obj.values())
    if isinstance(obj, list):
        return any(contains(v, target) for v in obj)
    return False


def race(*fns):
    bar = threading.Barrier(len(fns))
    out, err = [None] * len(fns), []

    def run(i, f):
        try:
            bar.wait(timeout=30)
            out[i] = f()
        except BaseException as e:  # surfaced below
            err.append(e)

    ts = [threading.Thread(target=run, args=(i, f)) for i, f in enumerate(fns)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=60)
    if err:
        raise err[0]
    if any(t.is_alive() for t in ts):
        raise AssertionError("race thread hung")
    return out


def setUpModule():
    # Sequential load then package for both schemas; neither is activated here.
    srv, th = start()
    try:
        c = Client(srv.server_address[1])
        for s in (D, W):
            st, j = c.post("load", {"schema": s, "source": "bundled", "cutoff": 0.65})
            if st != 200:
                raise RuntimeError(f"load {s}: {st} {j}")
            st, j = c.post("package")
            if st != 200:
                raise RuntimeError(f"package {s}: {st} {j}")
            p = j.get("package", j)
            PK[s] = {k: p[k] for k in ("model", "provenance", "pin", "manifest")}
    finally:
        stop(srv, th)


class Base(unittest.TestCase):
    def setUp(self):
        self.srv, self.th = start()
        self.addCleanup(stop, self.srv, self.th)
        self.port = self.srv.server_address[1]
        self.c = Client(self.port)

    def ok(self, name, b=None):
        st, j = self.c.post(name, b)
        self.assertEqual(st, 200, j)
        return j

    def act(self, s):
        j = self.ok("activate", body(s))
        self.assertEqual(j["state"]["active"]["pin"], PK[s]["pin"])
        return j

    def pred(self, x):
        return self.ok("predict", {"x": x})

    def export(self, **kw):
        return self.ok("export", kw)["trace"]


class Contract(Base):
    def test_session_initial(self):
        self.assertTrue(self.c.token)
        s = self.c.state
        self.assertIsInstance(s["version"], int)
        self.assertIsNone(s["active"])
        self.assertEqual(s["trace"], 0)
        self.assertIsNone(s["rollback_pin"])

    def test_package_shape(self):
        keys = {"model_sha256", "provenance_sha256", "pin", "schema"}
        for s in (D, W):
            p = PK[s]
            self.assertIsInstance(p["model"], str)
            self.assertIsInstance(p["provenance"], str)
            self.assertIsInstance(p["pin"], str)
            self.assertEqual(set(p["manifest"]), keys)
            self.assertEqual(p["manifest"]["pin"], p["pin"])
            self.assertEqual(p["manifest"]["schema"], s)
            self.assertRegex(p["manifest"]["model_sha256"], HEX64)
            self.assertRegex(p["manifest"]["provenance_sha256"], HEX64)
        self.assertNotEqual(PK[D]["pin"], PK[W]["pin"])

    def test_stale_version_409(self):
        self.act(D)
        v = self.c.state["version"]
        self.assertEqual(self.c.send("predict", {"x": DX, "version": v - 1})[0], 409)
        self.assertEqual(self.c.send("activate", body(W, version=v - 1))[0], 409)
        self.assertEqual(self.c.refresh()["active"]["pin"], PK[D]["pin"])

    def test_predict_domain(self):
        self.act(D)
        for x in (DX[:63], WX, [1.5] * 64, "x", None, {}):
            with self.subTest(x=x):
                self.assertEqual(self.c.post("predict", {"x": x})[0], 422)
        j = self.pred(DX)
        self.assertIn("result", j)
        self.assertEqual(j["pin"], PK[D]["pin"])
        self.act(W)
        self.assertEqual(self.c.post("predict", {"x": DX})[0], 422)
        self.assertEqual(self.pred(WX)["pin"], PK[W]["pin"])

    def test_load_invalidates_and_clears(self):
        self.act(D)
        self.act(W)
        self.pred(WX)
        self.pred(WX2)
        self.assertEqual(self.c.refresh()["trace"], 2)
        j = self.ok("load", {"schema": D, "source": "bundled", "cutoff": 0.65})
        s = j["state"]
        self.assertIsNone(s["active"])
        self.assertEqual(s["trace"], 0)
        self.assertIsNone(s["rollback_pin"])
        self.assertEqual(self.c.post("rollback")[0], 422)
        self.assertEqual(self.c.post("predict", {"x": DX})[0], 422)
        self.act(D)
        self.assertEqual(self.export()["entries"], [])

    def test_legacy_v1_release_rejected_as_incompatible(self):
        self.c.refresh()
        before = self.c.state.get("active")
        status, body = self.c.post("activate", {"source": "upload", "schema": "digits-v2", "model": json.dumps({"format": "digit-release-v1", "data": {}}), "pin": "0" * 64, "provenance": "{}"})
        self.assertEqual(status, 422)
        self.assertIn("incompatible", str(body.get("error", "")).lower())
        self.c.refresh()
        self.assertEqual(self.c.state.get("active"), before)

    def test_v1_and_unknown_schema_rejected(self):
        self.assertEqual(self.c.post("load", {"schema": V1, "source": "bundled", "cutoff": 0.65})[0], 422)
        self.assertEqual(self.c.post("load", {"schema": "nope-v9", "source": "bundled", "cutoff": 0.65})[0], 422)
        # A failed load can leave the client holding a stale version; refresh to resync with the server before asserting
        self.c.refresh()
        m = dict(PK[D]["manifest"], schema=V1)
        for label, b in (("schema", body(D, schema=V1)), ("manifest", body(D, manifest=m))):
            with self.subTest(label):
                self.assertEqual(self.c.post("activate", b)[0], 422)
        self.assertIsNone(self.c.refresh()["active"])
        self.act(D)
        self.assertEqual(self.c.post("activate", body(W, schema=V1))[0], 422)
        self.assertEqual(self.c.refresh()["active"]["pin"], PK[D]["pin"])

    def test_cross_schema_requires_independent(self):
        self.act(D)
        for b in (body(W, independent=False), {k: v for k, v in body(W).items() if k != "independent"}):
            self.assertEqual(self.c.post("activate", b)[0], 422)
        self.assertEqual(self.c.refresh()["active"]["pin"], PK[D]["pin"])
        self.act(W)

    def test_rejected_activation_leaves_active(self):
        self.act(D)
        w, d = PK[W], PK[D]
        cases = {
            "pin": body(W, pin=flip(w["pin"])), "model": body(W, model=flip(w["model"])),
            "prov": body(W, provenance=flip(w["provenance"])), "prov_swapped": body(W, provenance=d["provenance"]),
            "model_swapped": body(W, model=d["model"]), "pin_swapped": body(W, pin=d["pin"]),
            "empty_model": body(W, model=""), "model_type": body(W, model=123), "schema_label": body(W, schema=D),
            "no_pin": {k: v for k, v in body(W).items() if k != "pin"},
        }
        for label, b in cases.items():
            with self.subTest(label):
                self.assertEqual(self.c.post("activate", b)[0], 422)
                s = self.c.refresh()
                self.assertEqual(s["active"]["pin"], d["pin"])
                self.assertIsNone(s["rollback_pin"])
                self.assertEqual(self.pred(DX)["pin"], d["pin"])

    def test_manifest_rules(self):
        m = PK[D]["manifest"]
        cases = {k: dict(m, **{k: flip(m[k])}) for k in m}
        cases.update(schema_other=dict(m, schema=W), extra=dict(m, extra="x"),
                     missing={k: v for k, v in m.items() if k != "pin"},
                     other_pkg=PK[W]["manifest"], not_dict="x")
        for label, man in cases.items():
            with self.subTest(label):
                self.assertEqual(self.c.post("activate", body(D, manifest=man))[0], 422)
                self.assertIsNone(self.c.refresh()["active"])
        self.assertEqual(self.ok("activate", body(D, manifest=copy.deepcopy(m)))["state"]["active"]["pin"], PK[D]["pin"])
        self.ok("activate", body(W))  # manifest omitted: recomputed from detached pin

    def test_rollback_semantics(self):
        pd, pw = PK[D]["pin"], PK[W]["pin"]
        self.assertEqual(self.c.post("rollback")[0], 422)
        self.act(D)
        self.assertEqual(self.c.post("rollback")[0], 422)
        self.act(W)
        self.assertEqual(self.c.refresh()["rollback_pin"], pd)
        self.pred(WX)
        self.assertEqual(self.c.post("activate", body(W, pin=flip(pw)))[0], 422)
        s = self.c.refresh()
        self.assertEqual((s["active"]["pin"], s["rollback_pin"]), (pw, pd))
        v = s["version"]
        s = self.ok("rollback")["state"]
        self.assertEqual((s["active"]["pin"], s["rollback_pin"]), (pd, pw))
        self.assertGreater(s["version"], v)
        self.assertEqual(self.export()["entries"], [])  # W's trace must not appear under D
        self.assertEqual(self.pred(DX)["pin"], pd)
        self.assertEqual(self.c.post("predict", {"x": WX})[0], 422)
        s = self.ok("rollback")["state"]
        self.assertEqual((s["active"]["pin"], s["rollback_pin"]), (pw, pd))
        self.assertEqual(self.pred(WX)["pin"], pw)

    def test_no_trace_bleed(self):
        self.act(D)
        self.pred(DX)
        old = self.export()
        self.assertEqual(len(old["entries"]), 1)
        j = self.act(W)
        self.assertEqual(j["state"]["trace"], 0)
        t = self.export()
        self.assertEqual((t["pin"], t["entries"]), (PK[W]["pin"], []))
        self.assertEqual(self.c.post("replay", {"trace": old})[0], 422)
        self.pred(WX)
        self.assertEqual(len(self.export()["entries"]), 1)


class Traces(Base):
    def prep(self, s=D):
        self.act(s)
        return [self.pred(x)["result"] for x in XS[s]]

    def test_default_privacy_and_raw_opt_in(self):
        results = self.prep()
        t = self.export()
        self.assertEqual(t["mode"], "redacted")
        self.assertEqual(t["pin"], PK[D]["pin"])
        self.assertEqual([e["result"] for e in t["entries"]], results)
        for e in t["entries"]:
            self.assertNotIn("x", e)
        for x in (DX, DX2):
            self.assertFalse(contains(t, x))
        for extra in ({"raw": True}, {"local_only": True}, {"raw": True, "local_only": False},
                      {"raw": False, "local_only": True}):
            with self.subTest(extra):
                st, j = self.c.post("export", extra)
                self.assertIn(st, (200, 422))
                if st == 200:
                    self.assertEqual(j["trace"]["mode"], "redacted")
                    self.assertFalse(contains(j["trace"], DX))
        t = self.export(raw=True, local_only=True)
        self.assertEqual(t["mode"], "raw")
        self.assertEqual([e["x"] for e in t["entries"]], [DX, DX2])
        self.assertEqual(self.export()["mode"], "redacted")  # raw is not sticky

    def test_replay_ok(self):
        self.prep()
        t = self.export()
        for extra in ({}, {"inputs": [DX, DX2]}):
            with self.subTest(extra):
                r = self.ok("replay", dict(extra, trace=t))["replay"]
                self.assertEqual((r["checked"], r["ok"], r["mismatched"]), (2, True, []))
        r = self.ok("replay", {"trace": self.export(raw=True, local_only=True)})["replay"]
        self.assertEqual((r["checked"], r["ok"], r["mismatched"]), (2, True, []))
        st, j = self.c.post("replay", {"trace": t, "inputs": [DX]})
        self.assertTrue(st == 422 or (st == 200 and j["replay"]["ok"] is False))

    def rejected(self, st, j):
        if st == 200:
            self.assertIs(j["replay"]["ok"], False)
            self.assertTrue(j["replay"]["mismatched"])
        else:
            self.assertEqual(st, 422)

    def test_result_tamper_refused(self):
        self.prep()
        for raw in (False, True):
            t = self.export(**({"raw": True, "local_only": True} if raw else {}))
            for i in (0, 1):
                bad = copy.deepcopy(t)
                bad["entries"][i]["result"] = "__tampered__"
                with self.subTest(raw=raw, i=i):
                    self.rejected(*self.c.post("replay", {"trace": bad}))

    def test_wrong_pin_422(self):
        self.prep()
        for raw in (False, True):
            t = self.export(**({"raw": True, "local_only": True} if raw else {}))
            for pin in (flip(t["pin"]), PK[W]["pin"], None, 123):
                bad = dict(t, pin=pin)
                with self.subTest(raw=raw, pin=pin):
                    self.assertEqual(self.c.post("replay", {"trace": bad})[0], 422)

    def test_trace_cap_64(self):
        self.act(D)
        for _ in range(66):
            self.assertIn(self.c.post("predict", {"x": DX})[0], (200, 422))
        self.assertLessEqual(self.c.refresh()["trace"], 64)
        t = self.export()
        self.assertLessEqual(len(t["entries"]), 64)
        big = dict(t, entries=[copy.deepcopy(t["entries"][0]) for _ in range(65)])
        self.assertIn(self.c.post("replay", {"trace": big})[0], (413, 422))


class Transport(Base):
    def head(self, lens=(), extra=()):
        h = ["POST /api/predict HTTP/1.1", f"Host: 127.0.0.1:{self.port}", f"X-Workbench-Token: {self.c.token}",
             f"Origin: http://127.0.0.1:{self.port}", "Content-Type: application/json", "Connection: close"]
        h += [f"Content-Length: {n}" for n in lens] + list(extra)
        return ("\r\n".join(h) + "\r\n\r\n").encode()

    def status(self, data):
        s = socket.create_connection(("127.0.0.1", self.port), timeout=30)
        try:
            s.sendall(data)
            buf = b""
            while b"\r\n" not in buf:
                d = s.recv(4096)
                if not d:
                    break
                buf += d
            return int(buf.split(b" ", 2)[1])
        finally:
            s.close()

    def untouched(self, before):
        s = self.c.refresh()
        self.assertEqual((s["version"], s["trace"]), (before["version"], before["trace"]))

    def test_malformed_json_400(self):
        self.act(D)
        before = dict(self.c.state)
        for b in (b"{", b"", b"\xff\xfe", b'{"version":'):
            with self.subTest(b=b):
                self.assertEqual(self.c.send("predict", b)[0], 400)
        for b in (b"[]", b"1", b"null"):
            with self.subTest(b=b):
                self.assertIn(self.c.send("predict", b)[0], (400, 422))
        self.untouched(before)

    def test_oversized_413(self):
        self.act(D)
        before = dict(self.c.state)
        for n in (MAX_BODY + 1, MAX_BODY + 1024):
            with self.subTest(n=n):  # declared length only; a compliant server must not wait for the body
                self.assertEqual(self.status(self.head((n,))), 413)
        self.assertIn(self.status(self.head((99999999999999999999,))), (400, 413))
        self.untouched(before)

    def test_duplicate_and_invalid_length(self):
        self.act(D)
        before = dict(self.c.state)
        b = json.dumps({"x": DX, "version": before["version"]}).encode()
        n = len(b)
        for lens in ((n, n + 5), (n + 5, n), (n, 2)):
            with self.subTest(lens=lens):
                self.assertEqual(self.status(self.head(lens) + b), 400)
        self.assertIn(self.status(self.head((n, MAX_BODY + 1)) + b), (400, 413))
        for bad in ("abc", "-1", "1 2", "0x10"):
            with self.subTest(bad=bad):
                self.assertEqual(self.status(self.head(extra=[f"Content-Length: {bad}"]) + b), 400)
        self.assertIn(self.status(self.head((n,), ["Transfer-Encoding: chunked"]) + b), (400, 411, 501))
        self.untouched(before)  # none of the smuggled bodies may have executed

    def test_auth_headers_enforced(self):
        self.act(D)
        before = dict(self.c.state)
        b = json.dumps({"x": DX, "version": before["version"]}).encode()
        base = self.c.hdrs()
        cases = {
            "no_token": {k: v for k, v in base.items() if k != "X-Workbench-Token"},
            "bad_token": dict(base, **{"X-Workbench-Token": flip(self.c.token)}),
            "evil_origin": dict(base, Origin="http://evil.example"),
            "prefix_origin": dict(base, Origin=f"http://127.0.0.1.evil.example:{self.port}"),
            "null_origin": dict(base, Origin="null"),
            "text_plain": dict(base, **{"Content-Type": "text/plain"}),
        }
        for label, h in cases.items():
            with self.subTest(label):
                st, _ = self.c.raw("POST", "/api/predict", b, h)
                self.assertTrue(400 <= st < 500, st)
        self.untouched(before)


class Races(Base):
    def test_predict_vs_cross_schema_activation(self):
        c, pd, pw = self.c, PK[D]["pin"], PK[W]["pin"]
        for rnd in range(5):
            with self.subTest(rnd=rnd):
                self.act(D)
                v = c.state["version"]
                (ps, pj), (as_, _) = race(lambda: c.send("predict", {"x": DX, "version": v}),
                                          lambda: c.send("activate", body(W, version=v)))
                self.assertIn(ps, (200, 409))
                self.assertIn(as_, (200, 409))
                self.assertFalse(ps == 409 and as_ == 409)
                if ps == 200:
                    self.assertEqual(pj["pin"], pd)  # old pin only, never the new schema's
                s = c.refresh()
                self.assertEqual(s["active"]["pin"], pw if as_ == 200 else pd)
                t = self.export()
                self.assertEqual(t["pin"], s["active"]["pin"])
                if as_ == 200:
                    self.assertEqual(t["entries"], [])  # no bleed of digits trace into wine
                else:
                    self.assertEqual(len(t["entries"]), 1)

    def test_simultaneous_activations_same_version(self):
        c = self.c
        v = c.refresh()["version"]
        r = race(lambda: c.send("activate", body(D, version=v)), lambda: c.send("activate", body(W, version=v)))
        self.assertEqual(sorted(s for s, _ in r), [200, 409])
        win = D if r[0][0] == 200 else W
        s = c.refresh()
        self.assertEqual(s["active"]["pin"], PK[win]["pin"])
        self.assertIsNone(s["rollback_pin"])
        other = W if win == D else D
        v = s["version"]
        r = race(lambda: c.send("activate", body(other, version=v)), lambda: c.send("activate", body(other, version=v)))
        self.assertEqual(sorted(s for s, _ in r), [200, 409])
        s = c.refresh()
        self.assertEqual(s["active"]["pin"], PK[other]["pin"])
        self.assertEqual(s["rollback_pin"], PK[win]["pin"])
        self.assertEqual(self.pred(XS[other][0])["pin"], PK[other]["pin"])


if __name__ == "__main__":
    unittest.main()
