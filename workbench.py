#!/usr/bin/env python3
# MIT License. Copyright (c) 2026 Project contributors. Authored by Claude Code.
"""Offline ML release workbench v2: stdlib plus pipeline only, loopback only."""
import argparse
import hmac
import json
import math
import secrets
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pipeline
from app import Server, strict_json

HERE = Path(__file__).resolve().parent
MAX_BODY = 2_000_000
MAX_TRACE = 200
TRACE_FMT = "workbench-trace-v2"
SCHEMAS = {
    "digits-v2": {"features": 64, "holdout": True, "files": ("train.csv", "test.csv")},
    "wine-v2": {"features": 13, "holdout": False, "files": ("wine.data",)},
}


class Stale(Exception):
    pass


def _schema(v):
    if v not in SCHEMAS:
        raise ValueError("unknown schema")
    return v


def _cutoff(v):
    if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
        raise ValueError("cutoff must be a number from 0 to 1")
    return float(v)


def _text(v, optional=False):
    if optional and v in (None, ""):
        return None
    if not isinstance(v, str) or not v or len(v) > MAX_BODY:
        raise ValueError("data must be non-empty text")
    return v.encode("utf-8")


def _bundled(schema):
    d = HERE
    try:
        parts = [(d / n).read_bytes() for n in SCHEMAS[schema]["files"]]
    except OSError:
        raise ValueError("bundled files not found for %s; use local files" % schema)
    if any(not p or len(p) > MAX_BODY for p in parts):
        raise ValueError("bundled file empty or too large")
    return parts[0], (parts[1] if len(parts) > 1 else None)


def _check_x(x, n):
    if not isinstance(x, list) or len(x) != n:
        raise ValueError("expected %d features" % n)
    for v in x:
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError("features must be finite numbers")
    return x


def _samples(schema, raw, hold):
    """Up to three public example rows (one per label) from the loaded data."""
    n = SCHEMAS[schema]["features"]
    try:
        text = (hold if hold is not None else raw).decode("ascii")
    except UnicodeDecodeError:
        return []
    found = {}
    for line in text.splitlines():
        t = [p.strip() for p in line.split(",")]
        try:
            if schema == "digits-v2":
                x, lab = [int(p) for p in t[:n]], int(t[n])
            else:
                lab, x = int(t[0]), [float(p) for p in t[1:n + 1]]
        except (ValueError, IndexError):
            continue
        found.setdefault(lab, x)
        if len(found) == 3:
            break
    return [{"label": k, "x": v} for k, v in sorted(found.items())]


class App:
    def __init__(self):
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(24)
        self.version = 0
        self.exp = self.release = self.active = None
        self.trace = []

    def invalidate(self):
        self.version += 1
        self.release = self.active = None
        self.trace = []

    def state(self):
        e, a = self.exp, self.active
        return {
            "version": self.version,
            "experiment": None if e is None else {k: e[k] for k in ("schema", "cutoff", "result", "samples")},
            "packaged": self.release is not None,
            "active": None if a is None else {k: a[k] for k in ("schema", "pin", "data_sha256", "features")},
            "trace": len(self.trace),
        }

    def fresh(self, b):
        if type(b.get("version")) is not int or b["version"] != self.version:
            raise Stale("State changed; it was refreshed. Retry.")

    def _need_exp(self):
        if self.exp is None:
            raise ValueError("load an experiment first")
        return self.exp

    def _run(self, schema, raw, hold, cutoff):
        res = pipeline.evaluate(schema, raw, hold, cutoff)
        if not isinstance(res, dict) or not isinstance(res.get("data_sha256"), str):
            raise ValueError("pipeline returned an invalid result")
        self.invalidate()
        self.exp = {"schema": schema, "raw": raw, "hold": hold, "cutoff": cutoff,
                    "result": res, "samples": _samples(schema, raw, hold)}

    def load(self, b):
        self.invalidate()
        self.exp = None
        schema, cutoff = _schema(b.get("schema")), _cutoff(b.get("cutoff", 0.65))
        if b.get("source") == "bundled":
            raw, hold = _bundled(schema)
        elif b.get("source") == "local":
            raw, hold = _text(b.get("data")), _text(b.get("holdout"), True)
        else:
            raise ValueError("source must be bundled or local")
        self._run(schema, raw, hold, cutoff)
        return {}

    def cutoff(self, b):
        self.fresh(b)
        e = self._need_exp()
        self._run(e["schema"], e["raw"], e["hold"], _cutoff(b.get("cutoff")))
        return {}

    def package(self, b):
        self.fresh(b)
        e = self._need_exp()
        trio = pipeline.release(e["schema"], e["raw"], e["hold"], e["cutoff"])
        if not (isinstance(trio, tuple) and len(trio) == 3 and all(isinstance(s, str) for s in trio)):
            raise ValueError("pipeline returned an invalid release")
        pipeline.verify(*trio)
        self.release = trio
        return {"model": trio[0], "provenance": trio[1], "pin": trio[2]}

    def activate(self, b):
        self.fresh(b)
        e = self.exp
        if b.get("source") == "release":
            if self.release is None:
                raise ValueError("no packaged release; package first")
            (model, prov, pin), schema, independent = self.release, e["schema"], False
        elif b.get("source") == "upload":
            model, prov, pin = b.get("model"), b.get("provenance"), b.get("pin")
            if not all(isinstance(s, str) for s in (model, prov, pin)):
                raise ValueError("model, provenance and pin are required")
            pin, schema, independent = pin.strip(), _schema(b.get("schema")), b.get("independent") is True
        else:
            raise ValueError("source must be release or upload")
        verified = pipeline.verify(model, prov, pin)
        docs = [strict_json(model.encode("utf-8")), strict_json(prov.encode("utf-8"))]
        if not all(isinstance(d, dict) for d in docs):
            raise ValueError("model and provenance must be JSON objects")
        if any(d.get("schema", schema) != schema for d in docs):
            raise ValueError("model schema differs from selected schema")
        if e is not None and not independent:
            if e['result']['gate'] is not True or docs[1]['cutoff'] != e['cutoff']:
                raise ValueError('stale policy')
        h = next((d["data_sha256"] for d in reversed(docs) if isinstance(d.get("data_sha256"), str)), None)
        if e is not None and not independent and h != e["result"]["data_sha256"]:
            raise ValueError("model data hash differs from the loaded experiment")
        self.version += 1
        self.trace = []
        self.active = {"verified": verified, "schema": schema, "pin": pin, "data_sha256": h,
                       "features": SCHEMAS[schema]["features"]}
        return {}

    def _predict(self, x):
        a = self.active
        out = pipeline.predict(a["verified"], _check_x(x, a["features"]))
        lab = out["label"]
        if lab is not None and type(lab) is not int:
            raise ValueError("invalid label from pipeline")
        return {"label": lab, "confidence": float(out["confidence"]), "abstain": bool(out["abstain"])}

    def _need_active(self):
        if self.active is None:
            raise Stale("No active model; activate one.")

    def predict(self, b):
        self.fresh(b)
        self._need_active()
        if len(self.trace) >= MAX_TRACE:
            raise ValueError("trace full; export it and reactivate")
        out = self._predict(b.get("x"))
        self.trace.append({"x": b["x"], "result": out})
        return {"result": out}

    def _doc(self):
        a = self.active
        return {"format": TRACE_FMT, "schema": a["schema"], "pin": a["pin"], "entries": list(self.trace)}

    def export(self, b):
        self.fresh(b)
        self._need_active()
        return {"trace": self._doc()}

    def replay(self, b):
        self.fresh(b)
        self._need_active()
        t = b.get("trace")
        t = self._doc() if t is None else t
        if not isinstance(t, dict) or t.get("format") != TRACE_FMT:
            raise ValueError("not a v2 trace")
        if t.get("pin") != self.active["pin"]:
            raise ValueError("trace belongs to a different model pin")
        es = t.get("entries")
        if not isinstance(es, list) or not 0 < len(es) <= MAX_TRACE:
            raise ValueError("trace needs 1 to %d entries" % MAX_TRACE)
        bad = []
        for i, en in enumerate(es):
            try:
                want, got = en["result"], self._predict(en["x"])
                same = (want["label"] == got["label"] and want["abstain"] == got["abstain"]
                        and math.isclose(want["confidence"], got["confidence"], abs_tol=1e-9))
            except (KeyError, TypeError, ValueError):
                same = False
            if not same:
                bad.append(i)
        return {"replay": {"checked": len(es), "mismatched": bad, "ok": not bad}}


ROUTES = {"/api/" + n: n for n in ("load", "cutoff", "package", "activate", "predict", "export", "replay")}


class Handler(BaseHTTPRequestHandler):
    server_version = "Workbench/2"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype, nonce=None):
        self.send_response(code)
        for k, v in (("Content-Type", ctype), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                     ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                     ("Cross-Origin-Resource-Policy", "same-origin"), ("Connection", "close")):
            self.send_header(k, v)
        if nonce:
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; script-src 'nonce-%s'; style-src 'nonce-%s'; connect-src 'self'; "
                             "base-uri 'none'; form-action 'none'; frame-ancestors 'none'" % (nonce, nonce))
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _json(self, code, obj):
        try:
            body = json.dumps(obj, allow_nan=False).encode()
        except ValueError:
            code, body = 500, b'{"ok":false,"error":"unserializable result"}'
        self._send(code, body, "application/json; charset=utf-8")

    def _guard(self):
        hosts = {"127.0.0.1:%d" % self.server.server_address[1], "localhost:%d" % self.server.server_address[1]}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in hosts or (origin is not None and origin not in {"http://" + h for h in hosts}):
            self._json(403, {"ok": False, "error": "forbidden"})
            return False
        return True

    def do_GET(self):
        if not self._guard():
            return
        app = self.server.app
        if self.path in ("/", "/index.html"):
            nonce = secrets.token_hex(12)
            self._send(200, self.server.page.replace(b"__NONCE__", nonce.encode()), "text/html; charset=utf-8", nonce)
        elif self.path == "/api/session":
            with app.lock:
                info = {k: {"features": v["features"], "holdout": v["holdout"],
                            "bundled": all((HERE / f).is_file() for f in v["files"])}
                        for k, v in SCHEMAS.items()}
                self._json(200, {"ok": True, "token": app.token, "schemas": info, "state": app.state()})
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if not self._guard():
            return
        app = self.server.app
        name = ROUTES.get(self.path)
        if name is None:
            return self._json(404, {"ok": False, "error": "not found"})
        if not hmac.compare_digest(self.headers.get("X-Workbench-Token", ""), app.token):
            return self._json(403, {"ok": False, "error": "bad token"})
        cl = self.headers.get("Content-Length", "")
        if (self.headers.get("Transfer-Encoding") or not cl.isdigit()
                or not self.headers.get("Content-Type", "").startswith("application/json")):
            return self._json(400, {"ok": False, "error": "bad request"})
        if int(cl) > MAX_BODY:
            return self._json(413, {"ok": False, "error": "body too large"})
        try:
            body = strict_json(self.rfile.read(int(cl)))
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
        except ValueError:
            return self._json(400, {"ok": False, "error": "invalid JSON"})
        with app.lock:
            try:
                out = getattr(app, name)(body)
                self._json(200, dict(out, ok=True, state=app.state()))
            except Stale as e:
                self._json(409, {"ok": False, "error": str(e)[:300], "state": app.state()})
            except ValueError as e:
                self._json(422, {"ok": False, "error": str(e)[:300], "state": app.state()})
            except Exception:
                self._json(500, {"ok": False, "error": "internal error"})


def make_server(port=0):
    page = (HERE / "studio.html").read_bytes()
    srv = Server(("127.0.0.1", port), Handler)
    srv.app, srv.page = App(), page
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    srv = make_server(ap.parse_args().port)
    print("Workbench at http://127.0.0.1:%d/ (Ctrl-C to stop)" % srv.server_address[1])
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
