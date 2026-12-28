"""Local-first digit ML release workbench server (Python 3.12 stdlib only).

MIT License. Copyright (c) 2026 Project contributors. Authored with Claude Code.
Run: python3 app.py --port 8765   (binds 127.0.0.1 only)
"""
import argparse
import hashlib
import hmac
import json
import secrets
import math
import socket
import threading
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import core

HOST = "127.0.0.1"
DIR = Path(__file__).resolve().parent
MAX_BODY = 1 << 20


def strict_json(raw, max_depth=32):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ValueError("duplicate field")
            out[k] = v
        return out

    def bad_const(name):
        raise ValueError("nonfinite constant")

    def parse_float(s):
        v = float(s)
        if not math.isfinite(v):
            raise ValueError("nonfinite number")
        return v

    if isinstance(raw, str):
        text = raw
    else:
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError("invalid utf-8") from e

    depth = 0
    in_str = esc = False
    for ch in text:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
            if depth > max_depth:
                raise ValueError("nesting too deep")
        elif ch in "]}":
            depth -= 1

    try:
        return json.loads(
            text,
            object_pairs_hook=pairs,
            parse_constant=bad_const,
            parse_float=parse_float,
        )
    except RecursionError as e:
        raise ValueError("nesting too deep") from e


class Conflict(Exception):
    """Stale or missing state (HTTP 409)."""


class Reject(Exception):
    """Trace replay rejected (HTTP 422)."""


def _digest(pin, pixels, digit):
    blob = json.dumps([1, pin, pixels, digit], separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _pixels(p):
    if not (isinstance(p, list) and len(p) == 64
            and all(type(x) is int and 0 <= x <= 16 for x in p)):
        raise ValueError("pixels must be 64 integers in 0..16")
    return p


def _text(b, key, limit=MAX_BODY):
    v = b.get(key)
    if not isinstance(v, str) or len(v) > limit:
        raise ValueError(f"{key} must be a string within size limits")
    return v


class App:
    """Single-user state. Every method is called with `lock` held."""

    def __init__(self):
        self.lock = threading.RLock()
        self.version = 0
        self.aid = 0
        self._clear()

    def _clear(self):
        self.train = self.test = self.diag = self.exp = self.act = None
        self.version += 1   # invalidates in-flight experiment/release requests
        self.aid += 1       # invalidates any activation id held by a client

    def state(self, _b=None):
        a = self.act
        return {"version": self.version, "loaded": self.train is not None,
                "diagnostics": self.diag, "experiment": self.exp,
                "active": {"id": self.aid, "pin": a[1]} if a else None}

    def reset(self, _b):
        self._clear()
        return self.state()

    def load(self, b):
        self._clear()  # new input always drops results and serving, even if load fails
        mode = b.get("mode")
        if mode == "bundled":
            try:
                tr, te = (DIR / "train.csv").read_bytes(), (DIR / "test.csv").read_bytes()
            except OSError:
                raise ValueError("bundled data unavailable")
        elif mode == "files":
            tr, te = _text(b, "train").encode(), _text(b, "test").encode()
        else:
            raise ValueError("mode must be 'bundled' or 'files'")
        self.diag = core.diagnose(tr, te)
        self.train, self.test = tr, te
        return self.state()

    def _need(self, b):
        if b.get("version") != self.version:
            raise Conflict("input changed; state refreshed")
        if self.train is None:
            raise Conflict("no data loaded")

    def experiment(self, b):
        self._need(b)
        self.exp = core.experiment(self.train, self.test)
        return self.state()

    def release(self, b):
        self._need(b)
        pkg = core.release(self.train, self.test)
        return {"package": pkg.decode("utf-8"), "pin": hashlib.sha256(pkg).hexdigest()}

    def activate(self, b):
        self.act = None
        self.aid += 1
        import hashlib, hmac
        pkg = _text(b, "package").encode("utf-8")
        pin = _text(b, "pin", 128).strip()
        if len(pin) != 64 or not hmac.compare_digest(hashlib.sha256(pkg).hexdigest().encode(), pin.lower().encode()):
            raise ValueError("package digest does not match pin")
        obj = strict_json(pkg)
        if not isinstance(obj, dict) or not isinstance(obj.get("fingerprint"), str):
            raise ValueError("package fingerprint missing")
        verified = core.verify(pkg, obj["fingerprint"])
        self.act = (verified, pin)
        return self.state()

    def deactivate(self, _b):
        self.act = None
        self.aid += 1
        return self.state()

    def predict(self, b):
        if self.act is None or b.get("activation") != self.aid:
            raise Conflict("no matching active package")
        v, pin = self.act
        px = _pixels(b.get("pixels"))
        d = int(core.predict(v, px))
        return {"digit": d, "trace": {"v": 1, "pin": pin, "pixels": px, "digit": d,
                                      "digest": _digest(pin, px, d)}}

    def replay(self, b):
        if self.act is None:
            raise Conflict("no active package")
        v, pin = self.act
        t = strict_json(_text(b, "trace").encode())
        if not isinstance(t, dict) or set(t) != {"v", "pin", "pixels", "digit", "digest"}:
            raise Reject("trace has wrong shape")
        if (type(t["v"]) is not int or t["v"] != 1 or type(t["digit"]) is not int
                or not isinstance(t["pin"], str) or not isinstance(t["digest"], str)):
            raise Reject("trace has wrong types")
        if not hmac.compare_digest(t["pin"].encode(), pin.encode()):
            raise Reject("trace is bound to a different package pin")
        try:
            px = _pixels(t["pixels"])
        except ValueError as e:
            raise Reject(str(e))
        d = int(core.predict(v, px))
        if d != t["digit"]:
            raise Reject("recomputed digit differs from trace")
        if not hmac.compare_digest(_digest(pin, px, d).encode(), t["digest"].encode()):
            raise Reject("trace digest mismatch")
        return {"ok": True, "digit": d, "pin": pin}


POST = {"/api/load": App.load, "/api/reset": App.reset, "/api/experiment": App.experiment,
        "/api/release": App.release, "/api/activate": App.activate,
        "/api/deactivate": App.deactivate, "/api/predict": App.predict,
        "/api/replay": App.replay}


class Handler(BaseHTTPRequestHandler):
    server_version = "DigitBench"
    sys_version = ""
    timeout = 6

    def log_message(self, *a):  # no request logging: nothing sensitive is written
        pass

    def _send(self, code, body, ctype="application/json", nonce=None):
        if not isinstance(body, bytes):
            body = json.dumps(body, default=lambda o: float(o) if isinstance(o, Fraction) else json.JSONEncoder().default(o)).encode("utf-8")
        csp = ("default-src 'none'; connect-src 'self'; frame-ancestors 'none'; "
               "base-uri 'none'; form-action 'none'")
        if nonce:
            csp += f"; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'"
        self.send_response(code)
        for k, v in (("Content-Type", ctype), ("Content-Length", str(len(body))),
                     ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                     ("Referrer-Policy", "no-referrer"), ("Content-Security-Policy", csp),
                     ("Cross-Origin-Resource-Policy", "same-origin")):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._send(code, {"error": str(msg)[:200]})

    def _guard(self):
        port = self.server.server_address[1]
        if self.headers.get("Host") != f"{HOST}:{port}":
            self._err(403, "bad host")
            return False
        if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
            self._err(403, "cross-site request refused")
            return False
        return True

    def _call(self, fn, body):
        app = self.server.app
        try:
            with app.lock:
                out = fn(app, body)
            self._send(200, out)
        except Conflict as e:
            self._err(409, e)
        except Reject as e:
            self._send(422, {"ok": False, "error": str(e)})
        except ValueError as e:
            self._err(400, e)
        except Exception:
            self._err(500, "internal error")

    def do_GET(self):
        if not self._guard():
            return
        if self.path == "/":
            html = (DIR / "index.html").read_text("utf-8")
            nonce = secrets.token_urlsafe(16)
            self._send(200, html.replace("__NONCE__", nonce).encode(),
                       "text/html; charset=utf-8", nonce)
        elif self.path == "/api/state":
            self._call(App.state, {})
        else:
            self._err(404, "not found")

    def do_POST(self):
        for _h in ("Content-Length", "Content-Type", "Host", "Origin"):
            if len(self.headers.get_all(_h, [])) > 1:
                return self._err(400, "ambiguous headers")
        _cl = self.headers.get("Content-Length", "")
        if len(_cl) > 9:
            return self._err(413, "body too large")
        if not self._guard():
            return
        fn = POST.get(self.path)
        if fn is None:
            return self._err(404, "not found")
        port = self.server.server_address[1]
        if self.headers.get("Origin") != f"http://{HOST}:{port}":
            return self._err(403, "cross-origin request refused")
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            return self._err(415, "application/json required")
        if self.headers.get("Transfer-Encoding") is not None:
            return self._err(400, "chunked bodies not supported")
        n = self.headers.get("Content-Length", "")
        if not (n.isascii() and n.isdigit()):
            return self._err(411, "Content-Length required")
        if int(n) > MAX_BODY:
            return self._err(413, "body too large")
        try:
            raw = self.rfile.read(int(n))
        except OSError:
            return
        if len(raw) != int(n):
            return self._err(400, "truncated body")
        try:
            body = strict_json(raw)
        except ValueError:
            return self._err(400, "invalid JSON")
        if not isinstance(body, dict):
            return self._err(400, "JSON object required")
        self._call(fn, body)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16
    max_handlers = 8
    io_timeout = 6

    def __init__(self, *args, **kwargs):
        self._slots = threading.BoundedSemaphore(self.max_handlers)
        super().__init__(*args, **kwargs)

    def handle_error(self, request, client_address):
        import sys
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)

    def _reject(self, request):
        try:
            request.settimeout(1)
            request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        except OSError:
            pass
        finally:
            self.shutdown_request(request)

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            return self._reject(request)
        try:
            request.settimeout(self.io_timeout)
            threading.Thread(
                target=self.process_request_thread,
                args=(request, client_address),
                daemon=True,
            ).start()
        except BaseException:
            self._slots.release()
            self.shutdown_request(request)
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


def make_server(port=0):
    srv = Server((HOST, port), Handler)
    srv.app = App()
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    srv = make_server(ap.parse_args().port)
    print(f"Digit workbench: http://{HOST}:{srv.server_address[1]}/  (Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
