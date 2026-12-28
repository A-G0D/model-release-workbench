# MIT License - Copyright (c) 2026 Project contributors
"""Reliability mixin: manifest, rollback, redacted/raw export, replay.

Assumes every public method is called under the server's existing lock, and
that pipeline.verify(model, provenance, pin) raises (or returns False) on failure.
"""
import hashlib
import hmac
import math
import os

import pipeline

SCHEMAS = {"digits-v2": ("int", 64), "wine-v2": ("num", 13)}
MAX_MODEL, MAX_PROV, MAX_PIN, CAP = 131072, 32768, 256, 64


def _sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _manifest(model, prov, pin, schema):
    return {"model_sha256": _sha(model), "provenance_sha256": _sha(prov),
            "pin": pin, "schema": schema}


def _strs(model, prov, pin):
    """Type and size caps, applied before anything is parsed or verified."""
    for v, cap, n in ((model, MAX_MODEL, "model"), (prov, MAX_PROV, "provenance"),
                      (pin, MAX_PIN, "pin")):
        if type(v) is not str or not v or len(v) > cap or len(v.encode("utf-8")) > cap:
            raise ValueError(n + " invalid or too large")
    if not (pin.isascii() and pin.isprintable()):
        raise ValueError("pin invalid")


def _vx(schema, x):
    kind, n = SCHEMAS[schema]
    if type(x) is not list or len(x) != n:
        raise ValueError("x needs %d values" % n)
    out = []
    for v in x:
        if type(v) is bool or not isinstance(v, (int, float)):
            raise ValueError("x values must be numbers")
        if isinstance(v, float) and not math.isfinite(v):
            raise ValueError("x values must be finite")
        if kind == "int":
            if type(v) is float and v.is_integer():
                v = int(v)
            if type(v) is not int or not 0 <= v <= 16:
                raise ValueError("digits need ints 0..16")
        else:
            if abs(v) > 1e9:
                raise ValueError("x value out of range")
            v = float(v)
        out.append(v)
    return out


def _eq(a, b):
    """Typed comparison tolerant of JSON float normalization."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    na, nb = isinstance(a, (int, float)), isinstance(b, (int, float))
    if na or nb:
        if not (na and nb):
            return False
        if type(a) is int and type(b) is int:
            return a == b
        if (type(a) is int and abs(a) > 10**12) or (type(b) is int and abs(b) > 10**12):
            return False
        return float(a) == float(b)
    if isinstance(a, str) or isinstance(b, str):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq(p, q) for p, q in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    return False


class Reliability:
    _prev = None  # (active dict, (model, provenance, pin)) of the prior deployment
    _cur = None   # (model, provenance, pin) of the current deployment

    # ---- per-session keyed commitments (random key, never exported) ----
    def _k(self):
        k = self.__dict__.get("_key")
        if k is None:
            k = self._key = os.urandom(32)
        return k

    def _kid(self):
        return hashlib.sha256(b"workbench/kid\0" + self._k()).hexdigest()[:16]

    def _commit(self, pin, i, x):
        msg = "%s|%d|%s" % (pin, i, ",".join(repr(float(v)) for v in x))
        return hmac.new(self._k(), msg.encode(), "sha256").hexdigest()

    # ---- state / lifecycle ----
    def state(self):
        s = super().state()
        s["rollback_pin"] = self._prev[0]["pin"] if self._prev else None
        s["trace"] = len(self.trace)
        return s

    def load(self, b):
        self._prev=self._cur=None
        return super().load(b)

    def cutoff(self, b):
        out = super().cutoff(b)
        if self.active is None:
            self._prev = self._cur = None
        return out

    def package(self, b):
        out = dict(super().package(b))
        schema=self.exp["schema"]
        out["manifest"] = _manifest(out["model"], out["provenance"], out["pin"], schema)
        return out

    def activate(self, b):
        self.fresh(b)
        src, schema = b.get("source"), b.get("schema")
        if src not in ("release", "upload"):
            raise ValueError("source must be release or upload")
        schema=self.exp["schema"] if src=="release" and self.exp else b.get("schema")
        if not isinstance(schema,str):
            raise ValueError("schema must be a string")
        if src=="upload" and isinstance(b.get("pin"),str):
            b["pin"]=b["pin"].strip()
        m=b.get("model")
        if schema=="digit-release-v1" or (src=="upload" and isinstance(m,str) and "digit-release-v1" in m):
            raise ValueError("digit-release-v1 is incompatible: it has no normalization calibration; the original is untouched; retrain locally")
        if schema not in SCHEMAS:  # also rejects digit-release-v1
            raise ValueError("unsupported schema")
        if src == "release":
            if not self.release:
                raise ValueError("no release available")
            model, prov, pin = self.release
            if b.get("pin") is not None and b["pin"] != pin:
                raise ValueError("pin does not match release")
        else:
            model, prov, pin = b.get("model"), b.get("provenance"), b.get("pin")
        _strs(model, prov, pin)
        ind = b.get("independent")
        if ind is not None and type(ind) is not bool:
            raise ValueError("independent must be boolean")
        cur = self.active
        have = (cur or {}).get("schema") or getattr(self, "schema", None)
        if have and schema != have and ind is not True:
            raise ValueError("independent:true required to activate another schema")
        from guards import bounded

        for v in (model, prov):
            bounded(v.encode("utf-8"))
        if 'manifest' in b and not isinstance(b['manifest'], dict):
            raise ValueError('manifest must be an object')
        mf = b.get("manifest")
        if mf is not None and mf != _manifest(model, prov, pin, schema):
            raise ValueError("manifest mismatch")
        b2 = {k: v for k, v in b.items() if k != "manifest"}
        b2.update(source=src, model=model, provenance=prov, pin=pin, schema=schema)
        old = (self.active, self.trace, self.version)
        out = super().activate(b2)  # verifies; leaves state untouched on failure
        a = self.active
        if not a or a is cur or a.get("schema") != schema or a.get("pin") != pin:
            self.active, self.trace, self.version = old
            raise ValueError("verified artifact does not match requested schema/pin")
        if cur is not None and cur['pin'] != pin:
            self._prev = (cur, self._cur)
        self._cur = (model, prov, pin)
        return out

    def rollback(self, b):
        self.fresh(b)
        self._need_active()
        if not self._prev or not self._prev[1]:
            raise ValueError("no prior deployment")
        prev, st = self._prev
        _strs(*st)
        try:
            ok = pipeline.verify(*st)
        except Exception as e:
            raise ValueError("reverification failed") from e
        if ok is False:
            raise ValueError("reverification failed")
        self._prev = (self.active, self._cur)
        self.active = dict(prev, verified=ok)
        self._cur = st
        self.trace = []
        self.version += 1
        return {"pin": prev["pin"]}

    # ---- prediction / trace ----
    def predict(self, b):
        self.fresh(b)
        self._need_active()
        x = _vx(self.active["schema"], b.get("x"))
        out = super().predict(dict(b, x=x))
        del self.trace[:-CAP]
        return dict(out, pin=self.active["pin"])

    def export(self, b):
        self.fresh(b)
        self._need_active()
        raw, loc = b.get("raw", False), b.get("local_only", False)
        if type(raw) is not bool or type(loc) is not bool or (raw or loc) and not (raw and loc):
            raise ValueError("raw export needs raw:true and local_only:true together")
        a = self.active
        pin = a["pin"]
        es = []
        for i, t in enumerate(self.trace[-CAP:]):
            e = {"i": i, "result": t["result"], "commit": self._commit(pin, i, t["x"])}
            if raw:
                e["x"] = list(t["x"])
            es.append(e)
        return {"trace": {"mode": "raw" if raw else "redacted", "entries": es, "pin": pin,
                          "schema": a["schema"], "count": len(es), "session": self._kid()}}

    def _row(self, pin, sch, i, e, x, same):
        try:
            if (type(e) is not dict or type(e.get("i")) is not int or e["i"] != i
                    or "result" not in e or x is None):
                return False
            x = _vx(sch, x)
            if same:
                c = e.get("commit")
                if type(c) is not str or not hmac.compare_digest(
                        c.encode(), self._commit(pin, i, x).encode()):
                    return False
            return _eq(e["result"], self._predict(x))
        except ValueError:
            return False

    def replay(self, b):
        self.fresh(b)
        self._need_active()
        pin, sch = self.active["pin"], self.active["schema"]
        t = b.get("trace")
        same = False
        if t is None:  # live replay of the in-memory trace
            es = [{"i": i, "result": e["result"]} for i, e in enumerate(self.trace)]
            xs = [e["x"] for e in self.trace]
        else:
            if type(t) is not dict or t.get("mode") not in ("redacted", "raw"):
                raise ValueError("bad trace")
            if type(t.get("pin")) is not str or t["pin"] != pin:
                raise ValueError("trace pin does not match active deployment")
            if t.get("schema", sch) != sch:
                raise ValueError("trace schema mismatch")
            es = t.get("entries")
            if type(es) is not list or len(es) > CAP:
                raise ValueError("bad entries")
            if set(t)!={"pin","schema","mode","count","entries","session"}:
                raise ValueError("trace keys invalid")
            if t["schema"]!=sch:
                raise ValueError("trace schema mismatch")
            if t["mode"] not in ("raw","redacted"):
                raise ValueError("trace mode invalid")
            n=len(es)
            if type(t["count"]) is not int or t["count"]!=n or not 1<=n<=64:
                raise ValueError("trace count invalid")
            HX="0123456789abcdef"
            s=t["session"]
            if not isinstance(s,str) or len(s)!=16 or any(c not in HX for c in s):
                raise ValueError("trace session invalid")
            ok_keys={"i","result","commit"}|({"x"} if t["mode"]=="raw" else set())
            for e in es:
                if not isinstance(e,dict) or set(e)!=ok_keys:
                    raise ValueError("trace entry keys invalid")
                cm=e["commit"]
                if not isinstance(cm,str) or len(cm)!=64 or any(c not in HX for c in cm):
                    raise ValueError("trace commit invalid")
            same = t.get("session") == self._kid()
            inp = b.get("inputs")
            if not same and t["mode"]=="redacted" and inp is None:
                raise ValueError("redacted trace from another session requires supplied inputs")
            if t["mode"] == "raw":
                xs = [e.get("x") if type(e) is dict else None for e in es]
            elif inp is not None:
                if type(inp) is not list or len(inp) > CAP:
                    raise ValueError("inputs must be a list of at most %d" % CAP)
                xs = inp
            else:
                xs = [e["x"] for e in self.trace]
        bad = []
        for i in range(max(len(es), len(xs))):
            e = es[i] if i < len(es) else None
            x = xs[i] if i < len(xs) else None
            if not self._row(pin, sch, i, e, x, same):
                bad.append(i)
        return {"replay": {"checked": len(es), "ok": not bad, "mismatched": bad}}
