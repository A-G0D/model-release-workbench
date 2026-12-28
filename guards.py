# MIT License - Copyright (c) 2026 Project contributors
import re

MAX_BODY = 2 * 1024 * 1024
MAX_DEPTH = 24
MAX_TOKENS = 100000
_ONCE = {"content-length", "content-type", "host", "origin", "x-workbench-token",
         "authorization", "cookie", "transfer-encoding"}
_DIGITS = re.compile(r"[0-9]{1,10}")
_JSON = re.compile(r'application/json(?:\s*;\s*charset\s*=\s*"?utf-8"?)?', re.I)
_STR = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*"', re.S)
_PUNCT = re.compile(rb"[\[\]{},:]")
_BRACKET = re.compile(rb"[\[\]{}]")
_PAIR = {b"]": b"[", b"}": b"{"}


def check_headers(headers):
    """Return 0 if acceptable, 400 for malformed/ambiguous, 413 for oversize."""
    try:
        pairs = [(str(k).strip().lower(), str(v)) for k, v in headers.items()]
    except Exception:
        return 400
    seen = {}
    for k, v in pairs:
        if "\r" in v or "\n" in v or "\x00" in v:
            return 400
        seen[k] = seen.get(k, 0) + 1
    if "transfer-encoding" in seen:
        return 400
    if any(seen.get(k, 0) > 1 for k in _ONCE):
        return 400
    n = 0
    cl = next((v for k, v in pairs if k == "content-length"), None)
    if cl is not None:
        cl = cl.strip(" \t")
        if not _DIGITS.fullmatch(cl):
            return 400
        n = int(cl)
    ct = next((v for k, v in pairs if k == "content-type"), None)
    if ct is not None or n > 0:
        if ct is None or not _JSON.fullmatch(ct.strip()):
            return 400
    return 413 if n > MAX_BODY else 0


def bounded(raw):
    """Pre-parse size/nesting/token limits; strings (with escapes) are ignored."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_BODY:
        raise ValueError("body too large")
    raw = bytes(raw)
    strings = _STR.findall(raw)
    rest = _STR.sub(b'""', raw)
    if rest.count(b'"') != 2 * len(strings):
        raise ValueError("unterminated string")
    if len(strings) + len(_PUNCT.findall(rest)) > MAX_TOKENS:
        raise ValueError("too many tokens")
    stack = []
    for m in _BRACKET.findall(rest):
        if m in (b"[", b"{"):
            stack.append(m)
            if len(stack) > MAX_DEPTH:
                raise ValueError("nesting too deep")
        elif not stack or stack.pop() != _PAIR[m]:
            raise ValueError("unbalanced brackets")
    if stack:
        raise ValueError("unbalanced brackets")
