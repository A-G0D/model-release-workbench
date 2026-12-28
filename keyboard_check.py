#!/usr/bin/env python3
"""Optional keyboard + accessibility-heuristic check using an already-installed Playwright (Python).

Env: BROWSER_PATH=<chromium executable> (optional; otherwise Playwright's own Chromium).
Starts workbench.make_server(0) on loopback in a daemon thread; blocks any non-loopback request.
Exit codes: 0 no FAIL (WARNs may exist), 1 FAIL, 2 setup problem, 77 skipped (no Playwright/browser).
Heuristics only. This is NOT a WCAG conformance evaluation.
MIT License - Copyright (c) 2026 Project contributors
"""
import sys
sys.dont_write_bytecode = True
import os, re, threading
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
SEL = dict(load="#load", compare="#compare-run", gate="#compare-gate", cut="#cut", refuse="#refuse")
CUTOFF = ".65"
PASS_RE = re.compile(r"pass", re.I)            # adjust locally to the real gate wording
FAIL_RE = re.compile(r"fail|refus|reject", re.I)
MAX_TABS, TIMEOUT = 120, 60_000
LOCAL = ("127.0.0.1", "localhost", "::1")
OUT = []

Q = ("a[href],button,input:not([type=hidden]),select,textarea,summary,"
     "[role=button],[role=link],[role=checkbox],[role=tab],[tabindex]")
DESC = ("()=>{const e=document.activeElement;return e&&e!==document.body?"
        "e.tagName.toLowerCase()+(e.id?'#'+e.id:''):null}")
FOCUS = ("()=>{const s=getComputedStyle(document.activeElement);"
         "return {outline:s.outlineStyle!=='none'&&parseFloat(s.outlineWidth)>0,shadow:s.boxShadow!=='none'}}")
KIND = ("()=>{const e=document.activeElement,t=(e.type||'').toLowerCase(),n=e.tagName.toLowerCase();"
        "if(n==='textarea'||(n==='input'&&['','text','number','search','tel'].includes(t)))return 'text';"
        "if(n==='input'&&['checkbox','radio'].includes(t))return 'toggle';"
        "if((n==='input'&&t==='range')||n==='select')return 'other';return 'press'}")
SETJS = ("(e,v)=>{e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));"
         "e.dispatchEvent(new Event('change',{bubbles:true}))}")
ENABLED = ("(s)=>{const e=document.querySelector(s);"
           "return !!e&&!e.disabled&&e.getAttribute('aria-disabled')!=='true'}")
CHANGED = ("([s,p])=>{const e=document.querySelector(s);const t=e?e.textContent.trim():'';"
           "return t.length>0&&t!==p}")
INIT = "window.__f=new Set();window.addEventListener('focusin',e=>window.__f.add(e.target),true)"
VIS = ("const vis=e=>{const r=e.getBoundingClientRect(),s=getComputedStyle(e);"
       "return r.width>0&&r.height>0&&s.visibility!=='hidden'&&s.display!=='none'};")
AUDIT = r"""([q,g])=>{""" + VIS + r"""
 const txt=e=>(e.textContent||'').trim();
 const ref=v=>(v||'').split(/\s+/).map(i=>document.getElementById(i)).filter(Boolean).map(txt).join(' ').trim();
 const id=e=>e.tagName.toLowerCase()+(e.id?'#'+e.id:'');
 const nat=['a','button','input','select','textarea','summary'];
 const controls=[...document.querySelectorAll(q)].filter(vis).map(e=>{
  const tag=e.tagName.toLowerCase(),type=(e.type||'').toLowerCase();
  const form=['input','select','textarea'].includes(tag)&&!['button','submit','reset','image'].includes(type);
  const labels=e.labels?[...e.labels].map(txt).join(' ').trim():'';
  const own=(['button','a','summary'].includes(tag)||e.hasAttribute('role'))?txt(e):'';
  const name=(e.getAttribute('aria-label')||ref(e.getAttribute('aria-labelledby'))||labels||own||
   (['button','submit','reset'].includes(type)?e.value:'')||e.getAttribute('title')||'').trim();
  return {id:id(e),form,nativeLabel:!!labels,name,tabindex:e.tabIndex,native:nat.includes(tag),
          role:e.getAttribute('role'),disabled:!!e.disabled};});
 const gate=g?document.querySelector(g):null;
 return {controls,lang:document.documentElement.lang||'',title:document.title||'',
  main:!!document.querySelector('main,[role=main]'),noAlt:document.querySelectorAll('img:not([alt])').length,
  clickable:[...document.querySelectorAll('[onclick]')].filter(e=>!nat.includes(e.tagName.toLowerCase())&&
   !e.hasAttribute('tabindex')&&!e.hasAttribute('role')).map(id),
  gateLive:gate?!!gate.closest('[aria-live],[role=status],[role=alert],[role=log]'):null};}"""
MISSED = ("(q)=>{" + VIS + "return [...document.querySelectorAll(q)].filter(e=>vis(e)&&!e.disabled&&e.tabIndex>=0&&"
          "e.type!=='radio'&&!window.__f.has(e)).map(e=>e.tagName.toLowerCase()+(e.id?'#'+e.id:''))}")


def rec(status, msg):
    OUT.append((status, msg))
    print("[%s] %s" % (status, msg))


def tab_to(page, sel, seen):
    for n in range(1, MAX_TABS + 1):
        page.keyboard.press("Tab")
        seen.append(page.evaluate(DESC))
        if page.evaluate("(s)=>!!document.activeElement&&document.activeElement.matches(s)", sel):
            return n
    return None


def reach(page, key, seen):
    sel = SEL[key]
    n = tab_to(page, sel, seen)
    if n is None:
        rec("FAIL", "%s not reachable with Tab within %d presses" % (sel, MAX_TABS))
        return False
    rec("PASS", "%s reached by Tab (%d press(es))" % (sel, n))
    f = page.evaluate(FOCUS)
    if f["outline"] or f["shadow"]:
        rec("PASS", "%s: focus indicator detected (outline/box-shadow)" % sel)
    else:
        rec("WARN", "%s: no outline/box-shadow while focused; indicator may be missing (border/background changes are not detected)" % sel)
    return True


def type_value(page, sel, text):
    if page.evaluate(KIND) == "text":
        page.keyboard.press("End")
        for _ in range(16):
            page.keyboard.press("Backspace")
        page.keyboard.type(text)
    else:
        rec("WARN", "%s is not a plain text/number field; value set by script, not by keyboard" % sel)
        page.eval_on_selector(sel, SETJS, text)


def trigger(page, key):
    k = page.evaluate(KIND)
    if k in ("text", "other"):
        type_value(page, SEL[key], "1")
    else:
        page.keyboard.press("Space" if k == "toggle" else "Enter")


def compare(page, seen, prev, first=False):
    if not reach(page, "compare", seen):
        return None
    if first:
        a = page.evaluate(DESC)
        page.keyboard.press("Shift+Tab")
        b = page.evaluate(DESC)
        page.keyboard.press("Tab")
        c = page.evaluate(DESC)
        (rec("PASS", "Shift+Tab moves away and Tab returns to %s" % a) if b != a and c == a
         else rec("FAIL", "reverse tab order inconsistent: %s -> %s -> %s" % (a, b, c)))
    page.keyboard.press("Enter")
    page.wait_for_function(CHANGED, arg=[SEL["gate"], prev])
    return (page.text_content(SEL["gate"]) or "").strip()


def flow(page, seen):
    rec("PASS" if page.title().strip() else "WARN", "document title %s" % ("present" if page.title().strip() else "missing"))
    if reach(page, "load", seen):
        page.keyboard.press("Enter")
        page.wait_for_load_state("networkidle")
        page.wait_for_function(ENABLED, arg=SEL["compare"])
        rec("PASS", "built-in load activated with Enter; compare control is enabled")
    if reach(page, "cut", seen):
        type_value(page, SEL["cut"], CUTOFF)
        try:
            ok = abs(float(page.input_value(SEL["cut"])) - float(CUTOFF)) < 1e-9
        except Exception:
            ok = False
        rec("PASS" if ok else "FAIL", "cutoff field reads %s after typing" % CUTOFF)
    prev = (page.text_content(SEL["gate"]) or "").strip()
    try:
        g1 = compare(page, seen, prev, first=True)
        if g1 is not None:
            ok = bool(PASS_RE.search(g1)) and not FAIL_RE.search(g1)
            rec("PASS" if ok else "FAIL", "gate at cutoff %s: %r (expected to match %s)" % (CUTOFF, g1[:80], PASS_RE.pattern))
    except Exception as e:
        rec("FAIL", "first compare produced no gate text: %s" % type(e).__name__)
        g1 = prev
    if reach(page, "refuse", seen):
        with page.expect_response(
            lambda r: r.request.method == "POST" and r.url.split("?")[0].endswith("/api/cutoff"),
            timeout=5000,
        ) as response_info:
            page.keyboard.press("Enter")
        cutoff_response = response_info.value
        if not cutoff_response.ok:
            raise RuntimeError(f"/api/cutoff returned HTTP {cutoff_response.status}")
        page.locator("#gate").get_by_text("Gate refused").wait_for(state="visible", timeout=5000)
        try:
            v = float(page.input_value(SEL["cut"]))
            rec("PASS" if v == 1 else "WARN", "cutoff field reads %s after %s (refusal expects 1)" % (v, SEL["refuse"]))
        except Exception:
            rec("WARN", "could not read cutoff value after %s" % SEL["refuse"])
    try:
        g2 = compare(page, seen, g1 or "")
        if g2 is not None:
            rec("PASS" if FAIL_RE.search(g2) else "FAIL", "gate after refusal: %r (expected to match %s)" % (g2[:80], FAIL_RE.pattern))
    except Exception as e:
        rec("FAIL", "second compare produced no new gate text: %s" % type(e).__name__)


def audit(page):
    a = page.evaluate(AUDIT, [Q, SEL["gate"]])
    rec("PASS" if a["lang"] else "WARN", "html lang %s" % (repr(a["lang"]) if a["lang"] else "missing"))
    rec("PASS" if a["main"] else "WARN", "main landmark %s" % ("present" if a["main"] else "not found"))
    if a["noAlt"]:
        rec("WARN", "%d <img> without alt attribute" % a["noAlt"])
    for cid in a["clickable"]:
        rec("WARN", "%s has onclick but is not natively focusable (inline handlers only; addEventListener is invisible here)" % cid)
    if a["gateLive"] is False:
        rec("WARN", "%s is not inside a live region (aria-live/role=status|alert); screen-reader users may not hear results" % SEL["gate"])
    for c in a["controls"]:
        if not c["name"]:
            rec("WARN", "%s: no accessible name found (heuristic)" % c["id"])
        if c["form"] and not c["nativeLabel"]:
            rec("WARN", "%s: form control without native <label> (name from %s)" % (c["id"], "aria/title" if c["name"] else "nothing"))
        if c["role"] and not c["native"] and c["tabindex"] < 0:
            rec("WARN", "%s: role=%s but not keyboard focusable" % (c["id"], c["role"]))
        if c["tabindex"] > 0:
            rec("WARN", "%s: positive tabindex distorts tab order" % c["id"])
    n = len(a["controls"])
    rec("INFO", "%d visible interactive controls inspected" % n)
    last, run, trap = None, 0, False
    for _ in range(n + 3):
        page.keyboard.press("Tab")
        d = page.evaluate(DESC)
        run = run + 1 if d == last else 0
        trap, last = trap or run >= 3, d
    rec("WARN" if trap else "PASS", "possible keyboard trap (focus stuck)" if trap else "no keyboard trap seen during a full Tab cycle")
    for m in page.evaluate(MISSED, Q):
        rec("WARN", "%s never received focus (may be disabled/hidden until state changes; radio groups skipped)" % m)


def guard(route, blocked):
    s = urlsplit(route.request.url)
    if s.scheme in ("data", "blob", "about") or (s.hostname or "") in LOCAL:
        route.continue_()
    else:
        blocked.append(route.request.url)
        route.abort()


def run(sync_playwright, exe, url):
    blocked, errors, seen = [], [], []
    with sync_playwright() as p:
        try:
            br = p.chromium.launch(headless=True, executable_path=exe, args=[
                "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost"])
        except Exception as e:
            print("SKIP: cannot launch Chromium (%s); set BROWSER_PATH to a Chromium executable" % type(e).__name__)
            return 77
        try:
            ctx = br.new_context()
            ctx.route("**/*", lambda r: guard(r, blocked))
            page = ctx.new_page()
            page.set_default_timeout(TIMEOUT)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.add_init_script(INIT)
            page.goto(url)
            try:
                flow(page, seen)
                audit(page)
            except Exception as e:
                rec("FAIL", "unexpected error: %s: %s" % (type(e).__name__, str(e)[:200]))
        finally:
            br.close()
    for u in blocked:
        rec("FAIL", "blocked non-loopback request: %s" % u)
    for e in errors:
        rec("FAIL", "uncaught page error: %s" % e[:200])
    order = [d for i, d in enumerate(seen) if d and (i == 0 or d != seen[i - 1])]
    print("\nTab order observed during flow (first 25): %s" % " > ".join(order[:25]))
    fails = [m for s, m in OUT if s == "FAIL"]
    warns = [m for s, m in OUT if s == "WARN"]
    print("\n%d FAIL, %d WARN. Heuristic checks only; not a WCAG evaluation. Do the manual checklist in RELEASE.md." % (len(fails), len(warns)))
    return 1 if fails else 0


def main():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("SKIP: Playwright for Python is not installed (this check is optional)")
        return 77
    try:
        from workbench import make_server
        srv = make_server(0)
    except Exception as e:
        print("setup error: cannot create server: %r" % (e,))
        return 2
    host, port = srv.server_address[:2]
    if host not in LOCAL:
        srv.server_close()
        print("ABORT: server bound to %r, not loopback" % host)
        return 2
    url = "http://%s:%d/" % ("[%s]" % host if ":" in host else host, port)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        return run(sync_playwright, os.environ.get("BROWSER_PATH") or None, url)
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


if __name__ == "__main__":
    sys.exit(main())
