# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Project contributors
"""custom-v1: bounded numeric-CSV schema extension. Python 3 stdlib only."""
import csv
import hashlib
import hmac
import io
import json
import math
import re
import secrets
import unicodedata

from pipeline import _fit as fit, _decide as decide
from analytics import analyze

VERSION = 'custom-v1'
MAX_BYTES, MAX_ROWS, MAX_COLS, MAX_CELL, MAX_PKG = 300_000, 1000, 24, 128, 2_000_000
MAX_ABS = 1e6
RATIOS = (0.50, 0.15, 0.15, 0.20)
SPLITS = ('fit', 'validation', 'calibration', 'test')
SPEC_KEYS = frozenset(('features', 'label', 'group', 'label_type', 'group_type'))
_NUM = re.compile(r'\A-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z', re.ASCII)
_INT = re.compile(r'0|-?[1-9][0-9]{0,17}')
_HEX = re.compile(r'[0-9a-f]{64}')


# ---------------------------------------------------------------- parsing
def _num(s):
    """Canonical finite float within +-1e6, else None. -0 becomes 0.0."""
    if not _NUM.fullmatch(s):
        return None
    v = float(s)
    return v + 0.0 if math.isfinite(v) and abs(v) <= MAX_ABS else None


def _isnum(x):
    return type(x) in (int, float) and abs(x) <= 1000000


def _parse(text):
    if type(text) is not str or not text:
        raise ValueError('text must be a non-empty string')
    if text[0] == '\ufeff':
        text = text[1:]
    if len(text) > MAX_BYTES:
        raise ValueError('file is larger than 300 KB')
    for ch in text:
        if (ch < ' ' or ch > '~') and ch not in '\r\n':
            k = unicodedata.category(ch)
            if k[0] == 'C' or k in ('Zl', 'Zp'):
                raise ValueError('file contains unsafe control or format characters')
    if len(text.encode('utf-8')) > MAX_BYTES:
        raise ValueError('file is larger than 300 KB')
    rows = []
    try:
        for r in csv.reader(io.StringIO(text, newline=''), strict=True):
            rows.append(r)
            if len(rows) > MAX_ROWS + 1:
                raise ValueError('more than 1000 data rows')
    except csv.Error:
        raise ValueError('malformed CSV: strict quoting violated or oversized field') from None
    if len(rows) < 2:
        raise ValueError('need a header row and at least one data row')
    head = rows[0]
    if not 1 <= len(head) <= MAX_COLS:
        raise ValueError('between 1 and 24 columns are required')
    for n, r in enumerate(rows):
        if len(r) != len(head):
            raise ValueError('row %d has %d cells, expected %d' % (n, len(r), len(head)))
        for c in r:
            if len(c) > MAX_CELL or '"' in c or '\r' in c or '\n' in c:
                raise ValueError('row %d has an oversized cell or one containing quotes/line breaks' % n)
    if any(h == '' or h != h.strip() for h in head) or len(set(head)) != len(head):
        raise ValueError('headers must be non-empty, trimmed and unique')
    return head, rows[1:]


def preview(text):
    head, rows = _parse(text)

    def cut(s):
        return s if len(s) <= 40 else s[:39] + '\u2026'
    cols = range(len(head))
    return {
        'headers': list(head),
        'rows': [[cut(c) for c in r] for r in rows[:5]],
        'n_rows': len(rows),
        'n_cols': len(head),
        'numeric': [all(_num(r[i]) is not None for r in rows) for i in cols],
        'integer': [all(_INT.fullmatch(r[i]) is not None for r in rows) for i in cols],
    }


def _spec(spec, headers=None):
    if type(spec) is not dict or set(spec) != SPEC_KEYS:
        raise ValueError('spec must have exactly the keys: ' + ', '.join(sorted(SPEC_KEYS)))
    feats, lab, grp = spec['features'], spec['label'], spec['group']
    if (type(feats) is not list or not 1 <= len(feats) <= MAX_COLS - 1
            or any(type(x) is not str for x in feats)):
        raise ValueError('features must be a list of 1 to 23 column names')
    if type(lab) is not str or (grp is not None and type(grp) is not str):
        raise ValueError('label must be a column name; group a column name or null')
    for k in ('label_type', 'group_type'):
        if type(spec[k]) is not str or spec[k] not in ('int', 'str'):
            raise ValueError(k + " must be 'int' or 'str'")
    names = feats + [lab] + ([] if grp is None else [grp])
    if len(set(names)) != len(names):
        raise ValueError('feature, label and group columns must all be different')
    if headers is not None and any(n not in headers for n in names):
        raise ValueError('spec names a column that is not in the header')
    return {'features': list(feats), 'label': lab, 'group': grp,
            'label_type': spec['label_type'], 'group_type': spec['group_type']}


def _tok(s, kind, what, n):
    if s == '':
        raise ValueError('data row %d: %s is missing' % (n, what))
    if kind == 'int':
        if not _INT.fullmatch(s) or not (abs(int(s)) <= 9007199254740991):
            raise ValueError('data row %d: %s is not a canonical safe integer' % (n, what))
        return int(s)
    if s != s.strip():
        raise ValueError('data row %d: %s has leading/trailing whitespace' % (n, what))
    return s


def _ckey(data, idx):
    return min('%r|%s' % (data[i][1], data[i][2]) for i in idx)


def _build(text, spec):
    headers, rows = _parse(text)
    sp = _spec(spec, headers)
    ix = {h: i for i, h in enumerate(headers)}
    fi = [ix[n] for n in sp['features']]
    li = ix[sp['label']]
    gi = None if sp['group'] is None else ix[sp['group']]
    data = []
    for n, r in enumerate(rows, 1):
        fv = []
        for name, i in zip(sp['features'], fi):
            v = _num(r[i])
            if v is None:
                raise ValueError('data row %d, column "%s": missing, non-numeric, non-finite or beyond +-1e6' % (n, name))
            fv.append(v)
        lab = _tok(r[li], sp['label_type'], 'label', n)
        if gi is None:
            g = 'r:%d' % n
        else:
            g = ('i:' if sp['group_type'] == 'int' else 's:') + str(_tok(r[gi], sp['group_type'], 'group', n))
        data.append((lab, tuple(fv), g))

    classes = sorted({d[0] for d in data})
    if not 2 <= len(classes) <= 10:
        raise ValueError('need 2 to 10 distinct labels, found %d' % len(classes))
    if gi is not None:
        gl = {}
        for d in data:
            gl.setdefault(d[2], set()).add(d[0])
        mixed = sum(len(v) > 1 for v in gl.values())
        if mixed:
            raise ValueError('%d group(s) contain more than one label' % mixed)
    fk = {}
    for n, d in enumerate(data, 1):
        fk.setdefault(d[1], []).append(n)
    clash = [v for v in fk.values() if len({data[i - 1][0] for i in v}) > 1]
    if clash:
        bad = sorted(i for v in clash for i in v)
        raise ValueError('%d identical feature vector(s) carry conflicting labels (data rows %s%s); '
                         'nothing was dropped - fix or remove them and retry'
                         % (len(clash), ', '.join(map(str, bad[:8])), ', ...' if len(bad) > 8 else ''))

    # connected components over identical features and shared groups
    par = list(range(len(data)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for pick in (1, 2):
        seen = {}
        for i, d in enumerate(data):
            j = seen.setdefault(d[pick], i)
            if j != i:
                par[find(i)] = find(j)
    comps = {}
    for i in range(len(data)):
        comps.setdefault(find(i), []).append(i)
    byc = {c: [] for c in classes}
    for idx in comps.values():
        byc[data[idx[0]][0]].append(idx)

    assign = [0] * len(data)
    for c in classes:
        cl = byc[c]
        if len(cl) < 4:
            raise ValueError('label %r has only %d independent cluster(s) (groups/duplicates merged); '
                             'every label needs at least 4' % (c, len(cl)))
        cl.sort(key=lambda idx: hashlib.sha256(('%s|%r|%s' % (VERSION, c, _ckey(data, idx))).encode()).digest())
        tot = sum(len(i) for i in cl)
        tgt = [x * tot for x in RATIOS]
        cur = [0.0] * 4
        for j, idx in enumerate(cl):
            s = j if j < 4 else max(range(4), key=lambda k: (tgt[k] - cur[k]) / tgt[k])
            cur[s] += len(idx)
            for i in idx:
                assign[i] = s
    out = [[] for _ in SPLITS]
    for i, d in enumerate(data):
        out[assign[i]].append(d)
    if any({d[0] for d in s} != set(classes) for s in out):
        raise ValueError('a split is missing a label; refusing')

    gs = [{d[2] for d in s} for s in out]
    fs = [{d[1] for d in s} for s in out]
    pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
    og = sum(len(gs[a] & gs[b]) for a, b in pairs)
    of = sum(len(fs[a] & fs[b]) for a, b in pairs)
    if og or of:
        raise ValueError('internal error: splits overlap')
    cs = [0] * 4
    for idx in comps.values():
        cs[assign[idx[0]]] += 1
    diag = {
        'rows': len(data), 'features': len(sp['features']), 'splits': list(SPLITS),
        'rows_per_split': [len(s) for s in out],
        'groups_per_split': [len(g) for g in gs],
        'components_per_split': cs, 'components': len(comps),
        'largest_component_rows': max(len(i) for i in comps.values()),
        'grouping': 'per-row' if gi is None else 'explicit',
        'duplicate_rows': len(data) - len(fk), 'conflicting_vectors': 0, 'dropped_rows': 0,
        'classes': [{'label': c, 'total': sum(1 for d in data if d[0] == c),
                     'split_rows': [sum(1 for d in s if d[0] == c) for s in out]} for c in classes],
        'overlap': {'pairs_checked': len(pairs), 'shared_groups': og,
                    'shared_feature_vectors': of, 'passed': True},
    }
    body = '\n'.join(sorted(json.dumps([d[0], list(d[1]), d[2]], separators=(',', ':')) for d in data))
    head = json.dumps({'v': VERSION, 'schema': sp}, sort_keys=True, separators=(',', ':'))
    fp = hashlib.sha256((head + '\n' + body).encode('utf-8')).hexdigest()
    return {'splits': out, 'schema': sp, 'classes': classes, 'fingerprint': fp, 'diag': diag}


def partition(text, spec):
    """Return (fit, validation, calibration, test): lists of (label, floats, group)."""
    return tuple(_build(text, spec)['splits'])


# ---------------------------------------------------------------- packages
def _vec(v, n, name, positive=False):
    if (not isinstance(v, (list, tuple)) or len(v) != n
            or any(not _isnum(x) or (positive and x <= 0) for x in v)):
        raise ValueError('engine returned an invalid ' + name)
    return [float(x) for x in v]


def _call(fn, *a, **k):
    try:
        return fn(*a, **k)
    except ValueError:
        raise
    except Exception:
        raise ValueError('model engine failed') from None


def _mac(st, pb):
    return hmac.new(st['key'], VERSION.encode() + b'|' + pb, hashlib.sha256).hexdigest()


def _mk(st, pkg, sp, fp):
    pb = pkg.encode('utf-8')
    return {'package': pkg, 'digest': hashlib.sha256(pb).hexdigest(), 'pin': _mac(st, pb),
            'schema': sp, 'dataset': fp}


def _load(pkg, m=None):
    def nodup(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError('duplicate key')
            d[k] = v
        return d

    def nocon(c):
        raise ValueError('non-finite constant')
    try:
        p = json.loads(pkg, object_pairs_hook=nodup, parse_constant=nocon)
    except (ValueError, RecursionError):
        raise ValueError('package is not valid custom-v1 JSON') from None
    keys = {'version', 'schema', 'dataset', 'kind', 'params', 'labels', 'mean', 'scale', 'temperature', 'cutoff'}
    if type(p) is not dict or set(p) != keys or p['version'] != VERSION:
        raise ValueError('package is not custom-v1')
    sc = _spec(p['schema'])
    n = len(sc['features'])
    lab = p['labels']
    lt = int if sc['label_type'] == 'int' else str
    if (type(p['dataset']) is not str or not _HEX.fullmatch(p['dataset']) or type(p['kind']) is not str
            or not p['kind'] or p['params'] is None or type(lab) is not list or not 2 <= len(lab) <= 10
            or any(type(x) is not lt for x in lab) or lab != sorted(set(lab))
            or not _isnum(p['temperature']) or p['temperature'] <= 0
            or not _isnum(p['cutoff']) or not 0 <= p['cutoff'] < 1):
        raise ValueError('package fields are invalid')
    _vec(p['mean'], n, 'mean')
    _vec(p['scale'], n, 'scale', True)
    if m is not None and (sc != m['schema'] or p['dataset'] != m['dataset']):
        raise ValueError('package does not match the verified schema/dataset')
    return p


def _info(m):
    return None if m is None else {'digest': m['digest'], 'pin': m['pin'],
                                   'features': list(m['schema']['features'])}


def _rel(st):
    return {'active': _info(st['active']), 'previous': _info(st['prev']), 'candidate': _info(st['cand'])}


# ---------------------------------------------------------------- operations
def _op_preview(st, b):
    out = preview(b['text'])
    out.update(rev=st['rev'], release=_rel(st), version=VERSION,
               limits={'bytes': MAX_BYTES, 'rows': MAX_ROWS, 'columns': MAX_COLS})
    return out


def _op_train(st, b):
    c = b['cutoff']
    if not _isnum(c) or not 0 <= c <= 1:
        raise ValueError('cutoff must be a number in [0, 1]')
    c = float(c)
    info = _build(b['text'], b['spec'])
    sp, classes, fp = info['schema'], info['classes'], info['fingerprint']
    tags = sorted({d[2] for s in info['splits'] for d in s})
    amap = {t: 'g:%d' % i for i, t in enumerate(tags, 1)}  # analytics never see raw group ids
    s4 = [[(l, f, amap[g]) for l, f, g in s] for s in info['splits']]
    try:
        rep = json.loads(json.dumps(_call(analyze, *s4, cutoff=c), allow_nan=False))
    except (TypeError, ValueError, RecursionError) as e:
        if isinstance(e, ValueError) and type(e) is ValueError and str(e) and 'JSON' not in str(e) and 'Out of range' not in str(e):
            raise
        raise ValueError('analysis returned an invalid report') from None
    sel = rep.get('selected') if type(rep) is dict else None
    if (type(sel) is not str or type(rep.get('gate')) is not bool or type(rep.get('temperatures')) is not dict
            or type(rep.get('reasons')) is not list or type(rep.get('warnings')) is not list):
        raise ValueError('analysis returned an invalid report')
    gate = rep['gate']
    if gate and c >= 1:
        gate = rep['gate'] = False
        rep['reasons'].append('cutoff 1 always refuses')
    cand = None
    if gate:
        mean, scale, params = _call(fit, s4[0], list(classes))
        n = len(sp['features'])
        mean, scale = _vec(mean, n, 'mean'), _vec(scale, n, 'scale', True)
        T = rep['temperatures'].get(sel)
        if type(params) is not dict or sel not in params or not _isnum(T) or T <= 0:
            raise ValueError('engine/analysis disagree on the selected model')
        try:
            pkg = json.dumps({'version': VERSION, 'schema': sp, 'dataset': fp, 'kind': sel,
                              'params': params[sel], 'labels': classes, 'mean': mean, 'scale': scale,
                              'temperature': float(T), 'cutoff': c},
                             sort_keys=True, separators=(',', ':'), allow_nan=False)
        except (TypeError, ValueError):
            raise ValueError('engine parameters are not JSON-serialisable') from None
        if len(pkg) > MAX_PKG:
            raise ValueError('package too large')
        cand = _mk(st, pkg, sp, fp)
        _load(pkg, cand)
    st['cand'] = cand
    st['rev'] += 1
    out = {'report': rep, 'diagnostics': info['diag'], 'passed': gate, 'dataset': fp, 'rev': st['rev']}
    if cand:
        out.update(digest=cand['digest'], pin=cand['pin'])
    return out


def _op_package(st, b):
    m = st['cand']
    if m is None:
        raise ValueError('no passed model for the current training run')
    return {'package': m['package'], 'digest': m['digest'], 'pin': m['pin'], 'rev': st['rev']}


def _op_activate(st, b):
    pkg, pin = b['package'], b['pin']
    if type(pkg) is not str or type(pin) is not str or not pkg or len(pkg) > MAX_PKG:
        raise ValueError('package and pin must be strings')
    pb = pkg.encode('utf-8', 'replace')
    if not hmac.compare_digest(_mac(st, pb).encode(), pin.encode('utf-8', 'replace')):
        raise ValueError('pin does not verify this package')
    m = st['cand']
    if m is None or not hmac.compare_digest(pb, m['package'].encode('utf-8')):
        raise ValueError('not the current verified release')
    if st['active'] is not None and st['active']['digest'] == m['digest']:
        raise ValueError('this release is already active')
    _load(pkg, m)
    st['prev'], st['active'] = st['active'], m
    st['rev'] += 1
    return {'rev': st['rev'], 'release': _rel(st)}


def _op_rollback(st, b):
    if st['active'] is None or st['prev'] is None:
        raise ValueError('no previous verified release to roll back to')
    st['active'], st['prev'] = st['prev'], st['active']
    st['rev'] += 1
    return {'rev': st['rev'], 'release': _rel(st)}


def _op_predict(st, b):
    m = st['active']
    if m is None:
        raise ValueError('no active custom model')
    p = _load(m['package'], m)
    x = b['x']
    if type(x) is not list or len(x) != len(p['schema']['features']) or \
            any(not _isnum(v) or abs(v) > MAX_ABS for v in x):
        raise ValueError('x must be a list of %d finite numbers within +-1e6' % len(p['schema']['features']))
    res = _call(decide, {'kind': p['kind'], 'params': p['params'], 'labels': p['labels'],
                         'mean': p['mean'], 'scale': p['scale'], 'temperature': p['temperature']},
                         [float(v) for v in x])
    try:
        lab, conf = res
    except (TypeError, ValueError):
        raise ValueError('engine returned an invalid prediction') from None
    if (not any(lab == l and type(lab) is type(l) for l in p['labels']) or not _isnum(conf)
            or not 0 <= conf <= 1 + 1e-9):
        raise ValueError('engine returned an invalid prediction')
    conf = min(float(conf), 1.0)
    abstain = not (conf >= p['cutoff'] and p['cutoff'] < 1)
    return {'label': None if abstain else lab, 'confidence': conf, 'abstain': abstain,
            'cutoff': p['cutoff'], 'digest': m['digest'], 'rev': st['rev']}


_OPS = {
    'preview': (('text',), _op_preview),
    'train': (('text', 'spec', 'cutoff', 'rev'), _op_train),
    'package': (('rev',), _op_package),
    'activate': (('package', 'pin', 'rev'), _op_activate),
    'rollback': (('rev',), _op_rollback),
    'predict': (('x', 'rev'), _op_predict),
}


class CustomMixin:
    """POST /api/custom handler; the caller serialises calls with its lock."""

    def custom(self, b):
        st = self.__dict__.get('_custom_state')
        if st is None:
            st = self.__dict__['_custom_state'] = {
                'rev': 0, 'key': secrets.token_bytes(32), 'cand': None, 'active': None, 'prev': None}
        if type(b) is not dict:
            raise ValueError('request body must be an object')
        op = b.get('op')
        if type(op) is not str or op not in _OPS:
            raise ValueError('unknown op')
        fields, fn = _OPS[op]
        if set(b) != {'op', *fields}:
            raise ValueError('op %s takes exactly: %s' % (op, ', '.join(('op',) + fields)))
        if op != 'preview':
            r = b['rev']
            if type(r) is not int or r < 0:
                raise ValueError('rev must be a non-negative integer')
            if r != st['rev']:
                raise ValueError('stale revision: state changed, refresh and retry')
        return fn(st, b)
