from pipeline import _fit as fit, _z as standardize, _logits as scores, GRID as grid, evaluate, _run


def partitions(schema, raw, hold=None, cutoff=1.0):
    if isinstance(raw, tuple) and hold is None:
        raw, hold = raw
    return _run(schema, raw, hold, cutoff, parts_only=True)


def reference(schema, raw, hold=None, cutoff=1.0):
    if isinstance(raw, tuple) and hold is None:
        raw, hold = raw
    return evaluate(schema, raw, hold, cutoff)
