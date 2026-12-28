import csv
import json
import math
from pathlib import Path

import pipeline as p

HERE = Path(__file__).resolve().parent


def read_rows(name):
    with open(HERE / name, newline="") as f:
        return [r for r in csv.reader(f) if r]


def to_text(rows):
    out = []
    for r in rows:
        out.append(",".join(str(c) for c in r))
    return ("\n".join(out) + "\n").encode("ascii")


def add_groups(rows, prefix):
    return [list(r) + [f"{prefix}{i // 2}"] for i, r in enumerate(rows)]


def counts_of(rep):
    c = rep.get("counts", rep)
    return {k: c[k] for k in ("fit", "validation", "calibration", "test")}


def rejects(fn):
    try:
        fn()
    except Exception:
        return True
    return False


def walk(o):
    yield o
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(k)
            yield from walk(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from walk(v)


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def assert_no_vectors(blob, vectors, dim, label):
    doc = json.loads(blob)
    for node in walk(doc):
        if isinstance(node, list) and len(node) >= dim:
            nums = [float(v) for v in node if is_num(v)]
            if len(nums) == len(node):
                for i in range(len(nums) - dim + 1):
                    assert tuple(nums[i:i + dim]) not in vectors, f"feature vector leaked in {label}"


def feat_digits(rows):
    return [[float(c) for c in r[:64]] for r in rows]


def feat_wine(rows):
    return [[float(c) for c in r[1:14]] for r in rows]


def test_digits_group_stress(train, test):
    gtrain = add_groups(train, "trn")
    gtest = add_groups(test, "tst")
    tr_groups = {r[-1] for r in gtrain}
    te_groups = {r[-1] for r in gtest}
    assert not (tr_groups & te_groups)
    assert len(tr_groups) == math.ceil(len(train) / 2)
    assert len(te_groups) == math.ceil(len(test) / 2)
    for i in range(0, len(gtrain) - 1, 2):
        assert gtrain[i][-1] == gtrain[i + 1][-1]

    rep = p.evaluate("digits-v2", to_text(gtrain), holdout=to_text(gtest))
    c = counts_of(rep)
    assert c["test"] == len(test) == 100
    assert c["fit"] + c["validation"] + c["calibration"] == len(train) == 300
    assert all(v > 0 for v in c.values())
    assert 0.0 <= rep["coverage"] <= 1.0
    assert 0.0 <= rep["test_accuracy"] <= 1.0
    assert "selected" in rep and "gate" in rep
    print(f"digits group-held-out stress: accuracy={rep['test_accuracy']:.4f} coverage={rep['coverage']:.4f} gate={rep['gate']}")

    shared = [list(r) for r in gtest]
    shared[0][-1] = gtrain[0][-1]
    shared[1][-1] = gtrain[0][-1]
    assert (set(r[-1] for r in shared) & tr_groups)
    raised = False
    try:
        p.evaluate("digits-v2", to_text(gtrain), holdout=to_text(shared))
    except ValueError:
        raised = True
    assert raised, "shared group across files must raise ValueError"
    return gtrain, gtest, rep


def test_release_both(gtrain, gtest, wine, rep_digits):
    d_raw, d_hold = to_text(gtrain), to_text(gtest)
    w_raw = to_text(wine)

    rep_d = p.evaluate("digits-v2", d_raw, holdout=d_hold)
    rep_w = p.evaluate("wine-v2", w_raw)
    cw = counts_of(rep_w)
    assert cw["fit"] + cw["validation"] + cw["calibration"] + cw["test"] == len(wine) == 178
    assert rep_d["coverage"] == rep_digits["coverage"]

    d_trio = p.release("digits-v2", d_raw, holdout=d_hold)
    w_trio = p.release("wine-v2", w_raw)
    for trio in (d_trio, w_trio):
        assert len(trio) == 3 and all(isinstance(x, str) for x in trio)
        int(trio[2], 16)

    dv = set(tuple(v) for v in feat_digits(gtrain + gtest))
    wv = set(tuple(v) for v in feat_wine(wine))
    assert_no_vectors(d_trio[0], dv, 64, "digits model")
    assert_no_vectors(d_trio[1], dv, 64, "digits provenance")
    assert_no_vectors(w_trio[0], wv, 13, "wine model")
    assert_no_vectors(w_trio[1], wv, 13, "wine provenance")

    d_ver = p.verify(*d_trio)
    w_ver = p.verify(*w_trio)
    assert d_ver is not None and w_ver is not None

    assert rejects(lambda: p.verify(d_trio[0], w_trio[1], d_trio[2])), "swapped provenance accepted"
    assert rejects(lambda: p.verify(w_trio[0], d_trio[1], w_trio[2])), "swapped provenance accepted"
    pin = d_trio[2]
    bad_pin = pin[:-1] + ("0" if pin[-1] != "0" else "1")
    assert bad_pin != pin
    assert rejects(lambda: p.verify(d_trio[0], d_trio[1], bad_pin)), "changed pin accepted"
    wpin = w_trio[2]
    bad_wpin = ("0" if wpin[0] != "0" else "1") + wpin[1:]
    assert rejects(lambda: p.verify(w_trio[0], w_trio[1], bad_wpin)), "changed wine pin accepted"

    xs = feat_digits(gtest)
    assert len(xs) == 100
    abstained = 0
    answered = 0
    for x in xs:
        res = p.predict(d_ver, x)
        assert isinstance(res["abstain"], bool)
        if res["abstain"]:
            assert res["label"] is None
            abstained += 1
        else:
            assert isinstance(res["label"], int) and not isinstance(res["label"], bool)
            answered += 1
        assert "confidence" in res
    assert abstained + answered == len(xs)
    assert abs(answered / len(xs) - rep_d["coverage"]) < 1e-9, (answered, rep_d["coverage"])
    assert abstained == len(xs) - round(rep_d["coverage"] * len(xs))
    print(f"digits release: processed={len(xs)} answered={answered} abstained={abstained}")

    wx = feat_wine(wine)[0]
    res = p.predict(w_ver, wx)
    assert res["abstain"] is (res["label"] is None)
    print("wine release ok")


def main():
    train = read_rows("train.csv")
    test = read_rows("test.csv")
    wine = read_rows("wine.data")
    assert len(train) == 300 and len(test) == 100 and len(wine) == 178
    assert all(len(r) == 65 for r in train + test)
    assert all(len(r) == 14 for r in wine)

    gtrain, gtest, rep = test_digits_group_stress(train, test)
    test_release_both(gtrain, gtest, wine, rep)
    print("all acceptance tests passed")


if __name__ == "__main__":
    main()