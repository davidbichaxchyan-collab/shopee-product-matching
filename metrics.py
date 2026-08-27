"""
metrics.py  --  the score. Nothing can be tuned without this.

THE METRIC
----------
For every listing you predict a SET of listings that are the same product.
That prediction is scored against the truth, and the scores are averaged over
listings -- so a product with 50 listings does not count 25x more than one
with 2.

For a single listing:

    precision = |predicted AND true| / |predicted|      "how much of what I said was right"
    recall    = |predicted AND true| / |true|           "how much of the truth did I find"
    F1        = 2 * precision * recall / (precision + recall)

which simplifies to the form actually used below:

    F1 = 2 * |predicted AND true| / (|predicted| + |true|)

TWO THINGS THAT SHAPE EVERY DECISION YOU WILL MAKE
--------------------------------------------------
1. A listing always matches ITSELF, and you always include it. So the
   intersection is never empty and the score never reaches zero. There is a
   free floor, and you need to know what it is before you can tell whether a
   number is good -- see baseline_self_only().

2. F1 punishes BOTH mistakes. Predict too much and precision falls; predict
   too little and recall falls. The whole task is finding the middle, which is
   why f1_report() prints precision and recall separately: F1 alone tells you
   that you are wrong, but not in which direction.
"""

from collections import defaultdict

import numpy as np


def true_matches(df):
    """posting_id -> set of every posting_id sharing its label_group.

    This is the answer key. Each set includes the listing itself.
    """
    by_group = defaultdict(list)
    for pid, group in zip(df["posting_id"], df["label_group"]):
        by_group[group].append(pid)
    return {pid: set(members)
            for members in by_group.values()
            for pid in members}


def f1_components(predictions, truth):
    """Per-listing precision, recall and F1.

    predictions : dict posting_id -> set of predicted posting_ids
    truth       : dict posting_id -> set of true posting_ids
    Returns three numpy arrays, aligned, one entry per listing in `truth`.
    """
    precisions, recalls, f1s = [], [], []
    for pid, true_set in truth.items():
        pred_set = predictions.get(pid) or {pid}
        hit = len(pred_set & true_set)
        precisions.append(hit / len(pred_set))
        recalls.append(hit / len(true_set))
        # 2*hit/(|pred|+|true|) is the same as the harmonic mean, without the
        # divide-by-zero case: both sets always contain the listing itself.
        f1s.append(2.0 * hit / (len(pred_set) + len(true_set)))
    return np.array(precisions), np.array(recalls), np.array(f1s)


def mean_f1(predictions, truth):
    """The competition score: mean per-listing F1."""
    return float(f1_components(predictions, truth)[2].mean())


# ----------------------------------------------------------------- baselines


def baseline_self_only(truth):
    """Score for predicting nothing except the listing itself.

    This is the free floor. It is high when most products have few listings
    and low when they have many, so it differs per dataset -- which is exactly
    why it has to be measured rather than assumed. Any real method must beat
    this or it is doing nothing.
    """
    return mean_f1({pid: {pid} for pid in truth}, truth)


def baseline_predict_all(truth):
    """Score for predicting that everything matches everything.

    Perfect recall, terrible precision. Included because it marks the other
    end of the range, and because seeing it makes clear why F1 and not recall
    is the metric.
    """
    everything = set(truth)
    return mean_f1({pid: everything for pid in truth}, truth)


def baseline_perfect(truth):
    """Sanity check. Must be exactly 1.0 or the scorer is wrong."""
    return mean_f1({pid: set(s) for pid, s in truth.items()}, truth)


def f1_report(predictions, truth, name="method"):
    """Print the score with enough context to act on it."""
    p, r, f = f1_components(predictions, truth)
    sizes = np.array([len(predictions.get(pid) or {pid}) for pid in truth])
    floor = baseline_self_only(truth)

    print("  %-22s F1 %.4f   precision %.3f   recall %.3f   "
          "avg predicted %.1f" % (name, f.mean(), p.mean(), r.mean(), sizes.mean()))
    if f.mean() < floor:
        print("      WARNING: below the self-only floor of %.4f -- this method "
              "is worse than predicting nothing" % floor)
    elif p.mean() < 0.5:
        print("      precision is low: the threshold is too loose, you are "
              "returning too many listings")
    elif r.mean() < 0.5:
        print("      recall is low: the threshold is too tight, you are "
              "missing real matches")
    return float(f.mean())


# --------------------------------------------------------------- self-tests


def _check(name, got, want, tol=1e-9):
    ok = abs(got - want) < tol
    print("   %-46s got %.4f  want %.4f   %s"
          % (name, got, want, "OK" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    import pandas as pd

    # Hand-built case so the arithmetic can be checked by hand.
    #   group 1: a, b        (2 listings)
    #   group 2: c, d, e     (3 listings)
    #   group 3: f           (1 listing, can only ever match itself)
    df = pd.DataFrame({
        "posting_id": ["a", "b", "c", "d", "e", "f"],
        "label_group": [1, 1, 2, 2, 2, 3],
    })
    truth = true_matches(df)
    print("truth sets:")
    for pid in df["posting_id"]:
        print("   %s -> %s" % (pid, sorted(truth[pid])))

    print("")
    print("self-tests:")
    ok = True

    ok &= _check("perfect predictions", baseline_perfect(truth), 1.0)

    # self-only: a,b -> 2*1/(1+2)=0.6667 each; c,d,e -> 2*1/(1+3)=0.5 each;
    # f -> 2*1/(1+1)=1.0.  mean = (0.6667*2 + 0.5*3 + 1.0)/6
    want_self = (2 * (2 / 3) + 3 * 0.5 + 1.0) / 6
    ok &= _check("self-only floor", baseline_self_only(truth), want_self)

    # predict-all: every listing predicts all 6.
    # a: 2*2/(6+2)=0.5   c: 2*3/(6+3)=0.6667   f: 2*1/(6+1)=0.2857
    want_all = (2 * (4 / 8) + 3 * (6 / 9) + (2 / 7)) / 6
    ok &= _check("predict-everything", baseline_predict_all(truth), want_all)

    # a partly-right method: 'a' also claims 'c' (wrong), everyone else is self
    partial = {pid: {pid} for pid in truth}
    partial["a"] = {"a", "c"}
    # a: hit=1, |pred|=2, |true|=2 -> 2*1/4 = 0.5  (was 0.6667)
    want_partial = (0.5 + (2 / 3) + 3 * 0.5 + 1.0) / 6
    ok &= _check("one wrong extra match on 'a'", mean_f1(partial, truth), want_partial)

    print("")
    print("report format:")
    f1_report({pid: {pid} for pid in truth}, truth, "self-only")
    f1_report({pid: set(truth) for pid in truth}, truth, "predict-everything")
    f1_report(truth, truth, "perfect")

    print("")
    print("ALL TESTS PASS" if ok else "TESTS FAILED - the scorer is wrong")
