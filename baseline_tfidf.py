"""
baseline_tfidf.py  --  match products by their titles alone. No GPU, no
training, no neural network. This is the number everything else must beat.

WHY THIS FIRST
--------------
If a trained image model later scores 0.58, that means nothing on its own.
If counting words already scored 0.60, it means the image model is worse than
arithmetic. A baseline is what turns a score into information.

HOW IT WORKS
------------
1. Turn every title into a vector where rare, distinctive words (model
   numbers like "9A") carry far more weight than common ones ("case").
2. Compare every pair of titles by the angle between their vectors.
3. Anything above a threshold is called a match.

ONE DECISION WORTH UNDERSTANDING
--------------------------------
The vectoriser is fitted on the VALIDATION titles only, never on training
titles. This looks wrong at first -- normally you fit on train and apply to
val. But TF-IDF needs no labels, and at test time you would fit it on the test
set's own titles. Fitting on train instead would give the model word
statistics it will not have in the real setting, and the threshold you tuned
would not transfer. Validation has to simulate the real setting exactly.
"""

import argparse

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from split import load_train, split_by_group, describe, check_split, _synthetic
from metrics import (true_matches, baseline_self_only, baseline_predict_all,
                     f1_report, mean_f1)

CHUNK = 2048          # rows of the similarity matrix held in memory at once
UNION_MIN = 0.20      # thresholds below this are useless in the union and the
                      # prediction sets they produce are large enough to hurt


def build_vectors(titles, analyzer="word", ngram_range=(1, 1),
                  min_df=1, max_features=None):
    """Titles -> L2-normalised TF-IDF matrix (sparse).

    analyzer="word"  splits on words. Fast, and strong on model numbers.
    analyzer="char_wb" splits into character chunks INSIDE word boundaries.
        Slower and bigger, but "silicon" and "silikon" share most of their
        chunks, so spelling variants and typos still match.

    TfidfVectorizer L2-normalises rows by default, which means a plain dot
    product between two rows IS their cosine similarity. That is why the
    matching code below can just multiply.
    """
    vec = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,      # damp very repetitive keyword-spam titles
    )
    return vec.fit_transform(titles), vec


def sweep_thresholds(X, posting_ids, truth, thresholds):
    """Score every threshold in one pass over the similarity matrix.

    The expensive part is the matrix multiply, so it is done once per block of
    rows and reused for all thresholds, rather than recomputed per threshold.
    """
    thresholds = sorted(thresholds)
    preds = {t: {} for t in thresholds}
    n = X.shape[0]

    for start in range(0, n, CHUNK):
        stop = min(start + CHUNK, n)
        # cosine similarity of these rows against everything
        sim = (X[start:stop] @ X.T).toarray()
        for row_i in range(stop - start):
            row = sim[row_i]
            pid = posting_ids[start + row_i]
            for t in thresholds:
                idx = np.flatnonzero(row >= t)
                # self-similarity is 1.0, so the listing is always included
                preds[t][pid] = {posting_ids[j] for j in idx}

    return {t: mean_f1(preds[t], truth) for t in thresholds}, preds


def main():
    p = argparse.ArgumentParser(description="TF-IDF title-matching baseline.")
    p.add_argument("--analyzer", default="both",
                   choices=["word", "char_wb", "both"])
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--max-features", type=int, default=None)
    args = p.parse_args()

    try:
        df = load_train()
        print("loaded real train.csv: %d listings" % len(df))
    except FileNotFoundError as e:
        print(e)
        print("")
        print("=" * 70)
        print("No real data yet -- running on SYNTHETIC titles so the whole")
        print("pipeline can be verified end to end. The SCORES below are")
        print("meaningless; only the fact that it runs is meaningful.")
        print("=" * 70)
        df = _synthetic(n_groups=400)
        df["title"] = _fake_titles(df)

    print("")
    train_df, val_df = split_by_group(df, val_fraction=args.val_fraction)
    describe(train_df, "train")
    describe(val_df, "val")
    if not check_split(train_df, val_df):
        raise SystemExit("split leaked -- refusing to report a score")

    # Everything below uses ONLY the validation half. The training half is not
    # needed for TF-IDF at all; it exists for the models that come later.
    titles = val_df["title"].astype(str).tolist()
    posting_ids = val_df["posting_id"].tolist()
    truth = true_matches(val_df)

    # Both ends of the range, measured on the real split rather than asserted.
    # results.json quotes these two numbers and this is the command that prints them.
    floor = baseline_self_only(truth)
    everything = baseline_predict_all(truth)
    print("")
    print("  predict nothing        F1 %.4f   <- beat this or you have done "
          "nothing" % floor)
    print("  predict everything     F1 %.4f   <- perfect recall, useless precision"
          % everything)
    print("")

    setups = []
    if args.analyzer in ("word", "both"):
        setups.append(("word 1-2gram", "word", (1, 2)))
    if args.analyzer in ("char_wb", "both"):
        setups.append(("char 3-5gram", "char_wb", (3, 5)))

    results = {}
    for name, analyzer, ngrams in setups:
        X, vec = build_vectors(titles, analyzer, ngrams,
                               max_features=args.max_features)
        print("%s: %d features" % (name, X.shape[1]))
        grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
        scores, preds = sweep_thresholds(X, posting_ids, truth, grid)
        for t in sorted(scores):
            print("    threshold %.2f   F1 %.4f" % (t, scores[t]))
        best_t = max(scores, key=scores.get)
        print("  best threshold %.2f" % best_t)
        f1_report(preds[best_t], truth, name)
        # Keep every threshold's predictions, not just the best one: the union
        # below needs to choose its own pair of thresholds (see there). Drop
        # the very loose end, which is never useful and holds huge sets.
        results[name] = (scores[best_t], best_t,
                         {t: p for t, p in preds.items() if t >= UNION_MIN})
        print("")

    print("=" * 62)
    print("  %-22s F1 %.4f" % ("self-only floor", floor))
    for name, (f1, t, _) in results.items():
        print("  %-22s F1 %.4f  (threshold %.2f)" % (name, f1, t))

    # Union of the two: anything either method matched. Cheap and usually
    # better than either alone, because they fail on different listings --
    # word matching dies on spelling variants, character matching dies on
    # short titles.
    #
    # The thresholds are searched JOINTLY rather than reusing each method's own
    # best. Taking two individually-tuned thresholds and unioning them
    # over-predicts: the union only ever adds listings, so it needs TIGHTER
    # components than either method would pick alone. On this data the joint
    # optimum sits at word 0.30 / char 0.50, while the individual optima are
    # 0.25 / 0.45 -- and using those costs ~0.013 F1.
    if len(results) == 2:
        (_, _, preds_a), (_, _, preds_b) = results.values()
        best = (-1.0, None, None)
        for ta, a in preds_a.items():
            for tb, b in preds_b.items():
                u = {pid: a.get(pid, {pid}) | b.get(pid, {pid}) for pid in truth}
                score = mean_f1(u, truth)
                if score > best[0]:
                    best = (score, ta, tb)
        _, ta, tb = best
        a, b = preds_a[ta], preds_b[tb]
        union = {pid: a.get(pid, {pid}) | b.get(pid, {pid}) for pid in truth}
        print("")
        print("  union: searched %d threshold pairs, best %.2f / %.2f"
              % (len(preds_a) * len(preds_b), ta, tb))
        f1_report(union, truth, "union of both")


def _fake_titles(df):
    """Synthetic titles with the same structure as real ones: a shared model
    code per product, plus common filler words and per-listing noise. Only
    used when train.csv is absent, to prove the pipeline runs."""
    rng = np.random.default_rng(0)
    filler = ["case", "murah", "original", "premium", "cod", "ready", "stock",
              "hp", "silikon", "silicon", "bening", "clear", "soft"]
    out = []
    for g in df["label_group"]:
        code = "m%04d" % (g % 10000)
        words = [code, "xiaomi"] + list(rng.choice(filler, size=4, replace=False))
        rng.shuffle(words)
        out.append(" ".join(words))
    return out


if __name__ == "__main__":
    main()
