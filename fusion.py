"""
fusion.py  --  combine the photo model with the title signal.

    python fusion.py --ckpt C:\\ml\\shopee-runs\\effb0_224_ep13.pt

WHY BOTHER
----------
The two signals fail on different listings, and that is the whole point:

  the photo model misses  "Nota live 100K"  vs  "NOTA LIVE 100k"
                          (a floor stacked with bundled shirts, vs a branded banner)
  ...and those titles are nearly identical, so TF-IDF gets them for free.

  TF-IDF misses sellers who write completely different words for the same item
  ...and those often share a photo.

Combining two signals that fail on the same things gains nothing. Combining two that
fail on different things is where the score is.

THE TRAP, ALREADY PAID FOR ONCE
-------------------------------
baseline_tfidf.py showed that tuning each part on its own and then combining them is
WORSE than tuning the combination. Individually the best word/char cut-offs are
0.25/0.45; inside the union the best pair is 0.30/0.50, and using the individual
optima costs 0.013 F1. A union only ever ADDS matches, so its parts must be tighter
than they would be alone.

So every threshold here is searched JOINTLY. Nothing is tuned in isolation.
"""

import argparse
import itertools
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from split import load_train, split_by_group
from dataset import ShopeeImages
from metrics import baseline_self_only, true_matches
from model import load_encoder, get_device
from baseline_tfidf import build_vectors

TFIDF_REF = 0.7771
IMAGE_REF = 0.7870


# --------------------------------------------------------------- fast scoring
# Predictions are kept as index sets rather than posting-id strings: the joint
# search evaluates hundreds of combinations and string hashing dominates otherwise.


def truth_indices(groups):
    """i -> set of row indices sharing i's label_group (including i)."""
    by_group = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    return {i: set(members) for members in by_group.values() for i in members}


def mean_f1_idx(preds, truth):
    total = 0.0
    for i, true_set in truth.items():
        p = preds.get(i) or {i}
        hit = len(p & true_set)
        total += 2.0 * hit / (len(p) + len(true_set))
    return total / len(truth)


def pr_idx(preds, truth):
    ps, rs, sizes = [], [], []
    for i, true_set in truth.items():
        p = preds.get(i) or {i}
        hit = len(p & true_set)
        ps.append(hit / len(p))
        rs.append(hit / len(true_set))
        sizes.append(len(p))
    return float(np.mean(ps)), float(np.mean(rs)), float(np.mean(sizes))


def neighbours(sim_rows, thresholds, n):
    """{threshold: {i: set(indices)}} from a row-generator, in one pass."""
    out = {t: {} for t in thresholds}
    for i, row in sim_rows:
        for t in thresholds:
            out[t][i] = set(np.flatnonzero(row >= t).tolist())
    return out


def row_iter(mat_fn, n, chunk=1024):
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        block = mat_fn(s, e)
        for k in range(e - s):
            yield s + k, block[k]


# --------------------------------------------------------------- the signals


@torch.no_grad()
def image_embeddings(ckpt_path, frame, device, batch=64):
    ck = torch.load(ckpt_path, map_location="cpu")
    enc = load_encoder(ck, device)
    enc.eval()
    loader = DataLoader(ShopeeImages(frame, None, train=False, size=ck["img_size"]),
                        batch_size=batch, shuffle=False, num_workers=0)
    out, at = None, 0
    for images, _ in loader:
        v = enc(images.to(device)).cpu().numpy().astype(np.float32)
        if out is None:
            out = np.zeros((len(frame), v.shape[1]), dtype=np.float32)
        out[at:at + len(v)] = v
        at += len(v)
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"C:\ml\shopee-runs\effb0_224_ep13.pt")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    args = ap.parse_args()

    device = get_device()
    df = load_train()
    _, val = split_by_group(df, val_fraction=args.val_fraction)
    n = len(val)
    titles = val["title"].astype(str).tolist()
    groups = val["label_group"].to_numpy()
    truth = truth_indices(groups)
    floor = baseline_self_only(true_matches(val))
    print("validation: %d listings, %d products | floor %.4f\n"
          % (n, val["label_group"].nunique(), floor))

    t0 = time.time()
    print("building the three signals...")
    E = image_embeddings(args.ckpt, val, device)
    Xw, _ = build_vectors(titles, "word", (1, 2))
    Xc, _ = build_vectors(titles, "char_wb", (3, 5))
    print("  done in %.0fs\n" % (time.time() - t0))

    GI = [0.35, 0.40, 0.45, 0.50, 0.55]
    GW = [0.25, 0.30, 0.35, 0.40]
    GC = [0.40, 0.45, 0.50, 0.55]

    Ni = neighbours(row_iter(lambda s, e: E[s:e] @ E.T, n), GI, n)
    Nw = neighbours(row_iter(lambda s, e: (Xw[s:e] @ Xw.T).toarray(), n), GW, n)
    Nc = neighbours(row_iter(lambda s, e: (Xc[s:e] @ Xc.T).toarray(), n), GC, n)

    # ---------------------------------------------------- each signal alone
    print("EACH SIGNAL ON ITS OWN")
    for label, N, grid in [("image", Ni, GI), ("text word", Nw, GW), ("text char", Nc, GC)]:
        best = max(((mean_f1_idx(N[t], truth), t) for t in grid))
        print("  %-12s F1 %.4f  (cut-off %.2f)" % (label, best[0], best[1]))

    # ---------------------------------------------------- text only, jointly
    best_txt = (-1, None, None)
    for tw, tc in itertools.product(GW, GC):
        u = {i: Nw[tw][i] | Nc[tc][i] for i in range(n)}
        f = mean_f1_idx(u, truth)
        if f > best_txt[0]:
            best_txt = (f, tw, tc)
    print("\n  text word+char union   F1 %.4f  (%.2f / %.2f)" % best_txt)

    # ---------------------------------------------------- fusion rules
    print("\nFUSION  (all thresholds searched jointly, %d combinations)"
          % (len(GI) * len(GW) * len(GC)))
    results = {}

    best = (-1, None)
    for ti, tw, tc in itertools.product(GI, GW, GC):
        u = {i: Ni[ti][i] | Nw[tw][i] | Nc[tc][i] for i in range(n)}
        f = mean_f1_idx(u, truth)
        if f > best[0]:
            best = (f, (ti, tw, tc), u)
    results["union of all three"] = best

    best = (-1, None)
    for ti, tw, tc in itertools.product(GI, GW, GC):
        u = {i: Ni[ti][i] | (Nw[tw][i] & Nc[tc][i]) for i in range(n)}
        f = mean_f1_idx(u, truth)
        if f > best[0]:
            best = (f, (ti, tw, tc), u)
    results["image OR (word AND char)"] = best

    best = (-1, None)
    for ti, tw, tc in itertools.product(GI, GW, GC):
        txt = {i: Nw[tw][i] | Nc[tc][i] for i in range(n)}
        u = {i: Ni[ti][i] & txt[i] for i in range(n)}
        f = mean_f1_idx(u, truth)
        if f > best[0]:
            best = (f, (ti, tw, tc), u)
    results["image AND text"] = best

    print("  %-26s %-9s %-18s %-10s %-8s %-8s"
          % ("rule", "F1", "cut-offs (img/w/c)", "precision", "recall", "found"))
    for name, (f, th, preds) in sorted(results.items(), key=lambda kv: -kv[1][0]):
        p, r, sz = pr_idx(preds, truth)
        print("  %-26s %-9.4f %-18s %-10.3f %-8.3f %-8.1f"
              % (name, f, "%.2f / %.2f / %.2f" % th, p, r, sz))

    # ------------------------------------------- the trap, measured again
    # Each signal's own best cut-off, naively unioned -- the tempting shortcut.
    solo = {}
    for label, N, grid in [("i", Ni, GI), ("w", Nw, GW), ("c", Nc, GC)]:
        solo[label] = max(((mean_f1_idx(N[t], truth), t) for t in grid))[1]
    naive = {i: Ni[solo["i"]][i] | Nw[solo["w"]][i] | Nc[solo["c"]][i] for i in range(n)}
    f_naive = mean_f1_idx(naive, truth)
    f_joint, th_joint, _ = results["union of all three"]
    print("\nTUNED SEPARATELY vs TUNED TOGETHER")
    print("  each signal's own best  %.2f / %.2f / %.2f  ->  F1 %.4f"
          % (solo["i"], solo["w"], solo["c"], f_naive))
    print("  searched jointly        %.2f / %.2f / %.2f  ->  F1 %.4f"
          % (th_joint[0], th_joint[1], th_joint[2], f_joint))
    print("  tuning the parts in isolation costs %.4f F1" % (f_joint - f_naive))
    print("  (every cut-off is TIGHTER in the union: it only ever ADDS matches)")

    top = max(results.items(), key=lambda kv: kv[1][0])
    print("\n" + "=" * 70)
    print("  image alone   %.4f" % IMAGE_REF)
    print("  text alone    %.4f" % best_txt[0])
    print("  BEST FUSION   %.4f   (%s)" % (top[1][0], top[0]))
    print("  gain over the better single signal: %+.4f"
          % (top[1][0] - max(IMAGE_REF, best_txt[0])))
    print("=" * 70)


if __name__ == "__main__":
    main()
