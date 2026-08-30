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
import scipy.sparse as sp
import torch
from torch.utils.data import DataLoader

from split import load_train, split_by_group
from dataset import ShopeeImages
from metrics import baseline_self_only, true_matches
from model import load_encoder, get_device
from baseline_tfidf import build_vectors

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


def neighbours(sim_rows, thresholds):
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


def edge_warning(name, thresholds, grids):
    """Warn if a winning cut-off landed on the edge of its search grid.

    A best value at the end of a grid is not evidence of an optimum -- it only
    says the search stopped there, and the real best may lie further out. This
    is checked on every run rather than once, by hand, at the time.
    """
    hits = [("%.2f" % t, "%.2f..%.2f" % (g[0], g[-1]))
            for t, g in zip(thresholds, grids) if t in (g[0], g[-1])]
    if hits:
        print("    NOTE: %s has %d cut-off(s) on a grid edge: %s -- widen the grid"
              % (name, len(hits), ", ".join("%s in [%s]" % h for h in hits)))
    return not hits


# ------------------------------------------------------------- sparse scoring
# The set-based functions above are correct and readable but cost about a quarter
# of a second per combination, which is what forced the original grids to be
# narrow -- and a narrow grid is how a threshold ends up sitting on its edge,
# reported as an optimum it was never shown to be. The same arithmetic on sparse
# boolean matrices runs in milliseconds, so the grid can be as wide as needed.
#
#   row i of N = the listings i claims to match at this cut-off
#   row i of T = the listings i really matches
#   F1_i = 2 * |N_i AND T_i| / (|N_i| + |T_i|)
#
# --verify cross-checks this against the set version, which stays in the file.


def truth_matrix(groups):
    """Boolean matrix: T[i, j] = do i and j share a label_group."""
    n = len(groups)
    rows, cols = [], []
    by_group = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    for members in by_group.values():
        for i in members:
            rows.extend([i] * len(members))
            cols.extend(members)
    return sp.csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n))


def neighbour_matrix(sim_rows, thresholds, n):
    """{threshold: boolean csr_matrix of who each listing claims to match}."""
    idx = {t: [] for t in thresholds}
    ptr = {t: [0] for t in thresholds}
    for _, row in sim_rows:
        for t in thresholds:
            hit = np.flatnonzero(row >= t)
            idx[t].append(hit)
            ptr[t].append(ptr[t][-1] + len(hit))
    out = {}
    for t in thresholds:
        cols = np.concatenate(idx[t]) if idx[t] else np.zeros(0, dtype=np.int64)
        out[t] = sp.csr_matrix(
            (np.ones(len(cols), dtype=bool), cols, np.array(ptr[t])), shape=(n, n))
    return out


def score(N, T):
    """(F1, precision, recall, mean set size) for one boolean prediction matrix.

    Every row contains the listing itself -- its self-similarity is 1.0, above
    every cut-off -- so |N_i| is never 0 and neither divide can blow up.
    """
    pred = N.getnnz(axis=1).astype(np.float64)
    hit = N.multiply(T).getnnz(axis=1).astype(np.float64)
    true = T.getnnz(axis=1).astype(np.float64)
    return (float((2.0 * hit / (pred + true)).mean()),
            float((hit / pred).mean()),
            float((hit / true).mean()),
            float(pred.mean()))


def f1_of(N, T):
    return score(N, T)[0]



# --------------------------------------------------------------- the signals


@torch.no_grad()
def image_embeddings(ckpt_path, frame, device, batch=64):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
    ap.add_argument("--text-emb", default="e5_val_embeddings.npy",
                    help="fine-tuned e5 embeddings from Colab; skipped if absent")
    ap.add_argument("--text-pids", default="e5_val_pids.txt")
    ap.add_argument("--verify", action="store_true",
                    help="cross-check the sparse scorer against the set-based one")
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

    # ---- optional fourth signal: the fine-tuned e5 text embedder from Colab.
    # Its rows must line up with this split exactly, so the posting ids are checked
    # rather than assumed -- a silent misalignment would produce a plausible-looking
    # score that means nothing.
    Et = None
    if os.path.exists(args.text_emb):
        Et = np.load(args.text_emb).astype(np.float32)
        Et /= (np.linalg.norm(Et, axis=1, keepdims=True) + 1e-9)
        if Et.shape[0] != n:
            raise SystemExit("text embeddings have %d rows, this split has %d"
                             % (Et.shape[0], n))
        if os.path.exists(args.text_pids):
            saved = open(args.text_pids, encoding="utf-8").read().split()
            mine = val["posting_id"].tolist()
            if saved != mine:
                raise SystemExit("text embedding row order does not match this split "
                                 "-- re-export with the same split.py")
            print("  text embeddings: %s, posting ids verified\n" % (Et.shape,))
        else:
            print("  text embeddings: %s (no pid file -- order NOT verified)\n" % (Et.shape,))
    else:
        print("  (no %s -- running without the neural text signal)\n" % args.text_emb)

    # Wide enough that every winner below is bracketed on both sides. The first
    # pass used grids half this size; two of its winners sat on an edge, and both
    # moved once the fence was taken away -- the "image AND text" rule by +0.029
    # and the four-signal union by +0.009. A boundary optimum is not an optimum,
    # it just means the search stopped there. edge_warning() re-checks every run.
    #
    # SECOND WIDENING: the four-signal rule then put the two TF-IDF cut-offs on the
    # new top edge (0.70 and 0.80), so the word and char grids now run to 0.95. A
    # TF-IDF cut-off pinned near 1.0 inside a union is the search switching that
    # signal OFF -- it demands near-identical text, which e5 already catches. The
    # grids are extended far enough that this is a bracketed result rather than a
    # boundary artefact.
    GI = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    GW = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70,
          0.75, 0.80, 0.85, 0.90, 0.95]
    GC = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
          0.85, 0.90, 0.95]
    GT = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]

    T = truth_matrix(groups)
    Ni = neighbour_matrix(row_iter(lambda a, b: E[a:b] @ E.T, n), GI, n)
    Nw = neighbour_matrix(row_iter(lambda a, b: (Xw[a:b] @ Xw.T).toarray(), n), GW, n)
    Nc = neighbour_matrix(row_iter(lambda a, b: (Xc[a:b] @ Xc.T).toarray(), n), GC, n)
    Nt = (neighbour_matrix(row_iter(lambda a, b: Et[a:b] @ Et.T, n), GT, n)
          if Et is not None else None)

    # ------------------------------------------- the sparse scorer, cross-checked
    # Two implementations of one number is worth the ten seconds it costs: the
    # sparse path is what makes the wide grid affordable, and an error in it would
    # be invisible in every number below.
    if args.verify:
        print("VERIFY: sparse scorer vs the set-based one")
        checks = [("image 0.45", Ni[0.45], {i: set(Ni[0.45].indices[
            Ni[0.45].indptr[i]:Ni[0.45].indptr[i + 1]].tolist()) for i in range(n)}),
            ("word 0.30", Nw[0.30], {i: set(Nw[0.30].indices[
                Nw[0.30].indptr[i]:Nw[0.30].indptr[i + 1]].tolist()) for i in range(n)})]
        ok = True
        for label, M, as_sets in checks:
            a = f1_of(M, T)
            b = mean_f1_idx(as_sets, truth)
            ok &= abs(a - b) < 1e-12
            print("  %-12s sparse %.10f   sets %.10f   %s"
                  % (label, a, b, "OK" if abs(a - b) < 1e-12 else "MISMATCH"))
        union = Ni[0.45].maximum(Nw[0.30])
        a = f1_of(union, T)
        b = mean_f1_idx({i: set(Ni[0.45].indices[Ni[0.45].indptr[i]:Ni[0.45].indptr[i + 1]]
                                .tolist()) | set(Nw[0.30].indices[
                                    Nw[0.30].indptr[i]:Nw[0.30].indptr[i + 1]].tolist())
                         for i in range(n)}, truth)
        ok &= abs(a - b) < 1e-12
        print("  %-12s sparse %.10f   sets %.10f   %s"
              % ("their union", a, b, "OK" if abs(a - b) < 1e-12 else "MISMATCH"))
        if not ok:
            raise SystemExit("the two scorers disagree -- do not trust anything below")
        print()

    # ---------------------------------------------------- each signal alone
    print("EACH SIGNAL ON ITS OWN")
    singles = [("image", Ni, GI), ("text word", Nw, GW), ("text char", Nc, GC)]
    if Nt is not None:
        singles.append(("text e5", Nt, GT))
    solo_best = {}
    for label, N, grid in singles:
        best = max(((f1_of(N[t], T), t) for t in grid))
        solo_best[label] = best
        print("  %-12s F1 %.4f  (cut-off %.2f)" % (label, best[0], best[1]))
        edge_warning(label, (best[1],), (grid,))

    # ---------------------------------------------------- text only, jointly
    best_txt = max(((f1_of(Nw[tw].maximum(Nc[tc]), T), tw, tc)
                    for tw, tc in itertools.product(GW, GC)))
    print()
    print("  text word+char union   F1 %.4f  (%.2f / %.2f)" % best_txt)
    edge_warning("text word+char union", best_txt[1:], (GW, GC))

    # ---------------------------------------------------- fusion rules
    print()
    print("FUSION  (all thresholds searched jointly, %d combinations per rule)"
          % (len(GI) * len(GW) * len(GC)))
    results = {}

    def search3(combine):
        best = (-1.0, None, None)
        for ti, tw, tc in itertools.product(GI, GW, GC):
            M = combine(Ni[ti], Nw[tw], Nc[tc])
            f = f1_of(M, T)
            if f > best[0]:
                best = (f, (ti, tw, tc), M)
        return best

    results["union of all three"] = search3(
        lambda i, w, c: i.maximum(w).maximum(c))
    results["image OR (word AND char)"] = search3(
        lambda i, w, c: i.maximum(w.multiply(c)))
    results["image AND text"] = search3(
        lambda i, w, c: i.multiply(w.maximum(c)))

    print("  %-26s %-9s %-18s %-10s %-8s %-8s"
          % ("rule", "F1", "cut-offs (img/w/c)", "precision", "recall", "found"))
    for name, (f, th, M) in sorted(results.items(), key=lambda kv: -kv[1][0]):
        _, p, r, sz = score(M, T)
        print("  %-26s %-9.4f %-18s %-10.3f %-8.3f %-8.1f"
              % (name, f, "%.2f / %.2f / %.2f" % th, p, r, sz))
        edge_warning(name, th, (GI, GW, GC))

    # ---------------------------------------------------- with the e5 signal
    # Does the fine-tuned text model ADD anything on top of TF-IDF, or is it just
    # a better version of the same information? Two text signals that fail on the
    # same listings are worth no more than one.
    if Nt is not None:
        print()
        print("ADDING THE FINE-TUNED TEXT MODEL  (%d combinations)"
              % (len(GI) * len(GW) * len(GC) * len(GT)))
        best4 = (-1.0, None, None)
        for ti, tw, tc, tt in itertools.product(GI, GW, GC, GT):
            M = Ni[ti].maximum(Nw[tw]).maximum(Nc[tc]).maximum(Nt[tt])
            f = f1_of(M, T)
            if f > best4[0]:
                best4 = (f, (ti, tw, tc, tt), M)
        _, p, r, sz = score(best4[2], T)
        print("  image + word + char + e5   F1 %.4f  (%.2f / %.2f / %.2f / %.2f)"
              "  precision %.3f  recall %.3f  found %.1f"
              % ((best4[0],) + best4[1] + (p, r, sz)))
        edge_warning("image+word+char+e5", best4[1], (GI, GW, GC, GT))

        best_ie = (-1.0, None, None)
        for ti, tt in itertools.product(GI, GT):
            M = Ni[ti].maximum(Nt[tt])
            f = f1_of(M, T)
            if f > best_ie[0]:
                best_ie = (f, (ti, tt), M)
        _, p, r, sz = score(best_ie[2], T)
        print("  image + e5 only            F1 %.4f  (%.2f / %.2f)"
              "              precision %.3f  recall %.3f  found %.1f"
              % ((best_ie[0],) + best_ie[1] + (p, r, sz)))
        edge_warning("image+e5", best_ie[1], (GI, GT))

        results["union of all four"] = best4
        results["image + e5 only"] = best_ie
        gain = best4[0] - best_ie[0]
        print()
        print("  keeping TF-IDF alongside the fine-tuned text model is worth %+.4f"
              % gain)
        print("  %s" % ("it still adds matches e5 does not find"
                        if gain > 0.003 else
                        "nothing measurable -- e5 has absorbed what TF-IDF contributed, "
                        "so the simpler two-model system is the one to ship"))

    # ------------------------------------------- the trap, measured again
    # Each signal's own best cut-off, naively unioned -- the tempting shortcut.
    solo = {k: solo_best[v][1] for k, v in
            [("i", "image"), ("w", "text word"), ("c", "text char")]}
    naive = Ni[solo["i"]].maximum(Nw[solo["w"]]).maximum(Nc[solo["c"]])
    f_naive = f1_of(naive, T)
    f_joint, th_joint, _ = results["union of all three"]
    print()
    print("TUNED SEPARATELY vs TUNED TOGETHER")
    print("  each signal's own best  %.2f / %.2f / %.2f  ->  F1 %.4f"
          % (solo["i"], solo["w"], solo["c"], f_naive))
    print("  searched jointly        %.2f / %.2f / %.2f  ->  F1 %.4f"
          % (th_joint[0], th_joint[1], th_joint[2], f_joint))
    print("  tuning the parts in isolation costs %.4f F1" % (f_joint - f_naive))
    print("  (every cut-off is TIGHTER in the union: it only ever ADDS matches)")

    # The gain has to be measured against the STRONGEST single signal, not against
    # the image model. Once e5 was fine-tuned it became the best single signal on
    # its own, so quoting the fusion against the image score overstates what fusing
    # actually bought -- by more than the fusion gain itself.
    top = max(results.items(), key=lambda kv: kv[1][0])
    candidates = {"image": solo_best["image"][0],
                  "text (word+char union)": best_txt[0]}
    if "text e5" in solo_best:
        candidates["text (fine-tuned e5)"] = solo_best["text e5"][0]
    best_single_name = max(candidates, key=candidates.get)
    best_single = candidates[best_single_name]

    print()
    print("=" * 70)
    for label, value in sorted(candidates.items(), key=lambda kv: -kv[1]):
        print("  %-24s %.4f%s"
              % (label, value,
                 "   <-- best single signal" if label == best_single_name else ""))
    print("  %-24s %.4f   (%s)" % ("BEST FUSION", top[1][0], top[0]))
    print("  gain over the best single signal: %+.4f" % (top[1][0] - best_single))
    if "text e5" in solo_best:
        print("  (against the image model alone it is %+.4f -- the bigger number,"
              % (top[1][0] - candidates["image"]))
        print("   and the wrong one to quote once a single signal beats the image)")
    print("=" * 70)


if __name__ == "__main__":
    main()
