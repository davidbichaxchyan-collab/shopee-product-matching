"""
scale_test.py  --  does the score survive a bigger catalogue?

    python scale_test.py --ckpt C:\\ml\\shopee-runs\\effb0_224_ep13.pt
    python scale_test.py --ckpt ... --text-ckpt e5_arcface.pt    # the FINAL system

WHY THIS MATTERS
----------------
evaluate.py searches 6,863 validation listings. The real competition test set is
roughly ten times that. Every extra listing in the catalogue is another chance to
score above the threshold by accident, so precision falls as the catalogue grows --
which means a score measured on a small catalogue is optimistic.

The training half contains 27,387 listings of products that appear NOWHERE in
validation. So every match to one of them is a false positive by construction, and
they make perfect distractors. Scoring stays on the same 6,863 validation listings
throughout; only the pool they are allowed to retrieve from grows.

If the score barely moves, it generalises. If it collapses, the reported number was
an artefact of a small search space -- worth knowing before quoting it to anyone.

TWO COLUMNS, AND THE SECOND ONE IS THE HONEST ONE
-------------------------------------------------
`best F1` re-tunes the cut-off for every catalogue size. That flatters the result:
it assumes you get to look at the answers again each time the catalogue grows.

`held F1` keeps the cut-off fixed at whatever was best on the SMALL catalogue --
which is the only thing you could actually do, because a real growing catalogue
does not come with labels to re-tune against. The gap between the two columns is
the cost of not being able to re-tune, and it is the number to quote.
"""

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from split import load_train, split_by_group
from dataset import ShopeeImages
from metrics import true_matches, f1_components
from model import load_encoder, get_device

GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

# For the fused rule. Both grids run past every winner so nothing sits on an edge.
GI = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
GT = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

CHUNK = 512


@torch.no_grad()
def embed(encoder, frame, device, size, batch=64, label=""):
    encoder.eval()
    loader = DataLoader(ShopeeImages(frame, None, train=False, size=size),
                        batch_size=batch, shuffle=False, num_workers=0)
    out, at = None, 0
    for images, _ in loader:
        v = encoder(images.to(device)).cpu().numpy().astype(np.float32)
        if out is None:
            out = np.zeros((len(frame), v.shape[1]), dtype=np.float32)
        out[at:at + len(v)] = v
        at += len(v)
        if at % 6400 == 0:
            print("    %s %d/%d" % (label, at, len(frame)))
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def truth_mask(groups):
    """Dense boolean: does validation row i really match validation row j.

    Only validation columns are needed -- every distractor is a false positive by
    construction, so it can never be a true match for anything being scored.
    """
    g = np.asarray(groups)
    return g[:, None] == g[None, :]


def sweep(E_val, E_pool, Et_val, Et_pool, tmask, grid, gi=None, gt=None):
    """Score every cut-off (and every fused pair) in one pass over the similarities.

    Returns {cut-off: (f1, precision, recall)} for the photo alone, and the same
    keyed by (photo, title) for the fused rule when a title model was given.
    """
    n_val = len(E_val)
    E_all = np.vstack([E_val, E_pool]) if len(E_pool) else E_val
    Et_all = (np.vstack([Et_val, Et_pool]) if Et_val is not None and len(Et_pool)
              else Et_val)

    keys = list(grid) + ([(i, t) for i in gi for t in gt] if Et_all is not None else [])
    hit = {k: np.zeros(n_val) for k in keys}
    pred = {k: np.zeros(n_val) for k in keys}

    for a in range(0, n_val, CHUNK):
        b = min(a + CHUNK, n_val)
        si = E_val[a:b] @ E_all.T
        st = Et_val[a:b] @ Et_all.T if Et_all is not None else None
        tm = tmask[a:b]

        img_hits = {t: si >= t for t in (set(grid) | set(gi or []))}
        txt_hits = {t: st >= t for t in (gt or [])} if st is not None else {}

        for t in grid:
            m = img_hits[t]
            pred[t][a:b] = m.sum(1)
            hit[t][a:b] = (m[:, :n_val] & tm).sum(1)

        if st is not None:
            for i in gi:
                for t in gt:
                    m = img_hits[i] | txt_hits[t]
                    pred[(i, t)][a:b] = m.sum(1)
                    hit[(i, t)][a:b] = (m[:, :n_val] & tm).sum(1)

    true = tmask.sum(1).astype(np.float64)
    out = {}
    for k in keys:
        f1 = 2.0 * hit[k] / (pred[k] + true)
        out[k] = (float(f1.mean()), float((hit[k] / pred[k]).mean()),
                  float((hit[k] / true).mean()))
    return out


def best_of(scores, keys):
    k = max(keys, key=lambda k: scores[k][0])
    return k, scores[k]


def fmt(t):
    return "%.2f" % t if not isinstance(t, tuple) else "%.2f/%.2f" % t


def main():
    ap = argparse.ArgumentParser(
        description="Does the score survive a larger search space?")
    ap.add_argument("--ckpt", default=r"C:\ml\shopee-runs\effb0_224_ep13.pt")
    ap.add_argument("--text-ckpt", default=None,
                    help="also scale-test the FINAL fused system (photo OR title)")
    ap.add_argument("--fixed-threshold", type=float, default=None,
                    help="hold the photo cut-off here instead of at the small-"
                         "catalogue best")
    args = ap.parse_args()

    device = get_device()
    df = load_train()
    train_df, val_df = split_by_group(df, val_fraction=0.2)
    val_pids = val_df["posting_id"].tolist()
    truth = true_matches(val_df)
    tmask = truth_mask(val_df["label_group"].to_numpy())

    # The array arithmetic below has to agree with metrics.py, which is the file
    # every other score in this project comes from. Checked, not assumed.
    ref = f1_components({p: {p} for p in val_pids}, truth)[2].mean()
    mine = (2.0 * np.ones(len(val_pids)) / (1.0 + tmask.sum(1))).mean()
    assert abs(ref - mine) < 1e-12, "scorer disagrees with metrics.py"
    print("scorer agrees with metrics.py (self-only floor %.4f)\n" % ref)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    enc = load_encoder(ck, device)
    size = ck["img_size"]

    print("embedding %d validation photos..." % len(val_df))
    E_val = embed(enc, val_df, device, size, label="val")
    print("embedding %d distractor photos (this takes a few minutes)..." % len(train_df))
    E_pool = embed(enc, train_df, device, size, label="pool")

    Et_val = Et_pool = None
    if args.text_ckpt:
        from model import load_text_encoder, encode_titles
        enc_t, tok, cfg = load_text_encoder(args.text_ckpt, device)
        print("\ntitle model: epoch %s, val F1 %s" % (cfg["epoch"], cfg["val_f1"]))
        print("embedding %d + %d titles..." % (len(val_df), len(train_df)))
        Et_val = encode_titles(enc_t, tok, val_df["title"].astype(str).tolist(),
                               cfg, device)
        Et_pool = encode_titles(enc_t, tok, train_df["title"].astype(str).tolist(),
                                cfg, device)

    sizes = [0, 3000, 7000, 13000, 20000, len(train_df)]
    rows = []
    held_img = args.fixed_threshold
    held_fused = None

    print("\n%-12s %-10s %-9s %-9s %-9s %-9s %-9s"
          % ("catalogue", "distract.", "best F1", "cut-off", "precision", "recall",
             "held F1"))
    print("-" * 74)

    for n in sizes:
        scores = sweep(E_val, E_pool[:n], Et_val,
                       Et_pool[:n] if Et_pool is not None else None,
                       tmask, GRID, GI if Et_val is not None else None,
                       GT if Et_val is not None else None)

        t_best, (f1, p, r) = best_of(scores, GRID)
        if held_img is None:
            held_img = t_best              # fixed at the SMALL-catalogue optimum
        held = scores[held_img][0]
        total = len(val_pids) + n
        print("%-12s %-10d %-9.4f %-9.2f %-9.3f %-9.3f %-9.4f"
              % ("{:,}".format(total), n, f1, t_best, p, r, held))
        row = {"total": total, "n": n, "f1": f1, "t": t_best, "p": p, "r": r,
               "held": held}

        if Et_val is not None:
            pairs = [(i, t) for i in GI for t in GT]
            k_best, (ff, fp, fr) = best_of(scores, pairs)
            if held_fused is None:
                held_fused = k_best
            row["fused"] = {"f1": ff, "thresholds": k_best, "precision": fp,
                            "recall": fr, "held": scores[held_fused][0]}
            edge = [x for x, g in zip(k_best, (GI, GT)) if x in (g[0], g[-1])]
            print("%-12s %-10s %-9.4f %-9s %-9.3f %-9.3f %-9.4f  <- fused%s"
                  % ("", "", ff, fmt(k_best), fp, fr, scores[held_fused][0],
                     "  (EDGE: widen the grid)" if edge else ""))
        rows.append(row)

    first, last = rows[0], rows[-1]
    print("\n  PHOTO ONLY")
    print("    %s -> %s listings" % ("{:,}".format(first["total"]),
                                     "{:,}".format(last["total"])))
    print("    re-tuning each time : %.4f -> %.4f  (%.4f, %.1f%% relative)"
          % (first["f1"], last["f1"], first["f1"] - last["f1"],
             100.0 * (first["f1"] - last["f1"]) / first["f1"]))
    print("    cut-off held at %.2f : %.4f -> %.4f  (%.4f, %.1f%% relative)"
          % (held_img, first["held"], last["held"], first["held"] - last["held"],
             100.0 * (first["held"] - last["held"]) / first["held"]))
    print("    not being able to re-tune costs %.4f at full size"
          % (last["f1"] - last["held"]))

    if "fused" in first:
        print("\n  FINAL SYSTEM (photo OR title)")
        print("    re-tuning each time : %.4f -> %.4f  (%.4f, %.1f%% relative)"
              % (first["fused"]["f1"], last["fused"]["f1"],
                 first["fused"]["f1"] - last["fused"]["f1"],
                 100.0 * (first["fused"]["f1"] - last["fused"]["f1"])
                 / first["fused"]["f1"]))
        print("    cut-offs held at %s : %.4f -> %.4f  (%.4f, %.1f%% relative)"
              % (fmt(held_fused), first["fused"]["held"], last["fused"]["held"],
                 first["fused"]["held"] - last["fused"]["held"],
                 100.0 * (first["fused"]["held"] - last["fused"]["held"])
                 / first["fused"]["held"]))
        print("\n  The fused system loses %.4f where the photo model alone loses %.4f."
              % (first["fused"]["held"] - last["fused"]["held"],
                 first["held"] - last["held"]))


if __name__ == "__main__":
    main()
