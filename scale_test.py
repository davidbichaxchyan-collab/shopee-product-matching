"""
scale_test.py  --  does the score survive a bigger catalogue?

    python scale_test.py --ckpt C:\\ml\\shopee-runs\\effb0_224_ep13.pt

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
"""

import argparse
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from split import load_train, split_by_group
from dataset import ShopeeImages
from metrics import true_matches, f1_components
from model import load_encoder, get_device

GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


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


def score_against(E_val, val_pids, truth, E_pool, pool_pids, grid=GRID):
    """Score the val listings, letting them retrieve from val + pool."""
    E_all = np.vstack([E_val, E_pool]) if len(E_pool) else E_val
    all_pids = list(val_pids) + list(pool_pids)
    preds = {t: {} for t in grid}
    for s in range(0, len(val_pids), 512):
        e = min(s + 512, len(val_pids))
        sim = E_val[s:e] @ E_all.T
        for k in range(e - s):
            row = sim[k]
            for t in grid:
                preds[t][val_pids[s + k]] = {all_pids[j] for j in np.flatnonzero(row >= t)}
    best = (-1.0, None, None, None)
    for t in grid:
        p, r, f = f1_components(preds[t], truth)
        if f.mean() > best[0]:
            best = (float(f.mean()), t, float(p.mean()), float(r.mean()))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"C:\ml\shopee-runs\effb0_224_ep13.pt")
    ap.add_argument("--fixed-threshold", type=float, default=0.40)
    args = ap.parse_args()

    device = get_device()
    df = load_train()
    train_df, val_df = split_by_group(df, val_fraction=0.2)
    val_pids = val_df["posting_id"].tolist()
    truth = true_matches(val_df)

    ck = torch.load(args.ckpt, map_location="cpu")
    enc = load_encoder(ck, device)
    size = ck["img_size"]

    print("embedding %d validation listings..." % len(val_df))
    E_val = embed(enc, val_df, device, size, label="val")
    print("embedding %d distractor listings (this takes a few minutes)..." % len(train_df))
    E_pool = embed(enc, train_df, device, size, label="pool")
    pool_pids = train_df["posting_id"].tolist()

    print("\n%-12s %-10s %-9s %-9s %-9s %-9s" %
          ("catalogue", "distract.", "best F1", "cut-off", "precision", "recall"))
    print("-" * 62)
    rows = []
    for n in [0, 3000, 7000, 13000, 20000, len(train_df)]:
        best = score_against(E_val, val_pids, truth, E_pool[:n], pool_pids[:n])
        total = len(val_pids) + n
        print("%-12s %-10d %-9.4f %-9.2f %-9.3f %-9.3f"
              % ("{:,}".format(total), n, best[0], best[1], best[2], best[3]))
        rows.append((total, best[0]))

    drop = rows[0][1] - rows[-1][1]
    print("\n  %s listings -> %s listings costs %.4f F1 (%.1f%% relative)"
          % ("{:,}".format(rows[0][0]), "{:,}".format(rows[-1][0]), drop,
             100.0 * drop / rows[0][1]))


if __name__ == "__main__":
    main()
