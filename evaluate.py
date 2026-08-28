"""
evaluate.py  --  score a saved encoder on the held-out half.

    python evaluate.py --ckpt C:\\ml\\shopee-runs\\efficientnet_b0_224_ep15.pt
    python evaluate.py --all                 # every checkpoint, to find the plateau

THIS IS THE ONLY NUMBER THAT MEANS ANYTHING. Training loss and training accuracy
describe how well the model handles photos it has already seen. This describes
products it has never seen, which is what the competition actually asks.

WHAT IT PRINTS
--------------
alikeness  how similar every photo looks to every other photo. Above ~0.9 means the
           embedding has collapsed and the model is calling everything a match; the
           score will be near zero no matter what threshold you pick.

then, per threshold:
    precision  when it claims two listings match, how often that is true
    recall     of the real matches, how many it found
    F1         the competition score

Precision rises and recall falls as the threshold goes up. The best F1 is somewhere
in the middle, and where it lands tells you which mistake the model is making.
"""

import argparse
import glob
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from split import load_train, split_by_group
from dataset import ShopeeImages
from metrics import true_matches, f1_components, baseline_self_only
from model import load_encoder, get_device

TFIDF_REF = 0.7771          # baseline_tfidf.py, same split
GRID = [0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]


@torch.no_grad()
def embed(encoder, frame, device, size, batch=64):
    """Every listing in `frame` -> one L2-normalised row."""
    encoder.eval()
    loader = DataLoader(ShopeeImages(frame, None, train=False, size=size),
                        batch_size=batch, shuffle=False, num_workers=0)
    out, at, t0 = None, 0, time.time()
    for images, _ in loader:
        v = encoder(images.to(device)).cpu().numpy().astype(np.float32)
        if out is None:
            out = np.zeros((len(frame), v.shape[1]), dtype=np.float32)
        out[at:at + len(v)] = v
        at += len(v)
    out /= (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
    print("  embedded %d photos in %.0fs" % (len(frame), time.time() - t0))
    return out


def alikeness(E):
    """Mean cosine between every pair. Near 1.0 means the model sees no differences."""
    S = E @ E.T
    return float((S.sum() - np.trace(S)) / (len(S) ** 2 - len(S)))


def sweep(E, pids, truth, grid=GRID):
    """Predictions at every threshold, scored. Returns rows and the best threshold."""
    preds = {t: {} for t in grid}
    for start in range(0, len(pids), 1024):
        stop = min(start + 1024, len(pids))
        sim = E[start:stop] @ E.T
        for k in range(stop - start):
            row = sim[k]
            for t in grid:
                preds[t][pids[start + k]] = {pids[j] for j in np.flatnonzero(row >= t)}

    rows = []
    for t in grid:
        p, r, f = f1_components(preds[t], truth)
        n = float(np.mean([len(preds[t][pid]) for pid in truth]))
        rows.append((t, float(f.mean()), float(p.mean()), float(r.mean()), n))
    best = max(rows, key=lambda z: z[1])
    return rows, best, preds


def report(rows, best, floor, name):
    print("  %-9s %-8s %-10s %-8s %-11s" % ("cut-off", "F1", "precision", "recall", "avg found"))
    for t, f, p, r, n in rows:
        print("  %-9.2f %-8.4f %-10.3f %-8.3f %-11.1f%s"
              % (t, f, p, r, n, "  <-- best" if t == best[0] else ""))
    verdict = ("BEATS the TF-IDF baseline" if best[1] > TFIDF_REF else
               "above the do-nothing floor" if best[1] > floor else
               "WORSE THAN PREDICTING NOTHING")
    print("\n  %s:  F1 %.4f at cut-off %.2f" % (name, best[1], best[0]))
    print("  floor %.4f | TF-IDF %.4f | this %.4f  ->  %s"
          % (floor, TFIDF_REF, best[1], verdict))


def main():
    p = argparse.ArgumentParser(description="Score a saved encoder on held-out products.")
    p.add_argument("--ckpt", default=None, help="path to a .pt; default = newest")
    p.add_argument("--all", action="store_true", help="score every checkpoint in --dir")
    p.add_argument("--dir", default=r"C:\ml\shopee-runs")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--val-fraction", type=float, default=0.2)
    args = p.parse_args()

    device = get_device()
    df = load_train()
    _, val_df = split_by_group(df, val_fraction=args.val_fraction)
    pids = val_df["posting_id"].tolist()
    truth = true_matches(val_df)
    floor = baseline_self_only(truth)
    print("validation: %d listings, %d products | floor F1 %.4f\n"
          % (len(val_df), val_df["label_group"].nunique(), floor))

    found = sorted(glob.glob(os.path.join(args.dir, "*.pt")))
    if args.all:
        targets = found
    elif args.ckpt:
        targets = [args.ckpt]
    elif found:
        targets = [max(found, key=os.path.getmtime)]
    else:
        raise SystemExit("no checkpoints in %s -- run train.py first" % args.dir)

    summary = []
    for path in targets:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        encoder = load_encoder(ck, device)

        name = os.path.basename(path)
        print("=" * 66)
        print("%s   (%s, %dpx, after %d epochs)"
              % (name, encoder.backbone_name, ck["img_size"], ck["epoch"]))
        print("=" * 66)

        E = embed(encoder, val_df, device, ck["img_size"], args.batch)
        a = alikeness(E)
        print("  alikeness %.3f  %s\n"
              % (a, "<-- COLLAPSED, the model sees no differences" if a > 0.9 else ""))

        rows, best, _ = sweep(E, pids, truth)
        if len(targets) == 1:
            report(rows, best, floor, name)
        else:
            print("  best F1 %.4f at cut-off %.2f\n" % (best[1], best[0]))
        summary.append((name, a, best[1], best[0]))

    if len(summary) > 1:
        print("\n" + "=" * 66)
        print("%-34s %-11s %-9s %-8s" % ("checkpoint", "alikeness", "F1", "cut-off"))
        for name, a, f1, t in summary:
            print("%-34s %-11.3f %-9.4f %-8.2f" % (name, a, f1, t))
        print("\nfloor %.4f | TF-IDF %.4f" % (floor, TFIDF_REF))


if __name__ == "__main__":
    main()
