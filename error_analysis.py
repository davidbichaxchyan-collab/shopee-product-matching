"""
error_analysis.py  --  find the cases the model got WRONG, and show them.

    python error_analysis.py --ckpt C:\\ml\\shopee-runs\\v3_ep20.pt

WHY THIS FILE EXISTS
--------------------
A score tells you how often the model is wrong. It does not tell you WHAT it is
wrong about, and that is the part worth understanding -- and the part the project
brief asks to be presented.

Two kinds of mistake, and they have opposite causes:

  FALSE POSITIVE   two DIFFERENT products the model called the same.
                   Usually: same brand, same packaging style, same studio背景 --
                   the photo genuinely looks alike and only the text separates them.

  FALSE NEGATIVE   two listings of the SAME product the model missed.
                   Usually: one seller shot the box, the other shot the contents;
                   or different angle, lighting, crop, watermark.

Both are saved as side-by-side images in figures/ so they can go straight on a slide.
"""

import argparse
import os

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader

from split import load_train, split_by_group, TRAIN_IMAGES
from dataset import ShopeeImages
from metrics import true_matches, f1_components
from model import load_encoder, get_device

FIGDIR = "figures"


@torch.no_grad()
def embed(encoder, frame, device, size, batch=64):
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
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


def wrap(s, n=46):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > n:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return "\n".join(lines[:3])


def save_pair(a, b, sim, kind, path, title_a, title_b):
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.2))
    for ax, f, t in zip(axes, (a, b), (title_a, title_b)):
        ax.imshow(Image.open(os.path.join(TRAIN_IMAGES, f)).convert("RGB"))
        ax.set_title(wrap(t), fontsize=8)
        ax.axis("off")
    fig.suptitle("%s   -   model similarity %.3f" % (kind, sim), fontsize=11, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=r"C:\ml\shopee-runs\v3_ep20.pt")
    p.add_argument("--threshold", type=float, default=0.55)
    p.add_argument("--n", type=int, default=5)
    args = p.parse_args()

    os.makedirs(FIGDIR, exist_ok=True)
    device = get_device()
    # Figures are prefixed with the checkpoint name so analysing a second model
    # never overwrites the first -- comparing what one model fixed about another
    # is the whole point.
    tag = os.path.splitext(os.path.basename(args.ckpt))[0]

    df = load_train()
    _, val = split_by_group(df, val_fraction=0.2)
    pids = val["posting_id"].tolist()
    files = val["image"].tolist()
    titles = val["title"].astype(str).tolist()
    groups = val["label_group"].values
    truth = true_matches(val)

    ck = torch.load(args.ckpt, map_location="cpu")
    enc = load_encoder(ck, device)
    E = embed(enc, val, device, ck["img_size"])
    print("embedded %d listings from %s\n" % (len(pids), os.path.basename(args.ckpt)))

    # ---- collect every wrong pair, above/below the threshold
    fp, fn = [], []
    for s in range(0, len(pids), 1024):
        e = min(s + 1024, len(pids))
        sim = E[s:e] @ E.T
        for k in range(e - s):
            i = s + k
            row = sim[k]
            same = groups == groups[i]
            for j in np.flatnonzero(row >= args.threshold):
                if j > i and not same[j]:
                    fp.append((float(row[j]), i, int(j)))       # said match, isn't
            for j in np.flatnonzero(same):
                if j > i and row[j] < args.threshold:
                    fn.append((float(row[j]), i, int(j)))       # is match, missed

    fp.sort(reverse=True)      # most confident mistakes first
    fn.sort()                  # most badly missed first

    print("at cut-off %.2f:  %d false positives, %d missed matches\n"
          % (args.threshold, len(fp), len(fn)))

    for label, bucket, kind in [("FALSE POSITIVE (different products, called the same)", fp, "fp"),
                                ("MISSED MATCH (same product, not found)", fn, "fn")]:
        print("=" * 74)
        print(label)
        print("=" * 74)
        for rank, (sim, i, j) in enumerate(bucket[:args.n], 1):
            path = os.path.join(FIGDIR, "%s_%s_%d.png" % (tag, kind, rank))
            save_pair(files[i], files[j], sim, label.split(" (")[0], path,
                      titles[i], titles[j])
            print("\n%d. similarity %.3f   -> %s" % (rank, sim, path))
            print("   A: %s" % titles[i][:70])
            print("   B: %s" % titles[j][:70])
            print("   images: %s | %s" % (files[i], files[j]))
        print()


if __name__ == "__main__":
    main()
