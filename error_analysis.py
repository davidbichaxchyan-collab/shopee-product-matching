"""
error_analysis.py  --  find the cases the model got WRONG, and show them.

    python error_analysis.py --ckpt C:\\ml\\shopee-runs\\effb0_224_ep13.pt

WHY THIS FILE EXISTS
--------------------
A score tells you how often the model is wrong. It does not tell you WHAT it is
wrong about, and that is the part worth understanding -- and the part the project
brief asks to be presented.

Two kinds of mistake, and they have opposite causes:

  FALSE POSITIVE   two DIFFERENT products the model called the same.
                   Usually: same brand, same packaging style, same studio backdrop --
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
from metrics import true_matches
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


def save_pair(a, b, sim, kind, path, title_a, title_b, subtitle=None):
    """Two listings side by side, captioned, ready to drop on a slide.

    The heading, the per-signal scores and the two titles are laid out in bands
    that cannot overlap: tight_layout is given an explicit rect that stops below
    the text, and every string is anchored from its top. An earlier version let
    matplotlib place the subtitle at a fixed figure coordinate, and it landed on
    top of the heading in every figure that had one.
    """
    has_sub = bool(subtitle)
    fig, axes = plt.subplots(1, 2, figsize=(9, 5.8))
    for ax, f, t in zip(axes, (a, b), (title_a, title_b)):
        ax.imshow(Image.open(os.path.join(TRAIN_IMAGES, f)).convert("RGB"))
        ax.set_title(wrap(t), fontsize=8)
        ax.axis("off")

    head = kind if has_sub else "%s   -   model similarity %.3f" % (kind, sim)
    fig.suptitle(head, fontsize=12, weight="bold", y=0.985, va="top")
    if has_sub:
        fig.text(0.5, 0.925, subtitle, ha="center", va="top",
                 fontsize=9.5, color="#444")

    # Leave the top band free for the text above; the images get everything below.
    fig.tight_layout(rect=(0, 0, 1, 0.88 if has_sub else 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=r"C:\ml\shopee-runs\effb0_224_ep13.pt")
    p.add_argument("--threshold", type=float, default=None,
                   help="image cut-off. Default 0.40 alone (the image model's best), "
                        "or 0.50 with --text-ckpt (the shipped fusion).")
    p.add_argument("--n", type=int, default=3,
                   help="how many of each mistake to save. 3 is what the README "
                        "discusses and what figures/ holds, so the default "
                        "regenerates exactly the committed set.")
    p.add_argument("--text-ckpt", default=None,
                   help="analyse the FUSION instead: a pair counts as matched if the "
                        "photo OR the title is confident")
    p.add_argument("--text-threshold", type=float, default=0.50)
    args = p.parse_args()

    # The right image cut-off depends on whether the title signal is in play:
    # 0.40 is where the image model alone peaks, 0.50 is the shipped fusion.
    # Resolving it here means neither documented command needs a flag.
    if args.threshold is None:
        args.threshold = 0.50 if args.text_ckpt else 0.40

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

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    enc = load_encoder(ck, device)
    E = embed(enc, val, device, ck["img_size"])
    print("embedded %d listings from %s\n" % (len(pids), os.path.basename(args.ckpt)))

    # ---- optional second signal: analyse the fusion rather than the photo alone
    Et = None
    if args.text_ckpt:
        from model import load_text_encoder, encode_titles
        enc_t, tok, cfg = load_text_encoder(args.text_ckpt, device)
        print("text model: epoch %s, val F1 %.4f" % (cfg["epoch"], cfg["val_f1"]))
        Et = encode_titles(enc_t, tok, titles, cfg, device)
        tag = tag + "_fusion"

    # ---- collect every wrong pair
    # In fusion mode a pair counts as matched when EITHER signal clears its cut-off,
    # and each mistake records which signal was responsible -- a false positive
    # caused by the photo is a different problem from one caused by the title.
    fp, fn = [], []
    for s in range(0, len(pids), 1024):
        e = min(s + 1024, len(pids))
        sim = E[s:e] @ E.T
        simt = (Et[s:e] @ Et.T) if Et is not None else None
        for k in range(e - s):
            i = s + k
            row = sim[k]
            rowt = simt[k] if simt is not None else None
            same = groups == groups[i]
            hit_i = row >= args.threshold
            hit_t = (rowt >= args.text_threshold) if rowt is not None else np.zeros_like(hit_i)
            matched = hit_i | hit_t
            for j in np.flatnonzero(matched):
                if j > i and not same[j]:
                    fp.append((float(max(row[j], rowt[j] if rowt is not None else -1)),
                               i, int(j), float(row[j]),
                               float(rowt[j]) if rowt is not None else None))
            for j in np.flatnonzero(same):
                if j > i and not matched[j]:
                    fn.append((float(max(row[j], rowt[j] if rowt is not None else -1)),
                               i, int(j), float(row[j]),
                               float(rowt[j]) if rowt is not None else None))

    fp.sort(reverse=True)      # most confident mistakes first
    fn.sort()                  # most badly missed first

    if Et is None:
        print("at cut-off %.2f:  %d false positives, %d missed matches\n"
              % (args.threshold, len(fp), len(fn)))
    else:
        blame_i = sum(1 for _, _, _, si, st in fp if si >= args.threshold)
        blame_t = sum(1 for _, _, _, si, st in fp if st >= args.text_threshold)
        print("\nFUSION at photo>=%.2f OR title>=%.2f:  %d false positives, %d missed matches"
              % (args.threshold, args.text_threshold, len(fp), len(fn)))
        print("  of the false positives, the photo fired on %d and the title on %d "
              "(%d both)\n" % (blame_i, blame_t, blame_i + blame_t - len(fp)))

    def who(si, st):
        if st is None:
            return ""
        parts = []
        if si >= args.threshold:
            parts.append("photo")
        if st >= args.text_threshold:
            parts.append("title")
        return "  [fired: %s]" % "+".join(parts) if parts else "  [neither fired]"

    for label, bucket, kind in [("FALSE POSITIVE (different products, called the same)", fp, "fp"),
                                ("MISSED MATCH (same product, not found)", fn, "fn")]:
        print("=" * 74)
        print(label)
        print("=" * 74)
        for rank, (sim, i, j, si, st) in enumerate(bucket[:args.n], 1):
            path = os.path.join(FIGDIR, "%s_%s_%d.png" % (tag, kind, rank))
            cap = ("photo %.3f   title %.3f" % (si, st)) if st is not None else None
            save_pair(files[i], files[j], sim, label.split(" (")[0], path,
                      titles[i], titles[j], subtitle=cap)
            if st is None:
                print("\n%d. similarity %.3f   -> %s" % (rank, sim, path))
            else:
                print("\n%d. photo %.3f  title %.3f%s   -> %s"
                      % (rank, si, st, who(si, st), path))
            print("   A: %s" % titles[i][:70])
            print("   B: %s" % titles[j][:70])
            print("   images: %s | %s" % (files[i], files[j]))
        print()


if __name__ == "__main__":
    main()
