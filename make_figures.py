"""
make_figures.py  --  the graphs that go in the README.

    python make_figures.py                       # the two that need no GPU
    python make_figures.py --ckpt <file.pt>      # also the precision/recall curve

Numbers come from results.json, which is written by actually running the scripts --
never typed in by hand. If a figure and the README disagree, results.json is wrong
and needs regenerating, not editing.
"""

import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = "figures"
RESULTS = "results.json"


def load_results():
    with open(RESULTS, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------ figure 1


def fig_data_shape():
    """What the dataset actually looks like -- presentation pillar 1."""
    from split import load_train, split_by_group, group_sizes

    df = load_train()
    train_df, val_df = split_by_group(df, val_fraction=0.2)
    sizes = group_sizes(df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    counts = sizes.value_counts().sort_index()
    ax1.bar(counts.index[:20], counts.values[:20], color="#4C72B0")
    ax1.set_xlabel("listings per product")
    ax1.set_ylabel("number of products")
    ax1.set_title("Most products have only 2 listings\n(%d products, %d listings)"
                  % (df["label_group"].nunique(), len(df)), fontsize=10)
    ax1.set_xticks(range(2, 21, 2))

    buckets = ["2", "3-4", "5-9", "10+"]
    def share(frame):
        s = group_sizes(frame)
        return [int((s == 2).sum()), int(((s >= 3) & (s <= 4)).sum()),
                int(((s >= 5) & (s <= 9)).sum()), int((s >= 10).sum())]
    tr, va = share(train_df), share(val_df)
    tr = np.array(tr, float) / sum(tr) * 100
    va = np.array(va, float) / sum(va) * 100
    x = np.arange(4)
    ax2.bar(x - 0.18, tr, 0.36, label="train", color="#4C72B0")
    ax2.bar(x + 0.18, va, 0.36, label="validation", color="#DD8452")
    ax2.set_xticks(x); ax2.set_xticklabels(buckets)
    ax2.set_xlabel("listings per product")
    ax2.set_ylabel("% of products")
    ax2.set_title("The split keeps the same mix on both sides\n"
                  "(split by product, never by row)", fontsize=10)
    ax2.legend()

    fig.tight_layout()
    out = os.path.join(FIGDIR, "01_data_shape.png")
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------------ figure 2


def fig_journey(res):
    """Every method scored against the same floor -- the story in one picture."""
    b, t, r = res["baselines"], res["transfer_learning_evidence"], res["image_model_runs"]
    f = res["final_model_efficientnet_b0"]
    rows = [
        ("Predict nothing (floor)",          b["predict_nothing"]["f1"],    "#BBBBBB"),
        ("Random-weight CNN",                t["random_weights_cnn"]["f1"], "#BBBBBB"),
        ("Run 1: no BatchNorm",              r["run1_scratch_no_batchnorm"]["f1"], "#C44E52"),
        ("Run 2: + BatchNorm, warmup",       r["run2_batchnorm_and_warmup"]["f1"], "#DD8452"),
        ("Run 3: + hold phase",              r["run3_added_hold_phase"]["f1"],     "#DD8452"),
        ("ImageNet weights, NO training",    t["imagenet_mobilenet_v2_frozen"]["f1"], "#55A868"),
        ("TF-IDF on titles",                 b["tfidf_union"]["f1"],        "#4C72B0"),
        ("EfficientNet-B0 fine-tuned",       f["f1"],                       "#55A868"),
        ("e5-small fine-tuned (text)",       res["text_model_finetuned"]["f1"], "#4C72B0"),
        ("image + TF-IDF",                   res["multimodal_fusion"]["rules"]["union_of_all_three"]["f1"], "#8172B3"),
        ("MULTIMODAL: image + e5",           res["multimodal_fusion"]["best"]["f1"], "#8172B3"),
    ]
    labels = [x[0] for x in rows]
    vals = [x[1] for x in rows]
    cols = [x[2] for x in rows]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=cols)
    for yi, v in zip(y, vals):
        ax.text(v + 0.008, yi, "%.4f" % v, va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(b["predict_nothing"]["f1"], color="#888", ls="--", lw=1)
    ax.annotate("left of this line = worse than predicting nothing",
                xy=(b["predict_nothing"]["f1"], -0.85), xytext=(0.30, -0.85),
                fontsize=8, color="#666", va="center", ha="right",
                arrowprops=dict(arrowstyle="->", color="#888", lw=0.9))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-1.5, len(rows) - 0.4)
    ax.set_xlabel("mean F1 on held-out products")
    ax.set_title("Every result against the same floor", fontsize=11, weight="bold")
    fig.tight_layout()
    out = os.path.join(FIGDIR, "02_journey.png")
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


# ------------------------------------------------------------------ figure 3


def fig_tradeoff(ckpt):
    """Precision and recall as the cut-off moves. Needs the GPU."""
    import torch
    from split import load_train, split_by_group
    from metrics import true_matches
    from model import load_encoder, get_device
    from evaluate import embed, sweep, GRID

    device = get_device(verbose=False)
    df = load_train()
    _, val = split_by_group(df, val_fraction=0.2)
    pids = val["posting_id"].tolist()
    truth = true_matches(val)

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    enc = load_encoder(ck, device)
    E = embed(enc, val, device, ck["img_size"])
    rows, best, _ = sweep(E, pids, truth, GRID)

    t = [x[0] for x in rows]; f1 = [x[1] for x in rows]
    pr = [x[2] for x in rows]; rc = [x[3] for x in rows]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(t, pr, "o-", label="precision", color="#55A868")
    ax.plot(t, rc, "s-", label="recall", color="#C44E52")
    ax.plot(t, f1, "^-", label="F1 (the score)", color="#4C72B0", lw=2.4)
    ax.axvline(best[0], color="#888", ls="--", lw=1)
    ax.annotate("best F1 %.4f\nat cut-off %.2f" % (best[1], best[0]),
                xy=(best[0], best[1]), xytext=(best[0] + 0.06, best[1] - 0.18),
                fontsize=9, arrowprops=dict(arrowstyle="->", color="#666"))
    ax.set_xlabel("similarity cut-off")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Tighten the cut-off and precision rises while recall falls\n"
                 "%s" % os.path.basename(ckpt), fontsize=10)
    ax.legend(loc="lower left", framealpha=0.95); ax.grid(alpha=0.25)
    fig.tight_layout()
    out = os.path.join(FIGDIR, "03_precision_recall.png")
    fig.savefig(out, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None, help="also draw the precision/recall curve")
    args = p.parse_args()

    os.makedirs(FIGDIR, exist_ok=True)
    res = load_results()
    fig_data_shape()
    fig_journey(res)
    if args.ckpt:
        fig_tradeoff(args.ckpt)
    else:
        print("(skipping the precision/recall curve -- pass --ckpt to draw it)")


if __name__ == "__main__":
    main()
