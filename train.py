"""
train.py  --  fine-tune a pretrained backbone into a product-matching embedder.

    python train.py --backbone efficientnet_b0 --epochs 15

WHAT THIS TRAINS ON, AND WHY IT LOOKS LIKE CHEATING BUT ISN'T
-------------------------------------------------------------
The model is trained to classify listings into the 8,811 products in the TRAINING
half. It never sees a validation product. But classification is not the goal -- the
head is thrown away afterwards. What survives is an encoder that has been forced to
answer "what makes two photos the same product", and that question generalises to
products it has never met. Which is the entire point, and why split.py splits by
label_group.

WATCH THE LOSS, NOT THE ACCURACY
--------------------------------
Accuracy here measures whether the discarded head can separate training products. An
earlier run of this project reached 99.5% training accuracy and scored 0.0017 on
validation -- worse than predicting nothing. Only evaluate.py tells you anything.
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from split import load_train, split_by_group, describe, check_split
from dataset import ShopeeImages, class_index
from model import Encoder, ArcFace, PlainHead, get_device, margin_schedule

# Checkpoints do NOT go in the repo folder: they are hundreds of MB and it sits
# inside OneDrive, which would sync every one of them mid-training.
DEFAULT_OUT = r"C:\ml\shopee-runs"


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune an image embedder for Shopee.")
    p.add_argument("--backbone", default="efficientnet_b0")
    p.add_argument("--emb-dim", type=int, default=512)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr-backbone", type=float, default=1e-4,
                   help="gentle: these weights already know things")
    p.add_argument("--lr-head", type=float, default=1e-3,
                   help="normal: this part is brand new")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--head", default="arcface", choices=["arcface", "plain"])
    p.add_argument("--margin", type=float, default=0.50)
    p.add_argument("--scale", type=float, default=30.0)
    p.add_argument("--warmup", type=int, default=2, help="epochs at margin 0")
    p.add_argument("--ramp", type=int, default=5, help="epochs spent raising it")
    p.add_argument("--pooling", default="gem", choices=["gem", "avg"])
    p.add_argument("--no-pretrained", action="store_true",
                   help="random init, for the from-scratch comparison")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--name", default=None)
    p.add_argument("--limit-classes", type=int, default=0,
                   help="tiny subset, to prove the loop runs before committing hours")
    p.add_argument("--resume", action="store_true",
                   help="continue from the newest checkpoint of this run name")
    return p.parse_args()


def find_resume(out_dir, run_name):
    """Newest checkpoint for this run, or None."""
    import glob
    found = glob.glob(os.path.join(out_dir, "%s_ep*.pt" % run_name))
    return max(found, key=os.path.getmtime) if found else None


def main():
    args = parse_args()
    run_name = args.name or "%s_%d" % (args.backbone, args.img_size)
    os.makedirs(args.out, exist_ok=True)
    device = get_device()

    # ---------------------------------------------------------------- data
    df = load_train()
    train_df, val_df = split_by_group(df, val_fraction=args.val_fraction)
    describe(train_df, "train")
    describe(val_df, "val")
    if not check_split(train_df, val_df):
        raise SystemExit("split leaked -- refusing to train")

    if args.limit_classes:
        keep = sorted(train_df["label_group"].unique())[:args.limit_classes]
        train_df = train_df[train_df["label_group"].isin(keep)].reset_index(drop=True)
        print("\nSMOKE TEST: %d listings, %d products"
              % (len(train_df), train_df["label_group"].nunique()))

    cls_idx, n_classes = class_index(train_df)
    loader = DataLoader(
        ShopeeImages(train_df, cls_idx, train=True, size=args.img_size),
        batch_size=args.batch, shuffle=True, drop_last=True,
        num_workers=0,   # >0 deadlocks on Windows when the Dataset is defined in a notebook
    )

    # ---------------------------------------------------------------- model
    encoder = Encoder(backbone=args.backbone, emb_dim=args.emb_dim,
                      pretrained=not args.no_pretrained, pooling=args.pooling).to(device)
    head = (ArcFace(args.emb_dim, n_classes, s=args.scale, m=args.margin)
            if args.head == "arcface" else PlainHead(args.emb_dim, n_classes)).to(device)

    criterion = nn.CrossEntropyLoss()
    groups = encoder.param_groups(args.lr_backbone, args.lr_head)
    groups.append({"params": list(head.parameters()), "lr": args.lr_head})
    optimizer = torch.optim.AdamW(
        groups, weight_decay=args.weight_decay,
        foreach=False,   # DirectML has no fast multi-tensor path; without this every
                         # step round-trips the weights through the CPU
    )

    # ------------------------------------------------------------- resume?
    # A long run can be cut short by anything -- a closed terminal, a reboot. The
    # encoder, the ArcFace centres AND the optimiser state are all saved every
    # epoch so restarting costs nothing but the epoch in progress.
    start_epoch = 0
    if args.resume:
        path = find_resume(args.out, run_name)
        if path is None:
            print("--resume given but no checkpoint for '%s' -- starting fresh" % run_name)
        else:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            encoder.load_state_dict(ck["encoder"])
            if "head" in ck:
                head.load_state_dict(ck["head"])
            if "optimizer" in ck:
                optimizer.load_state_dict(ck["optimizer"])
            start_epoch = ck["epoch"]
            missing = [k for k in ("head", "optimizer") if k not in ck]
            print("resuming from %s at epoch %d%s"
                  % (os.path.basename(path), start_epoch,
                     "  (no %s saved -- those restart)" % "/".join(missing) if missing else ""))

    n_par = sum(p.numel() for p in encoder.parameters()) / 1e6
    print("\n%s | %.1fM params | %d products | %dpx | %s pooling"
          % (args.backbone, n_par, n_classes, args.img_size, args.pooling))
    print("pretrained: %s | head: %s | lr %.0e (trunk) / %.0e (new)"
          % (not args.no_pretrained, args.head, args.lr_backbone, args.lr_head))
    if args.head == "arcface":
        print("margin plan: " + " ".join(
            "%.2f" % margin_schedule(e, args.warmup, args.ramp, args.margin)
            for e in range(args.epochs)))
    print()
    print("%-8s %-9s %-10s %-10s %-8s" % ("epoch", "margin", "loss", "train_acc", "mins"))

    # ---------------------------------------------------------------- train
    for epoch in range(start_epoch, args.epochs):
        encoder.train()
        head.train()
        if args.head == "arcface":
            head.m = margin_schedule(epoch, args.warmup, args.ramp, args.margin)

        total_loss, correct, seen = 0.0, 0, 0
        t0 = time.time()

        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            emb = encoder(images)
            logits = head(emb, labels)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)

        print("%-8s %-9.2f %-10.4f %-10.2f %-8.1f"
              % ("%d/%d" % (epoch + 1, args.epochs),
                 getattr(head, "m", 0.0), total_loss / seen,
                 100.0 * correct / seen, (time.time() - t0) / 60.0))

        torch.save({
            "encoder": encoder.state_dict(),
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch + 1,
            "backbone": args.backbone,
            "emb_dim": args.emb_dim,
            "img_size": args.img_size,
            "pooling": args.pooling,
            "args": vars(args),
        }, os.path.join(args.out, "%s_ep%02d.pt" % (run_name, epoch + 1)))

    print("\nsaved -> %s\\%s_ep01..%02d.pt" % (args.out, run_name, args.epochs))
    print("now run:  python evaluate.py --ckpt %s\\%s_ep%02d.pt"
          % (args.out, run_name, args.epochs))


if __name__ == "__main__":
    main()
