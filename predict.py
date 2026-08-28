"""
predict.py  --  point it at one photo and/or one title, get the matching listings back.

    python predict.py --image "C:\\ml\\datasets\\shopee-product-matching\\train_images\\0000a68812bc7e98c42888dfb1c07da0.jpg"
    python predict.py --title "Lion Star Hugo 103 Toples Round Jar 6 Liter"
    python predict.py --image photo.jpg --title "Paper Bag Victoria Secret"

No retraining. Loads the two saved models and applies the exact preprocessing each
was trained with -- imported from dataset.py and read out of the text checkpoint
itself, so inference cannot drift from training.

WHAT IT USES
------------
The final system from fusion.py: a fine-tuned EfficientNet-B0 on the photo and a
fine-tuned e5-small on the title, unioned at the jointly-tuned cut-offs.

    photo alone   F1 0.7870
    title alone   F1 0.8263
    both          F1 0.8826    <- precision 0.927, recall 0.892

A listing is returned if EITHER signal is confident. Union rather than intersection
because the two fail on different listings: requiring both agree scores 0.7674,
worse than either on its own.

ANSWERING IN SECONDS
--------------------
Matching means comparing against a catalogue, and embedding it takes about a minute.
So the catalogue is embedded ONCE and cached; later runs load the cache and answer
in about a second.

    python predict.py --build-index        # after training new models
"""

import argparse
import os
import sys

import numpy as np
import torch

from split import load_train, split_by_group
from dataset import load_image, ShopeeImages
from model import load_encoder, load_text_encoder, encode_titles, get_device

INDEX_PATH = os.path.join("index", "catalogue.npz")
IMAGE_CKPT = r"C:\ml\shopee-runs\effb0_224_ep13.pt"
TEXT_CKPT = "e5_arcface.pt"

# Searched jointly over 400 combinations in fusion.py. Tuning each signal on its own
# instead scores lower -- a union only ever ADDS matches, so its parts must be
# tighter than they would be alone.
IMAGE_THRESHOLD = 0.50
TEXT_THRESHOLD = 0.55


# ------------------------------------------------------------------- catalogue


def build_index(image_ckpt=IMAGE_CKPT, text_ckpt=TEXT_CKPT, out=INDEX_PATH, batch=64):
    """Embed every catalogue listing once, with both models, and cache it."""
    from torch.utils.data import DataLoader

    device = get_device()
    df = load_train()
    _, cat = split_by_group(df, val_fraction=0.2)     # held-out half = unseen products
    titles = cat["title"].astype(str).tolist()

    img_emb = txt_emb = None

    if os.path.exists(image_ckpt):
        ck = torch.load(image_ckpt, map_location="cpu")
        enc = load_encoder(ck, device)
        enc.eval()
        print("embedding %d catalogue photos..." % len(cat))
        loader = DataLoader(ShopeeImages(cat, None, train=False, size=ck["img_size"]),
                            batch_size=batch, shuffle=False, num_workers=0)
        rows, at = None, 0
        with torch.no_grad():
            for images, _ in loader:
                v = enc(images.to(device)).cpu().numpy().astype(np.float32)
                if rows is None:
                    rows = np.zeros((len(cat), v.shape[1]), dtype=np.float32)
                rows[at:at + len(v)] = v
                at += len(v)
        img_emb = rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-9)
    else:
        print("no image model at %s -- title search only" % image_ckpt)

    if os.path.exists(text_ckpt):
        enc_t, tok, cfg = load_text_encoder(text_ckpt, device)
        print("embedding %d catalogue titles... (model from epoch %s, val F1 %.4f)"
              % (len(cat), cfg["epoch"], cfg["val_f1"]))
        txt_emb = encode_titles(enc_t, tok, titles, cfg, device)
    else:
        print("no text model at %s -- photo search only" % text_ckpt)

    if img_emb is None and txt_emb is None:
        raise SystemExit("no models found. Train one first, or check the paths above.")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(
        out,
        img=img_emb if img_emb is not None else np.zeros((0, 0), np.float32),
        txt=txt_emb if txt_emb is not None else np.zeros((0, 0), np.float32),
        posting_id=cat["posting_id"].to_numpy(),
        title=cat["title"].astype(str).to_numpy(),
        image=cat["image"].to_numpy(),
        image_ckpt=os.path.basename(image_ckpt), text_ckpt=os.path.basename(text_ckpt),
        img_size=int(torch.load(image_ckpt, map_location="cpu")["img_size"])
        if os.path.exists(image_ckpt) else 224,
    )
    print("cached -> %s  (%d listings)" % (out, len(cat)))


def load_index(path=INDEX_PATH):
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    idx = {k: z[k] for k in ("img", "txt", "posting_id", "title", "image")}
    idx["img_size"] = int(z["img_size"])
    idx["has_img"] = idx["img"].size > 0
    idx["has_txt"] = idx["txt"].size > 0
    return idx


# ------------------------------------------------------------------- searching


def search_image(path, index, device):
    ck = torch.load(IMAGE_CKPT, map_location="cpu")
    enc = load_encoder(ck, device)
    enc.eval()
    x = load_image(path, size=index["img_size"], train=False).unsqueeze(0)
    with torch.no_grad():
        v = enc(x.to(device)).cpu().numpy().astype(np.float32)[0]
    return index["img"] @ (v / (np.linalg.norm(v) + 1e-9))


def search_title(title, index, device):
    enc, tok, cfg = load_text_encoder(TEXT_CKPT, device)
    v = encode_titles(enc, tok, [title], cfg, device)[0]
    return index["txt"] @ v


# ------------------------------------------------------------------- output


def show(sims, index, threshold, label, top_k, exclude):
    order = np.argsort(-sims)
    hits = [i for i in order if sims[i] >= threshold and i != exclude][:top_k]
    print("\n  %s  (confident above %.2f)" % (label, threshold))
    if not hits:
        nearest = next(i for i in order if i != exclude)
        print("    nothing above the cut-off.")
        print("    closest was %.3f  %s" % (sims[nearest], index["title"][nearest][:64]))
        return []
    for rank, i in enumerate(hits, 1):
        print("    %d. %.3f  %s" % (rank, sims[i], index["title"][i][:64]))
    return hits


def main():
    p = argparse.ArgumentParser(
        description="Find the listings that are the same product as this one.")
    p.add_argument("--image", help="path to one product photo")
    p.add_argument("--title", help="one product title, as a raw string")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--img-threshold", type=float, default=IMAGE_THRESHOLD)
    p.add_argument("--txt-threshold", type=float, default=TEXT_THRESHOLD)
    p.add_argument("--build-index", action="store_true",
                   help="re-embed the catalogue (do this after training new models)")
    args = p.parse_args()

    if args.build_index:
        build_index()
        if not (args.image or args.title):
            return

    if not (args.image or args.title):
        p.error("give --image, --title, or both")

    index = load_index()
    if index is None:
        print("no catalogue cache yet -- building it once (about a minute)\n")
        build_index()
        index = load_index()

    device = get_device(verbose=False)

    print("\n" + "=" * 72)
    print("searching %d listings" % len(index["title"]))
    if args.image:
        print("  photo : %s" % os.path.basename(args.image))
    if args.title:
        print("  title : %s" % args.title[:60])
    print("=" * 72)

    found = {}

    if args.image:
        if not os.path.isfile(args.image):
            raise SystemExit("no such file: %s" % args.image)
        if not index["has_img"]:
            raise SystemExit("the catalogue has no photo embeddings -- run --build-index")
        sims = search_image(args.image, index, device)
        # a catalogue photo searched against itself scores 1.0; drop that row
        drop = int(np.argmax(sims)) if sims.max() > 0.9999 else None
        for i in show(sims, index, args.img_threshold, "BY PHOTO", args.top_k, drop):
            found.setdefault(i, []).append("photo")

    if args.title:
        if not index["has_txt"]:
            raise SystemExit("the catalogue has no title embeddings -- run --build-index")
        sims = search_title(args.title, index, device)
        drop = int(np.argmax(sims)) if sims.max() > 0.9999 else None
        for i in show(sims, index, args.txt_threshold, "BY TITLE", args.top_k, drop):
            found.setdefault(i, []).append("title")

    print("\n" + "-" * 72)
    if not found:
        print("  RESULT: no matching product found in the catalogue.")
    else:
        both = [i for i, how in found.items() if len(how) == 2]
        print("  RESULT: %d matching listing(s)." % len(found))
        if both:
            print("          %d confirmed by BOTH photo and title." % len(both))
        for i, how in sorted(found.items(), key=lambda kv: -len(kv[1])):
            print("    [%-12s] %s" % ("+".join(how), index["title"][i][:58]))
    print("-" * 72)


if __name__ == "__main__":
    main()
