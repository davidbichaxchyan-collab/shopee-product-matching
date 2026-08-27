"""
predict.py  --  point it at one photo or one title, get the matching listings back.

    python predict.py --image "C:\\ml\\datasets\\shopee-product-matching\\train_images\\0000a68812bc7e98c42888dfb1c07da0.jpg"
    python predict.py --title "Lion Star Hugo 103 Toples Round Jar 6 Liter"
    python predict.py --image photo.jpg --title "Paper Bag Victoria Secret"

No retraining. Loads saved weights, applies the SAME preprocessing used in training
(imported from dataset.py, so the two cannot drift apart), and prints readable output.

HOW IT ANSWERS IN SECONDS
-------------------------
Matching means comparing against a catalogue, and embedding 6,863 photos takes about
half a minute. So the catalogue is embedded ONCE and cached to disk. The first run
builds it; every run after that loads the cache and answers in about a second.

    python predict.py --build-index        # rebuild after training a new model

WHY BOTH MODALITIES
-------------------
The photo model is precise but quiet: on validation it is right 97% of the time it
claims a match, yet it finds only 54% of them. Its misses are mostly sellers who post
a marketing banner instead of a photo -- and their titles still say what the product
is. So when a title is supplied too, matches found by either route are reported, and
the output says which route found each one.
"""

import argparse
import os
import sys

import numpy as np
import torch

from split import load_train, split_by_group
from dataset import load_image
from model import load_encoder, get_device

INDEX_PATH = os.path.join("runs_index", "catalogue.npz")
DEFAULT_CKPT_DIR = r"C:\ml\shopee-runs"
IMG_THRESHOLD = 0.55       # tuned on validation, see evaluate.py
TXT_THRESHOLD = 0.30


# ----------------------------------------------------------------- the catalogue


def newest_checkpoint(folder=DEFAULT_CKPT_DIR):
    import glob
    found = glob.glob(os.path.join(folder, "*.pt"))
    if not found:
        raise SystemExit("No trained model found in %s.\nRun train.py first." % folder)
    return max(found, key=os.path.getmtime)


def build_index(ckpt_path, out=INDEX_PATH, batch=64):
    """Embed every catalogue listing once and cache it."""
    from torch.utils.data import DataLoader
    from dataset import ShopeeImages

    device = get_device()
    ck = torch.load(ckpt_path, map_location="cpu")
    encoder = load_encoder(ck, device)
    encoder.eval()

    df = load_train()
    _, catalogue = split_by_group(df, val_fraction=0.2)   # held-out half = unseen products

    print("embedding %d catalogue photos (one time only)..." % len(catalogue))
    loader = DataLoader(ShopeeImages(catalogue, None, train=False, size=ck["img_size"]),
                        batch_size=batch, shuffle=False, num_workers=0)
    embs, at = None, 0
    with torch.no_grad():
        for images, _ in loader:
            v = encoder(images.to(device)).cpu().numpy().astype(np.float32)
            if embs is None:
                embs = np.zeros((len(catalogue), v.shape[1]), dtype=np.float32)
            embs[at:at + len(v)] = v
            at += len(v)
    embs /= (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(
        out, emb=embs,
        posting_id=catalogue["posting_id"].to_numpy(),
        title=catalogue["title"].astype(str).to_numpy(),
        image=catalogue["image"].to_numpy(),
        ckpt=os.path.basename(ckpt_path), img_size=ck["img_size"],
    )
    print("cached -> %s  (%d listings)" % (out, len(catalogue)))
    return out


def load_index(path=INDEX_PATH):
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    return {"emb": z["emb"], "posting_id": z["posting_id"], "title": z["title"],
            "image": z["image"], "ckpt": str(z["ckpt"]), "img_size": int(z["img_size"])}


# ----------------------------------------------------------------- searching


def search_by_image(path, index, ckpt_path):
    device = get_device(verbose=False)
    ck = torch.load(ckpt_path, map_location="cpu")
    encoder = load_encoder(ck, device)
    encoder.eval()

    x = load_image(path, size=index["img_size"], train=False).unsqueeze(0)
    with torch.no_grad():
        v = encoder(x.to(device)).cpu().numpy().astype(np.float32)[0]
    v /= (np.linalg.norm(v) + 1e-9)
    return index["emb"] @ v


def search_by_title(title, index):
    """TF-IDF against the catalogue titles. Fitted on the catalogue, as in the baseline."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True,
                          strip_accents="unicode", sublinear_tf=True)
    X = vec.fit_transform(list(index["title"]))
    q = vec.transform([title])
    return (X @ q.T).toarray().ravel()


# ----------------------------------------------------------------- output


def report(sims, index, top_k, threshold, label, exclude=None):
    order = np.argsort(-sims)
    hits = [i for i in order if sims[i] >= threshold and i != exclude][:top_k]
    print("\n  %s  (cut-off %.2f)" % (label, threshold))
    if not hits:
        best = [i for i in order if i != exclude][0]
        print("    no match above the cut-off.")
        print("    closest was %.3f  %s" % (sims[best], index["title"][best][:66]))
        return []
    for rank, i in enumerate(hits, 1):
        print("    %d. %.3f  %s" % (rank, sims[i], index["title"][i][:66]))
    return hits


def main():
    p = argparse.ArgumentParser(
        description="Find the listings that are the same product as this one.")
    p.add_argument("--image", help="path to one product photo")
    p.add_argument("--title", help="one product title, as a raw string")
    p.add_argument("--ckpt", default=None, help="model file (default: newest)")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--img-threshold", type=float, default=IMG_THRESHOLD)
    p.add_argument("--txt-threshold", type=float, default=TXT_THRESHOLD)
    p.add_argument("--build-index", action="store_true",
                   help="re-embed the catalogue (do this after training a new model)")
    args = p.parse_args()

    ckpt = args.ckpt or newest_checkpoint()

    if args.build_index:
        build_index(ckpt)
        if not (args.image or args.title):
            return

    if not (args.image or args.title):
        p.error("give --image, --title, or both")

    index = load_index()
    if index is None or (args.image and index["ckpt"] != os.path.basename(ckpt)):
        if args.image:
            print("catalogue cache missing or from a different model -- rebuilding")
            build_index(ckpt)
            index = load_index()
        else:
            print("no photo cache, but a title search does not need one")
            df = load_train()
            _, cat = split_by_group(df, val_fraction=0.2)
            index = {"title": cat["title"].astype(str).to_numpy(),
                     "posting_id": cat["posting_id"].to_numpy(),
                     "image": cat["image"].to_numpy(), "emb": None,
                     "ckpt": "", "img_size": 224}

    print("\n" + "=" * 70)
    print("searching %d listings" % len(index["title"]))
    if args.image:
        print("  photo : %s" % os.path.basename(args.image))
    if args.title:
        print("  title : %s" % args.title[:60])
    print("=" * 70)

    found = {}

    if args.image:
        if not os.path.isfile(args.image):
            raise SystemExit("no such file: %s" % args.image)
        sims = search_by_image(args.image, index, ckpt)
        # a catalogue photo searched against itself scores 1.0 -- drop that row
        exclude = int(np.argmax(sims)) if sims.max() > 0.9999 else None
        for i in report(sims, index, args.top_k, args.img_threshold,
                        "BY PHOTO", exclude):
            found.setdefault(i, []).append("photo")

    if args.title:
        sims = search_by_title(args.title, index)
        exclude = int(np.argmax(sims)) if sims.max() > 0.9999 else None
        for i in report(sims, index, args.top_k, args.txt_threshold,
                        "BY TITLE", exclude):
            found.setdefault(i, []).append("title")

    print("\n" + "-" * 70)
    if not found:
        print("  RESULT: no matching product found in the catalogue.")
    else:
        both = [i for i, how in found.items() if len(how) == 2]
        print("  RESULT: %d matching listing(s) found." % len(found))
        if both:
            print("          %d confirmed by BOTH photo and title -- highest confidence."
                  % len(both))
        for i, how in sorted(found.items(), key=lambda kv: -len(kv[1])):
            print("    [%-13s] %s" % ("+".join(how), index["title"][i][:60]))
    print("-" * 70)


if __name__ == "__main__":
    main()
