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
    title alone   F1 0.8272
    both          F1 0.8832    <- precision 0.909, recall 0.909

A listing is returned if EITHER signal is confident. Union rather than intersection
because the two fail on different listings: requiring both agree scores 0.8094,
which loses to the title model alone and sits 0.0738 below the union.

ANSWERING IN SECONDS
--------------------
Matching means comparing against a catalogue, and embedding it takes about a minute.
So the catalogue is embedded ONCE and cached; later runs load the cache and answer
in about a second.

    python predict.py --build-index --catalogue val   # reproduce reported validation demo
    python predict.py --build-index --catalogue full  # search all 34,250 listings
"""

import argparse
import os

import numpy as np
import torch

from split import load_train, split_by_group
from dataset import load_image, ShopeeImages
from model import load_encoder, load_text_encoder, encode_titles, get_device

INDEX_PATH = os.path.join("index", "catalogue.npz")

# Defaults only -- override with --image-ckpt / --text-ckpt. Both files are large
# and live outside the repository; see "Getting the trained models" in the README.
IMAGE_CKPT = os.environ.get("SHOPEE_IMAGE_CKPT", "effb0_224_ep13.pt")
TEXT_CKPT = os.environ.get("SHOPEE_TEXT_CKPT", "e5_arcface.pt")

# The image/e5 pair searched jointly in fusion.py. Tuning each signal on its own
# instead scores lower -- a union only ever ADDS matches, so its parts must be
# tighter than they would be alone.
IMAGE_THRESHOLD = 0.50
TEXT_THRESHOLD = 0.50


# ------------------------------------------------------------------- catalogue


def select_catalogue(df, catalogue):
    """Return the rows to index.

    ``val`` preserves the exact 6,863-listing evaluation catalogue behind the
    reported 0.8832 F1. ``full`` is the real-world search mode and indexes all
    34,250 labelled listings. The same thresholds can be used in both modes, but
    README.md reports the measured full-catalogue degradation explicitly.
    """
    if catalogue == "val":
        return split_by_group(df, val_fraction=0.2)[1]
    if catalogue == "full":
        return df.reset_index(drop=True)
    raise ValueError("catalogue must be 'val' or 'full', got %r" % catalogue)


def build_index(image_ckpt=IMAGE_CKPT, text_ckpt=TEXT_CKPT, out=INDEX_PATH,
                batch=64, catalogue="val"):
    """Embed the selected catalogue once, with both models, and cache it."""
    from torch.utils.data import DataLoader

    device = get_device()
    df = load_train()
    cat = select_catalogue(df, catalogue)
    titles = cat["title"].astype(str).tolist()
    print("catalogue: %s (%d listings)" % (catalogue, len(cat)))

    img_emb = txt_emb = None

    img_size = 224
    if os.path.exists(image_ckpt):
        ck = torch.load(image_ckpt, map_location="cpu", weights_only=False)
        img_size = int(ck["img_size"])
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
        # Recorded so a stale cache can be detected instead of silently answering
        # with embeddings from a model that is no longer the one being used.
        image_ckpt=os.path.basename(image_ckpt), text_ckpt=os.path.basename(text_ckpt),
        catalogue=catalogue,
        img_size=img_size,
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
    idx["image_ckpt"] = str(z["image_ckpt"]) if "image_ckpt" in z.files else ""
    idx["text_ckpt"] = str(z["text_ckpt"]) if "text_ckpt" in z.files else ""
    # Caches made before catalogue selection existed were validation-only.
    idx["catalogue"] = str(z["catalogue"]) if "catalogue" in z.files else "val"
    return idx


def index_is_stale(index, image_ckpt, text_ckpt, catalogue):
    """Was this cache built by the checkpoints we are about to search with?

    The embeddings in the cache come from one specific pair of models. Querying
    them with a different model compares vectors from two different spaces and
    returns confident nonsense, so the names are recorded at build time and
    checked here rather than assumed.
    """
    want = [(index.get("image_ckpt", ""), os.path.basename(image_ckpt), "image model"),
            (index.get("text_ckpt", ""), os.path.basename(text_ckpt), "text model"),
            (index.get("catalogue", "val"), catalogue, "catalogue split")]
    return [what for stored, requested, what in want
            if stored and stored != requested]


# ------------------------------------------------------------------- searching


def search_image(path, index, device, image_ckpt=IMAGE_CKPT):
    ck = torch.load(image_ckpt, map_location="cpu", weights_only=False)
    enc = load_encoder(ck, device)
    enc.eval()
    x = load_image(path, size=index["img_size"], train=False).unsqueeze(0)
    with torch.no_grad():
        v = enc(x.to(device)).cpu().numpy().astype(np.float32)[0]
    return index["img"] @ (v / (np.linalg.norm(v) + 1e-9))


def search_title(title, index, device, text_ckpt=TEXT_CKPT):
    enc, tok, cfg = load_text_encoder(text_ckpt, device)
    v = encode_titles(enc, tok, [title], cfg, device)[0]
    return index["txt"] @ v


# ------------------------------------------------------------------- output


def show(sims, index, threshold, label, top_k, exclude):
    """Print the top_k closest hits, but RETURN every listing above the cut-off.

    top_k is a display limit only. Truncating the returned set would mean this
    script applied a rule the fusion never used, and would quietly under-answer
    for products with many listings -- exactly the ones a match matters most for.
    """
    order = np.argsort(-sims)
    hits = [i for i in order if sims[i] >= threshold and i != exclude]
    print("\n  %s  (confident above %.2f)" % (label, threshold))
    if not hits:
        nearest = next((i for i in order if i != exclude), None)
        print("    nothing above the cut-off.")
        if nearest is not None:
            print("    closest was %.3f  %s" % (sims[nearest], index["title"][nearest][:64]))
        return []
    for rank, i in enumerate(hits[:top_k], 1):
        print("    %d. %.3f  %s" % (rank, sims[i], index["title"][i][:64]))
    if len(hits) > top_k:
        print("    ... and %d more above the cut-off (--top-k %d shown)"
              % (len(hits) - top_k, top_k))
    return hits


def self_row(index, key, value):
    """Which catalogue row IS the query, if the query came from the catalogue.

    Matched exactly -- on the image filename, or on the title string -- rather
    than by assuming the top-scoring row at similarity 1.0 is the query. That
    assumption is wrong on this dataset by construction: 130 listings share an
    image file with a different product, and sellers copy-paste each other's
    titles, so a genuine match can also score exactly 1.000.
    """
    if value is None:
        return None
    hits = np.flatnonzero(np.asarray(index[key], dtype=object) == value)
    return int(hits[0]) if len(hits) else None


def main():
    p = argparse.ArgumentParser(
        description="Find the listings that are the same product as this one.")
    p.add_argument("--image", help="path to one product photo")
    p.add_argument("--title", help="one product title, as a raw string")
    p.add_argument("--top-k", type=int, default=5,
                   help="how many hits to PRINT per signal; the result always "
                        "counts every listing above the cut-off")
    p.add_argument("--image-ckpt", default=IMAGE_CKPT, help="fine-tuned photo model")
    p.add_argument("--text-ckpt", default=TEXT_CKPT, help="fine-tuned title model")
    p.add_argument("--img-threshold", type=float, default=IMAGE_THRESHOLD)
    p.add_argument("--txt-threshold", type=float, default=TEXT_THRESHOLD)
    p.add_argument("--catalogue", choices=("val", "full"), default="val",
                   help="val reproduces the 6,863-listing reported result; full "
                        "indexes all 34,250 listings")
    p.add_argument("--build-index", action="store_true",
                   help="re-embed the catalogue (do this after training new models)")
    args = p.parse_args()

    if args.build_index:
        build_index(args.image_ckpt, args.text_ckpt, catalogue=args.catalogue)
        if not (args.image or args.title):
            return

    if not (args.image or args.title):
        p.error("give --image, --title, or both")

    index = load_index()
    if index is None:
        print("no catalogue cache yet -- building it once (a few minutes)\n")
        build_index(args.image_ckpt, args.text_ckpt, catalogue=args.catalogue)
        index = load_index()
    else:
        stale = index_is_stale(index, args.image_ckpt, args.text_ckpt, args.catalogue)
        if stale:
            print("catalogue cache is stale (%s) -- rebuilding\n"
                  % ", ".join(stale))
            build_index(args.image_ckpt, args.text_ckpt, catalogue=args.catalogue)
            index = load_index()

    device = get_device(verbose=False)

    print("\n" + "=" * 72)
    print("searching %d listings" % len(index["title"]))
    print("  catalogue: %s%s" % (
        index["catalogue"],
        " (held-out validation)" if index["catalogue"] == "val" else " (full dataset)"))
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
        sims = search_image(args.image, index, device, args.image_ckpt)
        # if the query photo IS a catalogue listing, drop that exact row
        drop = self_row(index, "image", os.path.basename(args.image))
        for i in show(sims, index, args.img_threshold, "BY PHOTO", args.top_k, drop):
            found.setdefault(i, []).append("photo")

    if args.title:
        if not index["has_txt"]:
            raise SystemExit("the catalogue has no title embeddings -- run --build-index")
        sims = search_title(args.title, index, device, args.text_ckpt)
        drop = self_row(index, "title", args.title)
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
        listed = sorted(found.items(), key=lambda kv: -len(kv[1]))
        for i, how in listed[:2 * args.top_k]:
            print("    [%-12s] %s" % ("+".join(how), index["title"][i][:58]))
        if len(listed) > 2 * args.top_k:
            print("    ... and %d more (all counted above)" % (len(listed) - 2 * args.top_k))
    print("-" * 72)


if __name__ == "__main__":
    main()
