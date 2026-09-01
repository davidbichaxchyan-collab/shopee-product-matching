"""
split.py  --  load the Shopee listings and split them the ONLY honest way.

THE PROBLEM THIS FILE EXISTS TO PREVENT
---------------------------------------
Shopee is not classification. The test set contains products that appear
NOWHERE in training. So a validation set is only meaningful if it also
contains products that appear nowhere in training.

If you split the rows randomly, listings from the same product end up on both
sides. You would then be "finding matches" for products you had trained on,
score beautifully, and learn nothing. The competition test set would destroy
you, and you would not know why.

So: SPLIT BY label_group. Every listing of a product goes to one side or the
other, together, always.

train.csv columns (verify once the real file is here):
    posting_id    unique id of the listing
    image         image filename
    image_phash   perceptual hash of the image, provided by Kaggle
    title         the seller's product title
    label_group   id shared by all listings of the SAME product  <-- the label
"""

import os
import random
from collections import Counter, defaultdict

import pandas as pd

# Keep the large Kaggle dataset outside Git. Point to it without editing code:
#
#   macOS/Linux: export SHOPEE_DATA_DIR=/path/to/shopee-product-matching
#   PowerShell:  $env:SHOPEE_DATA_DIR='C:\path\to\shopee-product-matching'
#
# A repo-local data/ directory is the portable fallback and is ignored by Git.
DATA_DIR = os.path.abspath(os.environ.get(
    "SHOPEE_DATA_DIR", os.path.join(os.path.dirname(__file__), "data")))
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TRAIN_IMAGES = os.path.join(DATA_DIR, "train_images")

# Group-size buckets. Products with 2 listings and products with 30 behave
# very differently when matching, so both sides of the split get a fair share
# of each kind. Without this, a random draw can hand validation mostly small
# groups and your threshold tunes to a distribution the test set does not have.
SIZE_BUCKETS = [(2, 2), (3, 4), (5, 9), (10, 10 ** 9)]


def load_train(csv_path=TRAIN_CSV):
    """Read train.csv and check it looks the way we expect."""
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            "train.csv not found at:\n  %s\n\n"
            "Download it from the competition page (requires a Kaggle login "
            "and accepting the rules):\n"
            "  https://www.kaggle.com/c/shopee-product-matching/data\n"
            "and unzip it into %s, or set the SHOPEE_DATA_DIR environment "
            "variable to its location." % (csv_path, DATA_DIR))

    df = pd.read_csv(csv_path)
    expected = {"posting_id", "image", "title", "label_group"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError("train.csv is missing columns: %s\nfound: %s"
                         % (sorted(missing), list(df.columns)))
    return df


def group_sizes(df):
    """How many listings each product has."""
    return df["label_group"].value_counts()


def _bucket_of(size):
    # A size below the first bucket (a group of 1) belongs at the SMALL end, not
    # the large one. The fall-through used to send it to the last bucket, which
    # would have filed a singleton product with the 10+ products. This dataset
    # has no singletons, so it never fired -- but it would have been silent.
    for i, (lo, hi) in enumerate(SIZE_BUCKETS):
        if lo <= size <= hi:
            return i
    return 0 if size < SIZE_BUCKETS[0][0] else len(SIZE_BUCKETS) - 1


def split_by_group(df, val_fraction=0.2, seed=0):
    """Return (train_df, val_df) sharing NO label_group.

    val_fraction is a fraction of GROUPS, not of rows -- because the thing we
    are holding out is products, not listings.
    """
    rng = random.Random(seed)
    sizes = group_sizes(df)

    # bucket the groups by size, then take val_fraction from each bucket
    by_bucket = defaultdict(list)
    for group, size in sizes.items():
        by_bucket[_bucket_of(size)].append(group)

    val_groups = set()
    for bucket, groups in by_bucket.items():
        groups = sorted(groups)          # sort first so the seed fully decides
        rng.shuffle(groups)
        n_val = int(round(len(groups) * val_fraction))
        val_groups.update(groups[:n_val])

    is_val = df["label_group"].isin(val_groups)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def describe(df, name):
    sizes = group_sizes(df)
    buckets = Counter(_bucket_of(s) for s in sizes)
    labels = ["2", "3-4", "5-9", "10+"]
    dist = "  ".join("%s:%d" % (labels[i], buckets.get(i, 0))
                     for i in range(len(SIZE_BUCKETS)))
    print("  %-6s %7d listings  %6d products   group sizes: %s"
          % (name, len(df), len(sizes), dist))


def check_split(train_df, val_df):
    """The only check that matters: no product may appear on both sides."""
    t = set(train_df["label_group"])
    v = set(val_df["label_group"])
    overlap = t & v
    print("")
    print("  products in train : %d" % len(t))
    print("  products in val   : %d" % len(v))
    print("  in BOTH           : %d   %s"
          % (len(overlap), "<-- LEAK" if overlap else "(clean)"))

    # A singleton group in validation can never be matched to anything, which
    # quietly caps your achievable F1. Worth knowing the count.
    val_sizes = group_sizes(val_df)
    singles = int((val_sizes == 1).sum())
    print("  val products with only 1 listing: %d "
          "(these can only ever match themselves)" % singles)
    return len(overlap) == 0


def _synthetic(n_groups=500, seed=0):
    """A fake dataset with the same shape, so the split logic can be proven
    before the real 34,000-row file has been downloaded."""
    rng = random.Random(seed)
    rows = []
    pid = 0
    for g in range(n_groups):
        size = rng.choice([2, 2, 2, 3, 3, 4, 5, 7, 12, 25])
        for _ in range(size):
            rows.append({
                "posting_id": "test_%d" % pid,
                "image": "%d.jpg" % pid,
                "image_phash": "%016x" % rng.getrandbits(64),
                "title": "product %d listing %d" % (g, pid),
                "label_group": 1000000 + g,
            })
            pid += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    try:
        df = load_train()
        print("loaded real train.csv")
    except FileNotFoundError as e:
        print(e)
        print("")
        print("=" * 68)
        print("Using SYNTHETIC data so the split logic can be verified now.")
        print("=" * 68)
        df = _synthetic()

    print("")
    print("total: %d listings, %d products"
          % (len(df), df["label_group"].nunique()))
    print("")
    train_df, val_df = split_by_group(df, val_fraction=0.2)
    describe(train_df, "train")
    describe(val_df, "val")
    ok = check_split(train_df, val_df)

    print("")
    print("SPLIT IS CLEAN" if ok else "SPLIT IS BROKEN - do not train on this")
