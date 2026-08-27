"""
dataset.py  --  turn rows of train.csv into tensors the model can eat.

WHY THIS IS A SEPARATE FILE
---------------------------
train.py and evaluate.py must preprocess images IDENTICALLY. If they drift apart
even slightly -- a different resize, a different normalisation -- the numbers the
model produces at scoring time are not the numbers it was trained to produce, and
the score silently drops for a reason you will never find.

One file, one definition, imported by both.

AUGMENTATION
------------
Only transforms that preserve PRODUCT IDENTITY are allowed. A left-right flip of a
phone case is still the same phone case, so it is safe and it teaches the model not
to care about which way a seller pointed the camera. A heavy colour shift is NOT
safe: on this dataset colour is often the only thing separating two variants of the
same item, and teaching the model to ignore it would destroy real signal.
"""

import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from split import TRAIN_IMAGES

# ImageNet statistics. These are not arbitrary -- pretrained backbones were trained
# on images normalised this way, so their features only line up if we match it.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def class_index(train_df):
    """label_group -> 0..N-1.

    The classification head needs contiguous integers, not Kaggle's arbitrary
    product ids. Sorted so the mapping is identical on every run.
    """
    classes = sorted(train_df["label_group"].unique())
    return {g: i for i, g in enumerate(classes)}, len(classes)


class ShopeeImages(Dataset):
    """Yields (image_tensor, class_index).

    frame     : a dataframe with 'image' and 'label_group' columns
    cls_idx   : mapping from class_index(); rows whose product is not in it get -1
    train     : True enables augmentation
    size      : square side length in pixels
    """

    def __init__(self, frame, cls_idx=None, train=False, size=224):
        self.files = frame["image"].tolist()
        self.labels = ([cls_idx.get(g, -1) for g in frame["label_group"]]
                       if cls_idx else [-1] * len(frame))
        self.train = train
        self.size = size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return load_image(os.path.join(TRAIN_IMAGES, self.files[i]),
                          size=self.size, train=self.train), self.labels[i]


def load_image(path, size=224, train=False):
    """One file path -> one normalised CHW tensor.

    Used by the Dataset above AND by predict.py, so a single raw image goes through
    exactly the same steps as every training image.
    """
    im = Image.open(path).convert("RGB")
    im = im.resize((size, size), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32) / 255.0

    if train and np.random.rand() < 0.5:
        x = x[:, ::-1].copy()          # horizontal flip: identity-preserving

    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))


if __name__ == "__main__":
    from split import load_train, split_by_group

    df = load_train()
    train_df, val_df = split_by_group(df, val_fraction=0.2)
    cls_idx, n_classes = class_index(train_df)

    ds = ShopeeImages(train_df, cls_idx, train=True, size=224)
    x, y = ds[0]
    print("products      : %d" % n_classes)
    print("train images  : %d" % len(ds))
    print("one sample    : %s  class %d" % (tuple(x.shape), y))
    print("pixel range   : %.2f .. %.2f  (roughly -2..2 after normalising)"
          % (x.min(), x.max()))
