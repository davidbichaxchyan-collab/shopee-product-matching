"""
model.py  --  the encoder that turns a photo into a vector, and the training-only
head that forces those vectors into a useful shape.

THE SHAPE OF THE WHOLE THING
----------------------------
    photo -> backbone -> pool -> fc -> batchnorm -> L2 normalise -> embedding
                                                                       |
                                                    ArcFace head (training only)

The head is thrown away after training. The embedding is the product.

WHY L2 NORMALISE
----------------
Every vector is forced onto the unit sphere, which makes a plain dot product equal
to cosine similarity. That is the quantity thresholded at scoring time, so the model
should be optimised in exactly that space -- not in some other space that happens to
correlate with it.

WHY BATCHNORM BEFORE THE NORMALISE, AND bias=False
--------------------------------------------------
Learned the hard way. Without them, a constant offset dominates the fc output, every
image drifts toward the same direction, and after normalising every pair of images
scores >0.95 similar. The model then "matches" everything with everything and the
score collapses to the predict-everything baseline. Batchnorm centres each dimension
across the batch and kills that shared direction.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

# backbone name -> (constructor, feature width coming out of the conv trunk)
BACKBONES = {
    "efficientnet_b0":    (tvm.efficientnet_b0,    1280),
    "resnet18":           (tvm.resnet18,            512),
    "resnet34":           (tvm.resnet34,            512),
    "resnet50":           (tvm.resnet50,           2048),
    "mobilenet_v3_large": (tvm.mobilenet_v3_large,  960),
    "convnext_tiny":      (tvm.convnext_tiny,       768),
}


def get_device(verbose=True):
    """The AMD card through DirectML, or CPU if that is unavailable."""
    try:
        import torch_directml
        dev = torch_directml.device()
        if verbose:
            print("device: %s" % torch_directml.device_name(0))
        return dev
    except Exception as e:
        if verbose:
            print("device: cpu (no DirectML: %s)" % e)
        return torch.device("cpu")


class GeM(nn.Module):
    """Generalised-mean pooling.

    Average pooling treats every location equally; max pooling keeps only the single
    strongest. GeM sits between them and learns where: p=1 is average, p->infinity is
    max. Retrieval tasks generally prefer something above 1, because the evidence that
    two products match tends to live in a few small regions (a logo, a model number)
    rather than spread evenly over the picture.
    """

    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        x = x.clamp(min=self.eps).pow(self.p)
        x = F.adaptive_avg_pool2d(x, 1)
        return x.pow(1.0 / self.p)


class Encoder(nn.Module):
    """Photo -> L2-normalised embedding of size emb_dim."""

    def __init__(self, backbone="efficientnet_b0", emb_dim=512,
                 pretrained=True, pooling="gem"):
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError("unknown backbone %r; choose from %s"
                             % (backbone, sorted(BACKBONES)))
        make, feat_dim = BACKBONES[backbone]

        net = make(weights="DEFAULT" if pretrained else None)
        # Drop whatever classifier the backbone shipped with -- we only want the
        # convolutional trunk. Different families store it under different names.
        if hasattr(net, "features"):
            self.trunk = net.features            # efficientnet, mobilenet, convnext
        else:
            self.trunk = nn.Sequential(*list(net.children())[:-2])   # resnet

        self.pool = GeM() if pooling == "gem" else nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(feat_dim, emb_dim, bias=False)
        self.bn = nn.BatchNorm1d(emb_dim)

        self.backbone_name = backbone
        self.emb_dim = emb_dim

    def forward(self, x):
        x = self.trunk(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.bn(x)
        return F.normalize(x, p=2, dim=1)

    def param_groups(self, lr_backbone, lr_head):
        """Two learning rates.

        The trunk already knows what edges, textures and objects look like -- it was
        trained on 1.2M images. Hitting it with the same learning rate as the freshly
        initialised head would wreck that knowledge in the first few batches, which
        throws away the entire reason for using a pretrained model.
        """
        trunk = list(self.trunk.parameters())
        rest = list(self.pool.parameters()) + list(self.fc.parameters()) \
            + list(self.bn.parameters())
        return [{"params": trunk, "lr": lr_backbone},
                {"params": rest, "lr": lr_head}]


class ScratchCNN(nn.Module):
    """The from-scratch model, built before any pretrained weights were used.

    Kept in the repo because runs 1-3 of this project used it, and those runs are
    the evidence for why transfer learning was adopted:

        run 1  no BatchNorm1d, margin from epoch 0   -> F1 0.0017  (collapsed)
        run 2  + BatchNorm1d, bias=False, warmup     -> F1 0.6348
        run 3  + 10 epochs holding the margin        -> F1 0.6435  (plateau)

    Against 0.6915 for ImageNet weights used with no training at all. Five conv
    blocks, each halving the resolution and doubling the channels.

    Layer names must stay exactly as they are -- checkpoints from those runs are
    loaded by these names.
    """

    def __init__(self, emb_dim=256):
        super().__init__()
        layers, c = [], 3
        for out in (32, 64, 128, 256, 512):
            layers += [nn.Conv2d(c, out, kernel_size=3, stride=2, padding=1),
                       nn.BatchNorm2d(out), nn.ReLU()]
            c = out
        self.backbone = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, emb_dim, bias=False)
        self.bn = nn.BatchNorm1d(emb_dim)

        self.backbone_name = "scratch_cnn"
        self.emb_dim = emb_dim

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.bn(x)
        return F.normalize(x, p=2, dim=1)

    def param_groups(self, lr_backbone, lr_head):
        """Nothing is pretrained here, so both rates are the same."""
        return [{"params": list(self.parameters()), "lr": lr_head}]


def load_encoder(ckpt, device=None):
    """Rebuild whichever encoder a checkpoint came from, and load its weights.

    Checkpoints written by the experiment notebook predate model.py and carry no
    'backbone' field. They are recognised by their layer names ('backbone.*' with
    a plain conv stack) rather than guessed at, so an old checkpoint can never be
    silently loaded into the wrong architecture.
    """
    state = ckpt["encoder"]
    emb_dim = ckpt.get("emb_dim", 256)

    if any(k.startswith("trunk.") for k in state):
        enc = Encoder(backbone=ckpt["backbone"], emb_dim=emb_dim,
                      pretrained=False, pooling=ckpt.get("pooling", "gem"))
    elif any(k.startswith("backbone.") for k in state):
        enc = ScratchCNN(emb_dim=emb_dim)
    else:
        raise ValueError("cannot tell which architecture this checkpoint is from; "
                         "keys start with: %s" % sorted({k.split('.')[0] for k in state}))

    enc.load_state_dict(state)
    return enc.to(device) if device is not None else enc


class ArcFace(nn.Module):
    """Training-only head. Discarded at inference.

    Plain softmax only cares about being able to separate classes -- it is satisfied
    by any arrangement where a boundary exists, including one where same-product
    vectors are spread far apart. But matching is done by cosine similarity, so what
    is actually needed is same-product vectors packed TIGHTLY together.

    ArcFace forces that by grading the model as if the correct answer were m radians
    further away than it really is. To score well anyway, the encoder has to pull
    matching photos genuinely closer.

    THE theta + m > pi CASE
    -----------------------
    cos() turns back upward past pi, so for a sample whose angle to its own class
    is already wider than pi - m, cos(theta + m) is LARGER than cos(theta) and the
    penalty silently becomes a reward -- the loss pushes that sample further away.
    The paper falls back to a straight line, cos(theta) - m*sin(m), in that region,
    which keeps the penalty monotonic. That fallback is applied below.

    It fires only on samples that are more than pi - m radians from their own class
    centre, which is rare after the first epochs. It was NOT in the code that
    produced the runs reported in results.json; those runs used the margin warm-up
    to avoid the same region instead. Reproduce the reported numbers from the
    published checkpoints, not by retraining.
    """

    def __init__(self, emb_dim, n_classes, s=30.0, m=0.50):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, emb_dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, emb, labels):
        w_norm = F.normalize(self.W, p=2, dim=1)
        cosine = F.linear(emb, w_norm)

        eps = 1e-7
        cosine_clamped = torch.clamp(cosine, -1.0 + eps, 1.0 - eps)
        theta = torch.acos(cosine_clamped)

        batch_idx = torch.arange(emb.size(0), device=emb.device)
        target_theta = theta[batch_idx, labels]
        target_cos = cosine_clamped[batch_idx, labels]

        # cos(theta + m) while theta + m <= pi; the paper's linear fallback past it.
        # At m = 0 (the warm-up epochs) cos(pi - 0) = -1, every clamped cosine is
        # above it, and this reduces to leaving the logit untouched.
        target_cosine = torch.where(
            target_cos > math.cos(math.pi - self.m),
            torch.cos(target_theta + self.m),
            target_cos - self.m * math.sin(self.m),
        )

        output = cosine.clone()
        output[batch_idx, labels] = target_cosine
        return self.s * output


class PlainHead(nn.Module):
    """Ordinary linear classifier, kept so ArcFace has something to be compared to."""

    def __init__(self, emb_dim, n_classes):
        super().__init__()
        self.fc = nn.Linear(emb_dim, n_classes)

    def forward(self, emb, labels=None):
        return self.fc(emb)


class TextEncoder(nn.Module):
    """Title -> L2-normalised embedding, mirroring the image encoder's shape.

        title -> tokens -> transformer -> mean pool -> fc -> batchnorm -> L2 norm

    Mean pooling rather than the [CLS] token because that is how e5 was trained.
    The token embedding table is frozen during training: it is 96M of e5-small's
    118M parameters, a 250,000-word lookup of which these titles touch a sliver.
    """

    def __init__(self, model_name="intfloat/multilingual-e5-small",
                 emb_dim=384, freeze_embeddings=True):
        super().__init__()
        from transformers import AutoModel
        self.bert = AutoModel.from_pretrained(model_name)
        if freeze_embeddings:
            for p in self.bert.embeddings.word_embeddings.parameters():
                p.requires_grad = False
        self.fc = nn.Linear(self.bert.config.hidden_size, emb_dim, bias=False)
        self.bn = nn.BatchNorm1d(emb_dim)
        self.backbone_name = model_name
        self.emb_dim = emb_dim

    def forward(self, ids, mask):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return F.normalize(self.bn(self.fc(pooled)), p=2, dim=1)


def load_text_encoder(ckpt_path, device=None):
    """Rebuild the fine-tuned title encoder, plus the preprocessing it was trained with.

    Returns (encoder, tokenizer, cfg). cfg carries max_len / lowercase / prefix from
    the checkpoint rather than from constants here, so inference cannot silently
    drift away from how the model was trained.
    """
    from transformers import AutoTokenizer

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    name = ck.get("model", "intfloat/multilingual-e5-small")
    enc = TextEncoder(name, emb_dim=ck.get("emb_dim", 384))
    enc.load_state_dict(ck["encoder"])
    enc.eval()
    cfg = {"max_len": ck.get("max_len", 48),
           "lowercase": ck.get("lowercase", True),
           "prefix": ck.get("prefix", "query: "),
           "epoch": ck.get("epoch"), "val_f1": ck.get("val_f1")}
    return (enc.to(device) if device is not None else enc,
            AutoTokenizer.from_pretrained(name), cfg)


def encode_titles(enc, tok, titles, cfg, device, batch=128):
    """Titles -> L2-normalised rows, using the checkpoint's own preprocessing."""
    import numpy as np

    text = [(cfg["prefix"] + (t.lower() if cfg["lowercase"] else t)) for t in titles]
    out = []
    enc.eval()
    with torch.no_grad():
        for s in range(0, len(text), batch):
            b = tok(text[s:s + batch], padding=True, truncation=True,
                    max_length=cfg["max_len"], return_tensors="pt")
            v = enc(b["input_ids"].to(device), b["attention_mask"].to(device))
            out.append(v.cpu().numpy())
    E = np.vstack(out).astype("float32")
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def margin_schedule(epoch, warmup, ramp, target_m):
    """How hard to make it, this epoch.

    Turning the margin on from epoch 0 punishes a model that has no signal yet -- the
    first run of this project started at a loss ABOVE random guessing for exactly that
    reason. So: nothing for `warmup` epochs, raise it over `ramp` epochs, then hold.
    The holding phase is where most of the learning actually happens.
    """
    if epoch < warmup:
        return 0.0
    return target_m * min(1.0, (epoch - warmup + 1) / float(ramp))


if __name__ == "__main__":
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "efficientnet_b0"
    m = Encoder(backbone=name, emb_dim=512, pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 224, 224))
    norms = out.norm(dim=1)

    assert out.shape == (2, 512), "wrong shape %s" % (tuple(out.shape),)
    assert torch.allclose(norms, torch.ones(2), atol=1e-4), "not L2-normalised"
    print("%s ok | out %s | norms %.4f %.4f | %.1fM params"
          % (name, tuple(out.shape), norms[0], norms[1],
             sum(p.numel() for p in m.parameters()) / 1e6))

    print("\nmargin schedule (warmup 3, ramp 7, target 0.5):")
    print("  " + " ".join("%.2f" % margin_schedule(e, 3, 7, 0.5) for e in range(20)))
