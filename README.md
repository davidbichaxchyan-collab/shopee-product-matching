# Shopee Product Matching

Finding listings that are **the same product** sold by different sellers, using the product
photo and the product title together.

Dataset: [Shopee — Price Match Guarantee](https://www.kaggle.com/c/shopee-product-matching)
(34,250 listings, 11,014 products, 32,412 images).

**Final system: mean F1 0.8832** on held-out products, against a free floor of 0.4600.

| | |
|---|---|
| [The problem](#the-problem) | why this is not classification |
| [The split](#the-one-decision-that-made-every-number-honest) | the decision every number depends on |
| [Results](#results) | every method against the same floor |
| [Architecture](#architecture) | what the model is |
| [Error analysis](#error-analysis) | what it still gets wrong, with pictures |
| [Running it](#running-it) | including where to get the trained weights |

---

## The problem

E-commerce sellers post the same item under different names and different photos. Given one
listing, find every other listing that is the same product.

**This is not classification.** The test set contains products that appear nowhere in
training — there is no class to predict. So the model does not learn *"which product is this"*.
It learns to turn a listing into a vector such that same-product listings land close together,
and matching becomes a distance comparison. Products it has never seen still get sensible
vectors.

**The metric** is the mean per-listing F1. For every listing you output a *set* of listings you
claim are the same product, and that set is scored against the truth. A listing always matches
itself and is always included, so the score has a **free floor of 0.4600** — every result below
is quoted against it, because a number like 0.52 sounds fine and is nearly worthless.

---

## The one decision that made every number honest

The competition's test set contains **unseen products**. So the validation set must too.

If you split rows at random, listings of the same product land on both sides. You then "find
matches" for products you trained on, score beautifully, and learn nothing — and the real test
set destroys you without explaining why.

So [`split.py`](split.py) splits by **`label_group`** (product id), never by row, and stratifies
by group size so both halves see the same mix of small and large products:

```
train    27387 listings    8811 products   group sizes: 2:5583  3-4:2113  5-9:890  10+:225
val       6863 listings    2203 products   group sizes: 2:1396  3-4:528  5-9:223  10+:56
products in BOTH : 0   (clean)
```

![dataset shape](figures/01_data_shape.png)

Nearly two thirds of products — 6,979 of 11,014, or 63% — have only **two** listings.
That fact drives everything below: it is why the floor is as high as 0.46, and why a
from-scratch model cannot get far.

---

## Results

![the journey](figures/02_journey.png)

| method | F1 | notes |
|---|---|---|
| Predict nothing (floor) | **0.4600** | free — a listing always matches itself |
| Predict everything | 0.0017 | perfect recall, useless precision |
| Random-weight CNN | **0.4600** | identical to the floor: **zero** information |
| Run 1 — from scratch, no BatchNorm | **0.0017** | collapsed (see below) |
| Run 2 — + BatchNorm, margin warm-up | 0.6348 | |
| Run 3 — + margin hold phase | **0.6435** | from-scratch ceiling |
| ImageNet MobileNetV2, **no training at all** | **0.6915** | |
| TF-IDF on titles | 0.7771 | the text baseline |
| EfficientNet-B0 fine-tuned | 0.7870 | image only |
| e5-small fine-tuned | **0.8272** | text only — **best single signal** |
| image + TF-IDF | 0.8588 | best before the text model was fine-tuned |
| **image + fine-tuned e5** | **0.8832** | **final system** — precision 0.909, recall 0.909 |

> **Canonical reporting numbers:** use the published epoch-19 text checkpoint for every README,
> report and presentation claim: text F1 **0.8272** and final image+e5 F1 **0.8832** (precision
> **0.909**, recall **0.909**). `colab_finetune_text.ipynb` contains outputs from a later stochastic
> reproducibility run that reached 0.8305; those weights were not used to compute the published
> fusion result and must not be mixed with it.

All measured on the same split, seed 0. Every number is stored in
[`results.json`](results.json) with the command that reproduces it.

![precision and recall](figures/03_precision_recall.png)

### The final model

EfficientNet-B0 pretrained on ImageNet, GeM pooling, 512-d embedding, ArcFace
(`s=30, m=0.5`, margin off for 2 epochs then ramped over 5), 224px, 15 epochs, backbone at
`1e-4` and new layers at `1e-3`.

| epoch | 1 | 4 | 6 | 9 | 11 | **13** | 15 |
|---|---|---|---|---|---|---|---|
| F1 | 0.7409 | 0.7665 | 0.7786 | 0.7842 | 0.7867 | **0.7870** | 0.7861 |

It passes the text baseline at **epoch 6** and converges by epoch 11 — epochs 11, 13 and 15 sit
at 0.7867 / 0.7870 / 0.7861, within noise of one another, so picking epoch 13 is not
cherry-picking.

**Four epochs of the pretrained model (0.7665) already beat twenty epochs of the from-scratch
one (0.6435).**

### Combining the two — the final system

The image model and the title model fail on **different** listings, which is the only reason
combining them helps. The image model's remaining misses are things like `"Nota live 100K"` vs
`"NOTA LIVE 100k"` — a floor stacked with bundled shirts photographed against a branded banner —
where the titles are nearly identical and the text side gets them for free.

Every threshold is searched **jointly**, never one signal at a time
([`fusion.py`](fusion.py)):

| rule | F1 | cut-offs | precision | recall |
|---|---|---|---|---|
| **image OR e5** | **0.8832** | 0.50 / 0.50 | 0.909 | 0.909 |
| image OR word OR char (TF-IDF era) | 0.8588 | 0.45 / 0.40 / 0.55 | 0.896 | 0.882 |
| image OR (word AND char) | 0.8587 | 0.45 / 0.30 / 0.45 | 0.901 | 0.877 |
| image AND text | 0.8094 | 0.25 / 0.15 / 0.30 | 0.884 | 0.818 |

Recall rises from 0.765 (image alone) and 0.812 (e5 alone) to **0.909**.

**Requiring both signals to agree is the wrong rule.** The intersection scores 0.8094 — better
than the image model on its own, but 0.074 below the union and below the text model alone. To
salvage recall the search has to loosen every cut-off (0.25 / 0.15 / 0.30), which then costs
precision as well. Two signals that fail on different listings want OR, not AND.

**Every cut-off is tighter inside a union**, because a union only ever *adds* matches:

```
each signal's own best cut-off   0.40 / 0.25 / 0.45  ->  0.8070
searched jointly                 0.45 / 0.40 / 0.55  ->  0.8588
                                                         ------
cost of tuning in isolation                              0.0517
```

The same trap appeared on the word-vs-char baseline where it cost 0.013; with three signals it
costs 0.0517 — more than half of the entire fusion gain.

### Then the text model was fine-tuned, and TF-IDF stopped earning its place

`e5-small` fine-tuned with ArcFace on the 8,811 training products
([`colab_finetune_text.ipynb`](colab_finetune_text.ipynb), ~30 s/epoch on a Colab T4) scores
**0.8272** on its own — better than the image model, and **+0.0858** over the same model frozen
(0.7414).

Adding it to the fusion:

| combination | F1 | thresholds searched |
|---|---|---|
| image + word + char | 0.8588 | 3,168 |
| image + word + char + **e5** | 0.8833 | 34,848 |
| **image + e5 only** | **0.8832** | 121 |

**Keeping TF-IDF is worth +0.0002 — nothing.** (The table rounds to four places; the
gap is smaller than that rounding.) It is not that TF-IDF hurts; it is that the
fine-tuned text model has absorbed everything TF-IDF was contributing, so the extra signal finds
no matches the other two miss. The joint search says as much on its own: it pushes the TF-IDF
cut-offs out to 0.75 and 0.80, which is the search switching them off.

And the 0.0002 is not even a real lead. The four-signal rule searched **288 times more
threshold combinations** than the two-signal one on the same 6,863 listings. Winning by 0.0002
after 34,848 attempts is what overfitting a validation set looks like, not a better system. So
the final system is **two models, not three signals** — the simpler one, chosen on the evidence
rather than despite it.

That is worth stating plainly: **TF-IDF was the right thing to build first and the right thing
to retire.** For most of this project it was the strongest signal and every other number was
quoted against it.

Two details from the fine-tuning worth keeping:

- **The margin is what earned the gain.** While `m=0` the score sat at **0.79–0.81**; as the margin
  ramped to 0.5 it rose past 0.82. ArcFace's angular margin is worth about **+0.03** here, and both
  runs agree on that. Both also converge at **epoch 9** — the remaining 19 epochs moved nothing.
- **The two runs disagree about epoch 1, and that is worth knowing.** The original run hit 99.18%
  training accuracy with loss 0.04 in a single pass, then got *worse* on validation over epochs
  2–4 — the same lesson as image run 1. The committed re-run instead starts at 13.72% and loss
  7.76 and climbs. Same code, same data, different seed: how fast the ArcFace head collapses onto
  the training classes is not stable run to run. What *is* stable is where validation ends up, and
  that the head's accuracy says nothing useful about it — which was the point either way.

> **The published checkpoint** records `val_f1 = 0.8216`, measured on the Colab threshold grid,
> which had no 0.45 step. Re-scored locally on the finer grid the same weights give **0.8272** —
> same model, same split; a coarser grid simply missed the optimum by 0.005. The notebook's grid
> now includes 0.45.
>
> **The outputs committed in the notebook are from a later re-run**, kept so the notebook shows a
> clean top-to-bottom execution. Training is stochastic and that run landed elsewhere: best epoch
> **9**, scoring **0.8305**. It is a marginally better model — but every number in this README,
> including the 0.8832 headline, was measured against the **epoch-19 checkpoint published in the
> release**, and that is the one `predict.py` loads. Swapping in the new weights would mean
> re-measuring the fusion, the error analysis and the catalogue-scaling table to gain 0.003 on a
> single signal. The published checkpoint stays; the notebook simply shows that the recipe
> reproduces.

### What each decision was actually worth

| | |
|---|---|
| fine-tuning the image model (vs frozen ImageNet) | **+0.0955** |
| fine-tuning the text model (vs frozen e5-small) | **+0.0858** |
| fusing image with the fine-tuned text model | **+0.0560** |
| tuning the fusion jointly rather than separately | **+0.0517** |
| lowercasing titles before the text model | **+0.0422** |
| eleven extra from-scratch training epochs | +0.0087 |

Note the last row against the rest. Every large gain came from a **decision**, not from more
training.

### The baseline came first, on purpose

[`baseline_tfidf.py`](baseline_tfidf.py) matches titles by counting words — no GPU, no
training, one minute. It scores **0.7771**. Without it, "our model got 0.65" would sound like
success.

Two findings worth keeping:

- Word n-grams (0.7593) and character n-grams (0.7702) **fail differently** — word matching dies
  on spelling variants (`silicon`/`silikon`), character matching dies on short titles. Their
  union beats both.
- **Tuning them separately makes the combination worse.** Individually the best cut-offs are
  0.25 and 0.45; inside the union the best pair is 0.30 / 0.50. Using the individual optima
  costs 0.013 F1, because a union only ever *adds* matches and therefore needs tighter parts.

### Run 1 failed loudly, and it was the most useful result

The first from-scratch model reached **99.5% training accuracy** and scored **0.0017** —
identical to predicting that everything matches everything.

Every photo came out as almost the same vector. All 6,863 validation pairs scored above 0.95
similar, so every threshold returned the same score. The training loss stalled at 6.38 where
random guessing is `ln(8811) = 9.08`, meaning the model put only ~0.17% probability on the right
answer while still ranking it first — enough to win `argmax`, nowhere near enough to threshold.

Two causes, both fixed in run 2:

1. **No `BatchNorm1d`, and a bias on the final layer.** A constant offset dominated the output,
   so every vector drifted toward the same direction. Adding BatchNorm and `bias=False` took mean
   pairwise similarity from **0.999 to 0.046**.
2. **The ArcFace margin was on from epoch 0.** Epoch-1 loss was **13.48 — worse than random**:
   the margin was punishing a model that had no signal yet. Run 2 holds the margin at 0 for the
   first epochs, then ramps it.

**The lesson: training accuracy measured the head that gets thrown away, not the embedding.**

### Run 3 found the ceiling

Run 3 added a hold phase — the margin reaches its target, then stays there. That phase is where
learning happened: training error 7.34 → 3.07, accuracy 24.7% → 56.5%.

But scoring every second checkpoint:

| epoch | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|
| F1 | 0.6355 | 0.6399 | 0.6397 | 0.6427 | 0.6435 | 0.6435 |

Ten more epochs halved the training error and moved the real score by **+0.008**. That is
overfitting, caused by having roughly **3 photos per product**. More epochs cannot fix it.

Those runs are reproduced end to end, with outputs, in
[`experiments.ipynb`](experiments.ipynb).

### Transfer learning, measured rather than assumed

Same architecture, same code, same data, **no training in either case** — only the weights
differ:

| weights | similarity, true pairs | similarity, other pairs | gap | F1 |
|---|---|---|---|---|
| random | 0.956 | 0.945 | +0.011 | **0.4600** (= the floor) |
| ImageNet | 0.671 | 0.262 | **+0.409** | **0.6915** |

A random network scores *exactly* the do-nothing floor: it carries no information at all. The
same network with borrowed weights, still untrained, beats a from-scratch model that trained for
two hours. Not because the architecture is wrong — because ImageNet had 1.2 million photos and
this dataset gives three per product.

### Does that number survive a bigger catalogue?

A score is only meaningful for the search space it was measured on. 0.8832 comes from searching
6,863 listings; the real test set is far larger, and every extra listing is another chance to
clear the threshold by accident.

The training half contains 27,387 listings whose products appear **nowhere** in validation, so
any match to one of them is a false positive by construction — perfect distractors. Scoring stays
on the same 6,863 validation listings; only the pool they may retrieve from grows
([`scale_test.py`](scale_test.py)):

| catalogue | distractors | photo, re-tuned | photo, **held** | final system, re-tuned | final system, **held** |
|---|---|---|---|---|---|
| 6,863 | 0 | 0.7870 | 0.7870 | **0.8832** | **0.8832** |
| 9,863 | 3,000 | 0.7705 | 0.7652 | 0.8636 | 0.8597 |
| 13,863 | 7,000 | 0.7562 | 0.7416 | 0.8438 | 0.8330 |
| 19,863 | 13,000 | 0.7371 | 0.7110 | 0.8223 | 0.7990 |
| 26,863 | 20,000 | 0.7255 | 0.6843 | 0.8040 | 0.7672 |
| **34,250** | **27,387** | 0.7146 | **0.6589** | 0.7897 | **0.7402** |

**Two columns, and the second one is the honest one.** *Re-tuned* picks the best cut-off at every
catalogue size, which assumes you get to look at the answers again each time the catalogue grows.
*Held* keeps the cut-off where the small catalogue put it — the only thing you can actually do,
because a growing catalogue does not arrive with labels.

The gap is not small. Five times the catalogue costs the photo model **0.0724 if you may re-tune
and 0.1281 if you may not** — 9.2% against 16.3%. An earlier version of this README quoted only
the first number and called it graceful degradation. Not being able to re-tune costs **0.0557 F1
at full scale**, which is larger than the entire gain from fusing the two models.

The best cut-off does move correctly — 0.40 → 0.50 for the photo, 0.50/0.50 → 0.55/0.65 for the
fused system. More listings means more near-misses above any fixed line, so the right response is
to tighten. That is precisely *why* holding it fixed costs so much.

**Fusion does not make the system more robust to catalogue growth. It makes it start higher and
stay higher.** Held fixed, the fused system loses 0.1430 where the photo model loses 0.1281 — but
it ends at 0.7402 against the photo model's 0.6589.

**Caveat, stated plainly:** every threshold in this project is chosen by looking at validation
scores, so the true unseen number sits below the one reported. The held column bounds the cost of
that honestly; it is not a substitute for a third, untouched split, which is what this project
would add next.


---

## Error analysis

Regenerate any of this with [`error_analysis.py`](error_analysis.py), which saves every example
below as a labelled image pair.

### What changed between the two image models

|  | from-scratch (0.6435) | EfficientNet-B0 (0.7870) |
|---|---|---|
| best cut-off | 0.55 | 0.40 |
| precision | 0.971 | 0.913 |
| recall | 0.540 | **0.765** |
| false alarms | 418 | 1,853 |
| **missed matches** | **12,656** | **6,777** |
| ratio | 30 misses : 1 false alarm | 3.7 : 1 |

The from-scratch model almost never lied — it just stayed quiet, finding barely half the
matches. The pretrained model **halved the misses** and paid for it with 4.4× more false alarms.
That trade is worth making: F1 went from 0.6435 to 0.7870.

### What the from-scratch model got wrong

**Real photo vs marketing poster.** `figures/v3_ep20_fn_3.png`, similarity −0.232: the same
flexible sink tap, once as a seller's photo on a wooden table, once as the manufacturer's
advertising banner with a huge logo, "SUPER SALE" and crossed-out prices. It was comparing a
photo to a poster.

**Ground truth groups things that genuinely look different.** `figures/v3_ep20_fn_2.png`,
similarity −0.232: `"Pediasure complete vanilla 400gr"` and `"Pediasure Coklat 400gr"` share a
product id, but one is a blue tin stacked on a shop shelf and the other a purple tin in a studio
shot. The model is arguably visually right and the label disagrees.

### What the image model still gets wrong

The poster-vs-photo cases are largely fixed. What remains is different:

**Catalogue image vs styled photo.** `figures/effb0_224_ep13_fn_1.png`, similarity −0.181: cloth
masks, one as a colour chart with 19 labelled swatches, the other as a lifestyle shot of packets
fanned out beside a plant.

**Bulk shot vs single-item shot.** `figures/effb0_224_ep13_fn_2.png`, similarity −0.170: a
wholesale t-shirt order, one photo showing hundreds of bundled shirts stacked on a floor, the
other a branded "KAOSKU" banner with shirts on hangers.

**The key observation:** in both cases the titles are nearly identical —
`"Nota live 100K"` vs `"NOTA LIVE 100k"`, `"MASKER KAIN 3 LAPIS…"` vs
`"Masker Kain Masker Tali Masker Hijab"`. **The image model's remaining misses are exactly the
cases text solves trivially**, which is the argument for combining them, taken from the model's
own errors rather than from theory.

### What the FINAL system gets wrong

Re-run against the fusion (`photo >= 0.50 OR title >= 0.50`), which also reports *which* signal
caused each mistake:

```
                        false positives    missed matches
image only (0.40)            1,853             6,777
fusion (0.50/0.50)           2,667             2,338
```

Misses cut by **66%** for a 44% rise in false alarms — that trade is the whole reason to fuse.

**The title is now overwhelmingly the main source of false positives**: it fired on 2,297 of the
2,667, the photo on only 686 (316 on both). A complete flip from the image-only picture, and a
direct consequence of how sellers write titles.

**All three worst false positives are byte-identical titles.**
`figures/effb0_224_ep13_fusion_fp_1.png` — two listings both titled
`"Koko syubbanul muslimin koko azzahir koko baju"`, one showing a grid of white shirts and the
other a grid of grey and black shirts. Same shirt line, different colourways, labelled as
different products. Sellers copy-paste each other's titles, so the text signal has literally
nothing to separate them.

**All three worst misses are labelling errors.** Each scores *negative* on both signals, and all
three were opened:

| figure | listing A | listing B |
|---|---|---|
| `..._fusion_fn_1.png` | `"Kaos (AA) Azmi Askandar"` — a women's T-shirt promo | `"SCUBA PREMIUM ANTI AIR MASKER"` — a man in a face mask |
| `..._fusion_fn_2.png` | `"MS GLOW"` whitening skincare set | `"BOGOTA SKINCARE Night cream"` — a different brand |
| `..._fusion_fn_3.png` | `"Nazilla Azalea Bordir"` embroidered khimar | `"Jilbab serut Kombinasi/Jokowi"` plain ribbed hijabs |

Three different products in each row, sharing a `label_group`. That is not a model failure.

The pattern across both categories: **the errors that remain are increasingly ones the labels
themselves cannot support.**

### The mistakes neither model can fix

`figures/effb0_224_ep13_fp_1.png`, similarity 1.000: both listings use the **byte-identical
image file** (`f42a18302339c01ca82a91eaff2ae702.jpg` on both sides) but carry different product
labels. Measured rarity: 3 listings in validation (0.04%), 130 dataset-wide (0.4%). Rare — but it
tops the false-positive list for *both* image models, because identical files score exactly 1.000.
The most confident mistakes are the unfixable ones.

---

## Architecture

```
photo ──► backbone ──► GeM pool ──► Linear ──► BatchNorm ──► L2 normalise ──► embedding
          (pretrained)                                                            │
                                                       ArcFace head (training only)
```

The head is discarded after training; the embedding is the product. The title model
([`model.py`](model.py) `TextEncoder`) mirrors it exactly — transformer, mean pool, Linear,
BatchNorm, L2 normalise — so the two produce vectors of the same kind and a cosine threshold
means the same thing on both.

- **L2 normalise** puts every vector on the unit sphere, so a dot product *is* cosine
  similarity — the model is optimised in exactly the space it is scored in.
- **GeM pooling** sits between average and max pooling and learns where to look. Matching
  evidence is usually in small regions — a logo, a model number — not spread evenly.
- **ArcFace** grades the model as if the correct answer were `m` radians further away than it is.
  Plain softmax only needs a separating boundary and tolerates same-product vectors being spread
  wide; ArcFace forces them tightly together, which is what a cosine threshold needs.
  Past `theta = pi - m` the cosine turns back upward and the penalty would become a reward, so
  the paper's linear fallback is applied there — see `ArcFace` in [`model.py`](model.py).
- **Two learning rates** — `1e-4` for the pretrained trunk, `1e-3` for the new layers. The trunk
  took weeks on 1.2M images; training it at the head's rate destroys that in the first batches.
  The title model uses `2e-5` on its trunk: transformers are more fragile still.

Backbones available in [`model.py`](model.py): `efficientnet_b0`, `resnet18/34/50`,
`mobilenet_v3_large`, `convnext_tiny`, plus `ScratchCNN` (the from-scratch model from runs 1–3,
kept so those results stay reproducible).

Measured on an AMD RX 6600 XT via DirectML, 224px, batch 32 (compute only). Parameter counts and
top-1 are the published ImageNet figures; seconds per batch are measured here:

| backbone | params | s / batch | ImageNet top-1 |
|---|---|---|---|
| resnet18 | 11.7M | 0.18 | 69.8% |
| mobilenet_v3_large | 5.5M | 0.28 | 74.0% |
| **efficientnet_b0** | **5.3M** | **0.51** | **77.7%** |
| resnet34 | 21.8M | 0.49 | 73.3% |
| resnet50 | 25.6M | 0.71 | 76.1% |
| convnext_tiny | 28.6M | 1.49 | 82.5% |

EfficientNet-B0 was chosen for the best features per parameter. Parameter count matters here
because **overfitting is the binding constraint**, not capacity — run 3 proved that.

---

## Running it

Requires Python 3.10. The base [`requirements.txt`](requirements.txt) is portable across CPU,
CUDA and macOS. Windows users training on an AMD GPU through DirectML should use the separate
[`requirements-directml.txt`](requirements-directml.txt).

```bash
pip install -r requirements.txt
```

Windows + AMD DirectML:

```bash
pip install -r requirements-directml.txt
```

Download the dataset from the
[competition page](https://www.kaggle.com/c/shopee-product-matching/data) and unzip it. Either put
it in the repository's ignored `data/` directory or set `SHOPEE_DATA_DIR` without editing code:

```bash
export SHOPEE_DATA_DIR=/path/to/shopee-product-matching   # macOS/Linux
```

```powershell
$env:SHOPEE_DATA_DIR='C:\path\to\shopee-product-matching'  # Windows PowerShell
```

### Getting the trained models

Training the image model takes about three hours on an RX 6600 XT, so the two checkpoints are
published rather than assumed. Both are attached to the
[latest release](../../releases/latest):

| file | size | needed by | where to put it |
|---|---|---|---|
| `effb0_224_ep13.pt` | 105 MB | `evaluate.py`, `fusion.py`, `scale_test.py`, `predict.py`, `error_analysis.py` | anywhere — pass `--ckpt` / `--image-ckpt` |
| `e5_arcface.pt` | 450 MB | `predict.py`, `scale_test.py --text-ckpt`, `error_analysis.py --text-ckpt` | the repository folder, or pass `--text-ckpt` |
| `e5_val_embeddings.npy` + `e5_val_pids.txt` | 10 MB | `fusion.py` | the repository folder |

Both checkpoints store their weights on **CPU**, so they load on any machine — CUDA, CPU-only,
or DirectML — without the AMD stack installed. (An earlier upload of the image model had its
tensors saved on the DirectML device and could not be opened without `torch-directml`; the
weights are unchanged, only where they were saved from.)

Every script takes a path argument, so nothing has to be edited. `predict.py` also accepts
`SHOPEE_IMAGE_CKPT` and `SHOPEE_TEXT_CKPT`; explicit arguments still take precedence:

```bash
python fusion.py --ckpt /path/to/effb0_224_ep13.pt
python predict.py --image-ckpt /path/to/effb0_224_ep13.pt --text-ckpt /path/to/e5_arcface.pt --title "..."
```

`fusion.py` checks that `e5_val_pids.txt` matches the split it just computed and refuses to run
if the rows do not line up, so a silently mismatched export cannot produce a plausible number.
Without the `.npy` it still runs, but reports the image + TF-IDF system (0.8588) rather than the
final one — it says so when it does.

### The checks worth running first

**The split is clean** (runs on synthetic data if the dataset is absent):
```bash
python split.py
```

**The scorer is correct** (hand-computed self-tests):
```bash
python metrics.py
```

**The text baseline** (~1 minute, no GPU, no checkpoints):
```bash
python baseline_tfidf.py
```

### Everything else

**Train:**
```bash
python train.py --backbone efficientnet_b0 --img-size 224 --epochs 15
```

**Score every saved epoch:**
```bash
python evaluate.py --all
```

**The final system, and every fusion rule:**
```bash
python fusion.py --ckpt C:/ml/shopee-runs/effb0_224_ep13.pt --verify
```

**Does it survive a bigger catalogue:**
```bash
python scale_test.py --ckpt C:/ml/shopee-runs/effb0_224_ep13.pt --text-ckpt e5_arcface.pt
```

**See what it got wrong** — the image model alone, then the final system. The cut-offs default
to the tuned ones (0.40 alone, 0.50/0.50 with a title model), so neither needs a flag:
```bash
python error_analysis.py
```
```bash
python error_analysis.py --text-ckpt e5_arcface.pt
```

**Predict on one new item** — both models, at the tuned cut-offs:
```bash
python predict.py --catalogue val --image path/to/photo.jpg --title "BOLDe Super Cook Less Sugar"
```

`--catalogue val` reproduces the reported 6,863-listing validation demo. For real catalogue
search, build an index over all 34,250 listings instead:

```bash
python predict.py --build-index --catalogue full \
  --image-ckpt /path/to/effb0_224_ep13.pt --text-ckpt /path/to/e5_arcface.pt
```

The cache records whether it was built from `val` or `full` and is rebuilt automatically when
the requested catalogue changes. The jointly tuned 0.50/0.50 cut-offs are kept in both modes;
the catalogue-scaling experiment above reports the honest held-threshold full-catalogue F1 of
0.7402 rather than presenting the validation F1 as production performance.

```
searching 6863 listings
  catalogue: val (held-out validation)
  photo : 31cd5982e9189af7ee1b56eb244a3ea3.jpg
  title : BOLDe Super Cook Less Sugar
========================================================================

  BY PHOTO  (confident above 0.50)
    1. 0.814  BOLDE SUPER COOK LESS SUGAR

  BY TITLE  (confident above 0.50)
    1. 1.000  Bolde Super Cook Less Sugar
    2. 1.000  BOLDE SUPER COOK LESS SUGAR

------------------------------------------------------------------------
  RESULT: 2 matching listing(s).
          1 confirmed by BOTH photo and title.
    [photo+title ] BOLDE SUPER COOK LESS SUGAR
    [title       ] Bolde Super Cook Less Sugar
------------------------------------------------------------------------
```

That product has exactly three listings, so both true matches were found with nothing spurious —
and the complementarity is visible: the photo found one, the title found two, the union got both.
`--top-k` limits only how many are printed per signal; the result always counts every listing
above the cut-off, so a product with thirty listings is not silently truncated to ten.

Either argument works alone. The first run embeds the catalogue once and caches it; after that a
query takes a few seconds, nearly all of which is loading the model weights. The preprocessing is
read out of the checkpoints themselves — `max_len`, lowercasing and the `"query: "` prefix — so
inference cannot drift from how the models were trained, and the cache records which checkpoints
built it so a stale one is rebuilt rather than silently searched.

---

## Repository

| file | what it does |
|---|---|
| [`split.py`](split.py) | loads the CSV and splits by product — the file that keeps the scores honest |
| [`dataset.py`](dataset.py) | photo loading and preprocessing, shared by training and scoring so they cannot drift |
| [`metrics.py`](metrics.py) | the competition score, with hand-computed self-tests |
| [`model.py`](model.py) | image and title encoders, GeM pooling, ArcFace, margin schedule, checkpoint loading |
| [`train.py`](train.py) | fine-tuning the image model |
| [`evaluate.py`](evaluate.py) | threshold sweep with precision and recall — the only meaningful number |
| [`error_analysis.py`](error_analysis.py) | finds and saves the actual mistakes |
| [`text_model.py`](text_model.py) | pretrained sentence models on the titles, frozen — the comparison that chose e5 |
| [`fusion.py`](fusion.py) | **combines image and text — the final system** |
| [`scale_test.py`](scale_test.py) | checks whether the score survives a larger search space |
| [`baseline_tfidf.py`](baseline_tfidf.py) | the text baseline, 0.7771 |
| [`predict.py`](predict.py) | inference on a single new photo or title |
| [`make_figures.py`](make_figures.py) | the graphs above |
| [`results.json`](results.json) | every measured number, with the command that reproduces it |
| [`experiments.ipynb`](experiments.ipynb) | the from-scratch runs 1–3, with outputs |
| [`colab_finetune_text.ipynb`](colab_finetune_text.ipynb) | fine-tuning the title model on a Colab T4 |
| [`requirements.txt`](requirements.txt) | portable CPU/CUDA/macOS dependencies |
| [`requirements-directml.txt`](requirements-directml.txt) | optional Windows/AMD DirectML dependency layer |
| [`LICENSE`](LICENSE) | MIT for the code; the dataset has its own terms |

The dataset and model checkpoints are excluded by [`.gitignore`](.gitignore); checkpoints are
written outside the repository directory and published with the release.
