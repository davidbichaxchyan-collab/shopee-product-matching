"""
text_model.py  --  turn product titles into vectors, using a pretrained model.

    python text_model.py                      # score the default model
    python text_model.py --compare            # several models side by side
    python text_model.py --ablate             # does lowercasing actually help?

WHY A PRETRAINED TEXT MODEL AT ALL
----------------------------------
baseline_tfidf.py already scores 0.7771 by counting words, and it needs no model.
But word counting only matches titles that share literal characters. It cannot know
that "Toples" and "Jar" are the same thing, or that "Kran" and "Keran" are a typo
apart in meaning rather than in spelling. A model that has read a lot of Indonesian
can.

Whether that is worth anything here is a question, not an assumption -- which is why
this file reports the number rather than asserting it.

THE LOWERCASE DECISION
----------------------
25.6% of Shopee titles are mostly UPPERCASE. The multilingual tokenizer is
case-sensitive and has mostly seen lowercase, so it shreds them:

    MASKER KAIN 3 LAPIS ...  ->  MAS KER  K AIN  3  LA PIS ...    (15 pieces)
    masker kain 3 lapis ...  ->  masker  kain  3  la pis  ...     ( 9 pieces)

Across 4,000 titles that is 12.2% fewer pieces, and the pieces that remain are real
words instead of fragments. Hence lowercase=True by default -- and --ablate measures
whether that guess was actually worth anything.
"""

import argparse
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning,
                        module="transformers.tokenization_utils_base")

from split import load_train, split_by_group
from metrics import true_matches, baseline_self_only
from evaluate import sweep, report, TFIDF_REF

# Small and fast; its 250k-word vocabulary is most of its size, not its compute.
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

MODELS = {
    "minilm":    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "mpnet":     "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "distiluse": "sentence-transformers/distiluse-base-multilingual-cased-v2",
    "labse":     "sentence-transformers/LaBSE",
    "e5-small":  "intfloat/multilingual-e5-small",
    "e5-base":   "intfloat/multilingual-e5-base",
}

# The e5 family was trained with an instruction prefix on every input and scores
# noticeably worse without it. Everything else takes the raw text.
PREFIX = {"intfloat/multilingual-e5-small": "query: ",
          "intfloat/multilingual-e5-base": "query: "}

# Sentence-model similarities sit higher than TF-IDF's, so the grid reaches further up.
GRID = [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
        0.85, 0.90, 0.925, 0.95, 0.975]


def embed_titles(titles, model_name=DEFAULT_MODEL, lowercase=True, batch=128,
                 device="cpu", verbose=True):
    """Titles -> L2-normalised rows. No training, no labels used."""
    from sentence_transformers import SentenceTransformer

    text = [t.lower() for t in titles] if lowercase else list(titles)
    prefix = PREFIX.get(model_name, "")
    if prefix:
        text = [prefix + t for t in text]
    t0 = time.time()
    model = SentenceTransformer(model_name, device=device)
    E = model.encode(text, batch_size=batch, convert_to_numpy=True,
                     normalize_embeddings=True, show_progress_bar=False)
    if verbose:
        print("  %s | %d titles -> %d dims in %.0fs%s"
              % (model_name.split("/")[-1], len(text), E.shape[1],
                 time.time() - t0, "" if lowercase else "  (NOT lowercased)"))
    return E.astype(np.float32)


def score(E, pids, truth, floor, name, verbose=True):
    rows, best, _ = sweep(E, pids, truth, GRID)
    if verbose:
        report(rows, best, floor, name)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-lowercase", action="store_true")
    ap.add_argument("--compare", action="store_true", help="score every model in MODELS")
    ap.add_argument("--ablate", action="store_true", help="lowercase on vs off")
    ap.add_argument("--device", default="cpu",
                    help="cpu is fine: these titles are short and there are only 6,863")
    ap.add_argument("--val-fraction", type=float, default=0.2)
    args = ap.parse_args()

    df = load_train()
    _, val = split_by_group(df, val_fraction=args.val_fraction)
    titles = val["title"].astype(str).tolist()
    pids = val["posting_id"].tolist()
    truth = true_matches(val)
    floor = baseline_self_only(truth)
    print("validation: %d listings, %d products | floor %.4f | TF-IDF %.4f\n"
          % (len(val), val["label_group"].nunique(), floor, TFIDF_REF))

    if args.ablate:
        print("DOES LOWERCASING HELP?  (same model, only the preprocessing changes)\n")
        out = []
        for lower in (False, True):
            E = embed_titles(titles, args.model, lowercase=lower, device=args.device)
            best = score(E, pids, truth, floor,
                         "lowercased" if lower else "as-is", verbose=False)
            out.append((lower, best))
            print("  %-14s F1 %.4f  (cut-off %.2f, precision %.3f, recall %.3f)\n"
                  % ("lowercased" if lower else "as-is", best[1], best[0], best[2], best[3]))
        d = out[1][1][1] - out[0][1][1]
        print("  lowercasing is worth %+.4f F1" % d)
        return

    if args.compare:
        print("%-12s %-9s %-9s %-10s %-8s" % ("model", "F1", "cut-off", "precision", "recall"))
        print("-" * 52)
        for key, name in MODELS.items():
            try:
                E = embed_titles(titles, name, lowercase=not args.no_lowercase,
                                 device=args.device, verbose=False)
                best = score(E, pids, truth, floor, key, verbose=False)
                print("%-12s %-9.4f %-9.2f %-10.3f %-8.3f"
                      % (key, best[1], best[0], best[2], best[3]))
            except Exception as e:
                print("%-12s FAILED: %s" % (key, str(e).split("\n")[0][:44]))
        print("\nfloor %.4f | TF-IDF %.4f" % (floor, TFIDF_REF))
        return

    E = embed_titles(titles, args.model, lowercase=not args.no_lowercase, device=args.device)
    print()
    score(E, pids, truth, floor, args.model.split("/")[-1])


if __name__ == "__main__":
    main()
