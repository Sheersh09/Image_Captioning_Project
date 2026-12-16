"""
data/prepare_data.py

Text/metadata preparation only: parses captions, runs EDA, filters
degenerate captions, splits images into train/val/test, and builds the
vocabulary. Deliberately does NOT do image feature extraction -- that lives
in data/extract_features.py, called by train.py/evaluate.py at training
time, and produces a single local feature file instead of one per image.

Pipeline:
  1. Parse captions.txt (Kaggle Flickr8k format: image,caption CSV, one row
     per caption, header row).
  2. Clean + tokenize every caption.
  3. Run EDA on the cleaned (pre-filter) captions -- length stats, caption
     truncation stat, likely-degenerate candidates, per-image caption-count
     consistency -- so the numbers behind two pipeline decisions (the
     degenerate-caption filter, and leaving training captions untruncated)
     are checkable against whatever dataset this is pointed at, not just
     trusted from a one-off manual pass on Flickr8k.
  4. Filter out known-degenerate captions (no descriptive content).
  5. Split images (not captions) into train/val/test, so no image's captions
     cross a split boundary.
  6. Build a frequency-capped Vocabulary from TRAINING captions only, save
     it to vocab.json.

The full pipeline (parsing, EDA, filtering, splitting, vocab-building) only
runs inside `main()`, behind the `if __name__ == "__main__":` guard, so
importing this module for its helpers (`clean_caption`, `create_splits`,
etc.) never re-runs that pipeline.

One deliberate exception: the module-level `kagglehub.dataset_download(...)`
call below DOES run on import, since IMAGES_DIR/CAPTIONS_FILE depend on its
return value and other files need those constants. In practice this only
touches the network on a fresh Colab runtime -- kagglehub caches the
download locally and returns instantly on later calls in the same
environment.

To switch datasets (Flickr8k -> Flickr30k), change ONLY the DATASET_NAME
constant below and re-run this file; every other file in the project is
dataset-agnostic and reads whatever vocab.json/splits.json/ this script
produces (and whatever data/extract_features.py separately produces for
image features).
"""

import csv
import json
import os
import random
import re
from collections import Counter

import kagglehub

from data.dataset import Vocabulary

# ---------------------------------------------------------------------------
# Paths. Raw images/captions come from Kaggle via kagglehub (see the module
# docstring for why that's a module-level call). DRIVE_ROOT holds the
# small, cheap-to-write artifacts this file produces -- vocab/splits/cleaned
# captions -- so those survive Colab session resets. Image FEATURES are
# handled separately by data/extract_features.py, entirely on local disk.
# Run this script (and train.py / evaluate.py) from the project root so
# `data.*` / `models.*` / `utils.*` resolve as packages, e.g.:
#   `%cd /content/drive/MyDrive/image_captioning_project`
# ---------------------------------------------------------------------------
# Overridable so the same code runs when Drive is not mounted (e.g. a Colab
# kernel driven from VS Code, where drive.mount() is unavailable).
DRIVE_ROOT = os.environ.get("CAPTION_DATA_ROOT", "/content/drive/MyDrive/image_captioning")
DATASET_NAME = "flickr8k"  # or "flickr30k"

KAGGLE_SLUGS = {
    "flickr8k": "adityajn105/flickr8k",
    "flickr30k": "adityajn105/flickr30k",  # confirmed real; same image,caption CSV format
}
KAGGLE_DATASET_PATH = kagglehub.dataset_download(KAGGLE_SLUGS[DATASET_NAME])
IMAGES_DIR = os.path.join(KAGGLE_DATASET_PATH, "Images")
CAPTIONS_FILE = os.path.join(KAGGLE_DATASET_PATH, "captions.txt")

VOCAB_PATH = os.path.join(DRIVE_ROOT, DATASET_NAME, "vocab.json")
SPLITS_PATH = os.path.join(DRIVE_ROOT, DATASET_NAME, "splits.json")
CAPTIONS_JSON_PATH = os.path.join(DRIVE_ROOT, DATASET_NAME, "captions_clean.json")

MIN_FREQ = 5
SPLIT_RATIOS = (0.8, 0.1, 0.1)  # train, val, test -- must sum to 1.0
SPLIT_SEED = 42

# EDA thresholds. EDA_MAX_LEN_THRESHOLD mirrors MAX_DECODE_LEN in
# train.py/evaluate.py -- duplicated rather than imported (this file must not
# import from train.py, which imports from this file) -- and is used only to
# report what fraction of captions would be affected by a hard length cap.
# EDA_SHORT_LEN_THRESHOLD=2 is wide enough to catch both known junk patterns
# ("a" at 1 token, "broken image" at 2) while still leaving a short, by-eye
# reviewable candidate list.
EDA_MAX_LEN_THRESHOLD = 20
EDA_SHORT_LEN_THRESHOLD = 2

# Captions carrying no descriptive content -- filtered out after cleaning so
# the model is never trained to treat these as valid target captions.
# Identified via the EDA short-candidate list, then manually reviewed.
_DEGENERATE_CAPTIONS = {"a", "broken image"}

_PUNCT_RE = re.compile(r"[^a-z\s]")


def clean_caption(raw_caption: str) -> list:
    """Lowercase, strip non-alpha characters, and tokenize a raw caption.

    Args:
        raw_caption: a single caption string, e.g. "A dog runs through grass."

    Returns:
        List of lowercase word tokens with punctuation and digits removed,
        e.g. ["a", "dog", "runs", "through", "grass"].
    """
    text = raw_caption.lower()
    text = _PUNCT_RE.sub(" ", text)  # drop punctuation/digits, keep letters+spaces
    return text.split()


def is_degenerate(tokens: list) -> bool:
    """True if a cleaned/tokenized caption has no descriptive content
    (e.g. a bare "a", or an annotator note like "broken image").

    Args:
        tokens: cleaned/tokenized caption, as returned by clean_caption.
    """
    return " ".join(tokens) in _DEGENERATE_CAPTIONS


def print_eda_summary(tokenized_captions_by_image: dict,
                       max_len_threshold: int = EDA_MAX_LEN_THRESHOLD,
                       short_len_threshold: int = EDA_SHORT_LEN_THRESHOLD) -> None:
    """Print caption-level statistics that justify pipeline decisions and
    catch dataset inconsistencies before they become downstream shape bugs.

    Covers: length stats, what fraction of captions a hard length cap would
    truncate (justifies leaving training captions untruncated), a short
    by-eye candidate list for spotting degenerate captions, and per-image
    caption-count consistency (catches a dataset swap -- e.g. Flickr30k --
    having uneven captions-per-image before that becomes a batching bug
    three files downstream).

    Run BEFORE degenerate-caption filtering, so junk captions are still
    present to report on.

    Args:
        tokenized_captions_by_image: {image_id: [tokenized_caption, ...]},
            cleaned/tokenized but NOT YET degenerate-filtered.
        max_len_threshold: caption length (tokens) above which a caption
            would be cut off if training enforced a hard cap. Mirrors
            MAX_DECODE_LEN in train.py/evaluate.py.
        short_len_threshold: caption length at or below which a caption is
            surfaced as a likely-degenerate candidate for manual review --
            informational only, does NOT drive filtering (`is_degenerate`
            does, against the fixed `_DEGENERATE_CAPTIONS` set).
    """
    all_captions = [cap for caps in tokenized_captions_by_image.values() for cap in caps]
    lengths = [len(cap) for cap in all_captions]
    total = len(all_captions)
    if total == 0:
        print("  no captions to summarize")
        return

    print(f"  total captions: {total}")
    print(f"  caption length (tokens) -- min={min(lengths)} max={max(lengths)} "
          f"mean={sum(lengths) / total:.2f}")

    over_threshold = sum(1 for length in lengths if length > max_len_threshold)
    print(f"  captions longer than {max_len_threshold} tokens: {over_threshold} "
          f"({100 * over_threshold / total:.2f}%) "
          f"-- informs the decision to leave training captions untruncated")

    short_candidates = [
        (image_id, cap) for image_id, caps in tokenized_captions_by_image.items()
        for cap in caps if len(cap) <= short_len_threshold
    ]
    print(f"  captions with <= {short_len_threshold} token(s), likely-degenerate "
          f"candidates: {len(short_candidates)}")
    for image_id, cap in short_candidates[:10]:
        print(f"    {image_id}: {' '.join(cap)!r}")
    if len(short_candidates) > 10:
        print(f"    ... and {len(short_candidates) - 10} more")

    counts_per_image = [len(caps) for caps in tokenized_captions_by_image.values()]
    count_distribution = Counter(counts_per_image)
    print(f"  captions per image -- distribution: {dict(sorted(count_distribution.items()))}")
    if len(count_distribution) > 1:
        print(f"  WARNING: inconsistent caption counts per image -- expected one "
              f"consistent value, found {len(count_distribution)} distinct counts")


def parse_captions_file(path: str) -> dict:
    """Parse the Kaggle-format captions.txt into {image_filename: [raw_caption, ...]}.

    Args:
        path: path to captions.txt, with header row and columns "image,caption".

    Returns:
        dict mapping each image filename to the list of its raw caption strings.
    """
    captions_by_image = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = row["image"].strip()
            caption = row["caption"].strip()
            captions_by_image.setdefault(image_id, []).append(caption)
    return captions_by_image


def create_splits(image_ids: list, ratios: tuple = SPLIT_RATIOS, seed: int = SPLIT_SEED):
    """Split image ids into train/val/test with a fixed seed, by IMAGE (not caption).

    Args:
        image_ids: all image filenames in the dataset.
        ratios: (train, val, test) fractions, must sum to 1.0.
        seed: RNG seed, fixed so splits are reproducible across reruns and
            across the Flickr8k/Flickr30k swap.

    Returns:
        (train_ids, val_ids, test_ids) -- three lists of image filenames,
        disjoint and covering every id in `image_ids`. Because splitting
        happens at the image level, every caption of a given image always
        ends up in the same split -- no leakage across splits.
    """
    assert abs(sum(ratios) - 1.0) < 1e-6, "split ratios must sum to 1.0"
    ids = sorted(image_ids)  # sort first so shuffling is deterministic given the seed
    rng = random.Random(seed)
    rng.shuffle(ids)

    n_total = len(ids)
    n_train = int(n_total * ratios[0])
    n_val = int(n_total * ratios[1])

    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]
    return train_ids, val_ids, test_ids


def main():
    """Run the full text/metadata-preparation pipeline end to end."""
    print(f"Parsing captions from {CAPTIONS_FILE} ...")
    raw_captions_by_image = parse_captions_file(CAPTIONS_FILE)
    print(f"Found {len(raw_captions_by_image)} images, "
          f"{sum(len(c) for c in raw_captions_by_image.values())} captions.")

    print("Cleaning + tokenizing captions ...")
    tokenized_captions_by_image = {
        image_id: [clean_caption(cap) for cap in caps]
        for image_id, caps in raw_captions_by_image.items()
    }

    print("Running EDA on cleaned (pre-filter) captions ...")
    print_eda_summary(tokenized_captions_by_image)

    print("Filtering degenerate captions ...")
    clean_captions_by_image = {}
    num_dropped = 0
    for image_id, tokenized in tokenized_captions_by_image.items():
        kept = [tok for tok in tokenized if not is_degenerate(tok)]
        num_dropped += len(tokenized) - len(kept)
        clean_captions_by_image[image_id] = kept
    print(f"  dropped {num_dropped} degenerate caption(s)")
    # Cheap insurance: with only a handful of captions dropped across
    # thousands of images, no image should ever lose all of its captions.
    # If a future dataset swap (e.g. Flickr30k) changes that, fail loudly
    # here rather than silently training on an image with zero captions.
    assert all(len(caps) > 0 for caps in clean_captions_by_image.values()), (
        "an image lost all its captions to degenerate-caption filtering -- "
        "investigate before continuing"
    )

    os.makedirs(os.path.dirname(CAPTIONS_JSON_PATH), exist_ok=True)
    with open(CAPTIONS_JSON_PATH, "w") as f:
        json.dump(clean_captions_by_image, f)

    print("Creating train/val/test splits ...")
    train_ids, val_ids, test_ids = create_splits(list(raw_captions_by_image.keys()))
    splits = {"train": train_ids, "val": val_ids, "test": test_ids}
    os.makedirs(os.path.dirname(SPLITS_PATH), exist_ok=True)
    with open(SPLITS_PATH, "w") as f:
        json.dump(splits, f)
    print(f"  train={len(train_ids)}  val={len(val_ids)}  test={len(test_ids)} images")

    print(f"Building vocabulary (min_freq={MIN_FREQ}) from TRAINING captions only ...")
    train_tokenized_captions = [
        cap for image_id in train_ids for cap in clean_captions_by_image[image_id]
    ]
    vocab = Vocabulary(min_freq=MIN_FREQ)
    vocab.build(train_tokenized_captions)
    vocab.save(VOCAB_PATH)
    print(f"  vocabulary size: {len(vocab)} tokens (incl. <pad>/<start>/<end>/<unk>)")

    print("\nData preparation complete (captions, splits, vocab).")
    print("Image features are handled separately -- see data/extract_features.py, "
          "invoked automatically by train.py / evaluate.py.")


if __name__ == "__main__":
    main()
