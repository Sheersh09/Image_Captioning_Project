"""
utils/metrics.py

compute_bleu / compute_meteor: corpus-level caption-quality metrics.
log_epoch_metrics: append-only per-epoch CSV history (train/val loss, BLEU-4).
"""

import csv
import os

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score

CSV_HEADER = ["epoch", "train_loss", "val_loss", "val_bleu4", "train_coverage_penalty"]


def compute_bleu(references: list, hypotheses: list) -> dict:
    """Corpus-level BLEU-1, BLEU-2, BLEU-3, and BLEU-4.

    Args:
        references: list (one per image) of lists of tokenized reference
            captions, e.g. [[["a","dog","runs"], ["a","dog","plays"]], ...].
        hypotheses: list (one per image) of tokenized generated captions,
            e.g. [["a","dog","runs"], ...]. Must be the same length and
            image-order as `references`.

    Returns:
        {"bleu-1": float, "bleu-2": float, "bleu-3": float, "bleu-4": float}.
        Uses NLTK's SmoothingFunction.method4 so short generated captions
        (common early in training) don't collapse to a hard 0.0 for BLEU-3/4
        just because they lack a 3- or 4-gram match.
    """
    smoothing = SmoothingFunction().method4
    scores = {}
    for n in range(1, 5):
        weights = tuple(1.0 / n for _ in range(n))
        scores[f"bleu-{n}"] = corpus_bleu(
            references, hypotheses, weights=weights, smoothing_function=smoothing
        )
    return scores


def compute_meteor(references: list, hypotheses: list) -> float:
    """Corpus-level METEOR, averaged over per-image scores.

    NLTK only exposes a per-sentence `meteor_score` (no corpus_meteor), so
    the corpus score here is the mean of each image's best-matching-reference
    score -- the standard way this metric is reported for captioning.

    Args:
        references: same shape as in compute_bleu.
        hypotheses: same shape as in compute_bleu.

    Returns:
        Average METEOR score across all images (0.0 if there are none).
    """
    if not hypotheses:
        return 0.0
    per_image_scores = [
        meteor_score(refs, hyp) for refs, hyp in zip(references, hypotheses)
    ]
    return sum(per_image_scores) / len(per_image_scores)


def log_epoch_metrics(csv_path: str, epoch: int, train_loss: float,
                       val_loss: float, val_bleu4: float,
                       train_coverage_penalty: float = None) -> None:
    """Append one epoch's metrics as a row, writing the header first if the
    CSV doesn't exist yet.

    Args:
        train_coverage_penalty: mean attention-coverage penalty for the
            epoch (see train.py), or None if not tracked (older runs that
            don't use the coverage regularizer).
    """
    file_exists = os.path.exists(csv_path)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(CSV_HEADER)
        writer.writerow([epoch, train_loss, val_loss, val_bleu4, train_coverage_penalty])