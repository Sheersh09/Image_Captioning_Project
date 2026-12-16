"""Caption text normalisation.

This is deliberately the same cleaning the LSTM baseline uses
(`baseline/data/prepare_data.py`): lowercase, drop anything that is not a
letter or whitespace, split on whitespace. Scoring every model on the same
normalised text is what makes the BLEU/METEOR/CIDEr numbers comparable.
"""

import re

_PUNCT_RE = re.compile(r"[^a-z\s]")

# Annotator junk found in Flickr8k during the baseline's EDA.
DEGENERATE_CAPTIONS = {"a", "broken image"}


def clean_caption(raw_caption: str) -> list[str]:
    """Lowercase, strip non-letters and tokenize.

    >>> clean_caption("A dog runs through the grass.")
    ['a', 'dog', 'runs', 'through', 'the', 'grass']
    """
    text = _PUNCT_RE.sub(" ", raw_caption.lower())
    return text.split()


def is_degenerate(tokens: list[str]) -> bool:
    """True for captions with no descriptive content (e.g. "broken image")."""
    return " ".join(tokens) in DEGENERATE_CAPTIONS


def to_training_text(raw_caption: str) -> str:
    """Text the model is trained to produce: cleaned, single-spaced, lowercase.

    Training on the same normalised form we score on means the model is not
    penalised for punctuation or capitalisation it was never asked to match.
    """
    return " ".join(clean_caption(raw_caption))
