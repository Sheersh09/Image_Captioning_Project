"""Captioning metrics.

* BLEU-1..4  n-gram precision against the references. Same NLTK settings as
             the baseline (corpus BLEU, smoothing method 4).
* METEOR     unigram matching with stemming/synonyms (NLTK), averaged per image.
* CIDEr      TF-IDF weighted n-gram similarity to the consensus of the
             references -- the metric captioning papers rank by, because it
             rewards the informative words ("retriever", "leash") over the
             common ones ("a", "the").

All functions take tokenized text:
    references: one list per image of tokenized reference captions
    hypotheses: one tokenized generated caption per image, same order
"""

from __future__ import annotations

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu


def compute_bleu(references, hypotheses) -> dict[str, float]:
    smoothing = SmoothingFunction().method4
    scores = {}
    for n in range(1, 5):
        weights = tuple(1.0 / n for _ in range(n))
        scores[f"bleu-{n}"] = corpus_bleu(references, hypotheses, weights=weights,
                                          smoothing_function=smoothing)
    return scores


def compute_meteor(references, hypotheses) -> float:
    from nltk.translate.meteor_score import meteor_score

    if not hypotheses:
        return 0.0
    return sum(meteor_score(r, h) for r, h in zip(references, hypotheses)) / len(hypotheses)


def compute_cider(references, hypotheses) -> float:
    from pycocoevalcap.cider.cider import Cider

    gts = {i: [" ".join(r) for r in refs] for i, refs in enumerate(references)}
    res = {i: [" ".join(h)] for i, h in enumerate(hypotheses)}
    score, _ = Cider().compute_score(gts, res)
    return float(score)


def compute_all(references, hypotheses, meteor: bool = True) -> dict[str, float]:
    """All metrics in one dict. METEOR needs NLTK's wordnet data; skip it with meteor=False."""
    scores = compute_bleu(references, hypotheses)
    scores["cider"] = compute_cider(references, hypotheses)
    if meteor:
        scores["meteor"] = compute_meteor(references, hypotheses)
    return scores
