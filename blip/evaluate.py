"""Score a BLIP model on the Flickr8k test split.

    python evaluate.py --data <flickr8k folder> --out results/zero_shot --prompt "a picture of"
    python evaluate.py --data <flickr8k folder> --model <checkpoint> --out results/fine_tuned

Writes metrics.json and predictions.json to --out.
"""

import argparse
import json
import os

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from pycocoevalcap.cider.cider import Cider

from caption import PRETRAINED, caption_files, load_model
from data import clean_caption, load_flickr8k


def compute_metrics(references, hypotheses):
    """references: per image, a list of tokenized captions. hypotheses: one tokenized caption per image."""
    smooth = SmoothingFunction().method4   # same BLEU settings as the baseline
    scores = {f"bleu-{n}": corpus_bleu(references, hypotheses, weights=[1 / n] * n,
                                       smoothing_function=smooth) for n in (1, 2, 3, 4)}
    scores["meteor"] = sum(meteor_score(r, h) for r, h in zip(references, hypotheses)) / len(hypotheses)
    scores["cider"], _ = Cider().compute_score(
        {i: [" ".join(r) for r in refs] for i, refs in enumerate(references)},
        {i: [" ".join(h)] for i, h in enumerate(hypotheses)})
    return scores


def score_split(model, processor, data_root, captions, image_ids, prompt=None):
    """Caption the given images and score them against their reference captions."""
    paths = [os.path.join(data_root, "Images", img) for img in image_ids]
    generated = caption_files(paths, model, processor, prompt, batch_size=32)
    references = [[clean_caption(c) for c in captions[img]] for img in image_ids]
    metrics = compute_metrics(references, [clean_caption(c) for c in generated])
    predictions = [{"image": img, "caption": cap} for img, cap in zip(image_ids, generated)]
    return metrics, predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="folder with Images/ and captions.txt")
    parser.add_argument("--model", default=PRETRAINED)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    captions, splits = load_flickr8k(args.data)
    processor, model = load_model(args.model)
    print(f"Captioning {len(splits['test'])} test images with {args.model} ...")
    metrics, predictions = score_split(model, processor, args.data, captions, splits["test"], args.prompt)
    print("  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    os.makedirs(args.out, exist_ok=True)
    json.dump({"model": args.model, "prompt": args.prompt, "test_images": len(predictions),
               "metrics": metrics}, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    json.dump(predictions, open(os.path.join(args.out, "predictions.json"), "w"), indent=1)
    print("Saved to", args.out)
