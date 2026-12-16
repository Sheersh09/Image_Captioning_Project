"""Caption a data split and score it.

Zero-shot (pretrained BLIP, no fine-tuning):
    python -m captioning.evaluate --data-root <flickr8k> --model Salesforce/blip-image-captioning-base \
        --prompt "a picture of" --out-dir outputs/zero_shot

Fine-tuned checkpoint:
    python -m captioning.evaluate --data-root <flickr8k> --model outputs/blip_flickr8k/best \
        --out-dir outputs/blip_flickr8k/test_eval

Writes predictions.jsonl (image, generated caption, references) and metrics.json.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch
from torch.utils.data import DataLoader

from .data import EvalCollator, EvalImageDataset, download_dataset, load_caption_data
from .metrics import compute_all
from .modeling import DEFAULT_MODEL, generate_captions, load_blip
from .text import clean_caption


def evaluate_split(model, processor, data, split: str = "test", *, batch_size: int = 32,
                   max_images: int | None = None, num_workers: int = 2, meteor: bool = True,
                   gen_kwargs: dict | None = None, progress: bool = True):
    """Generate captions for a split and score them. Returns (metrics, predictions)."""
    dataset = EvalImageDataset(data, split, max_images=max_images)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, collate_fn=EvalCollator(processor))
    predictions, refs, hyps = [], [], []
    start = time.time()
    for i, (image_ids, pixel_values) in enumerate(loader):
        captions = generate_captions(model, processor, pixel_values, **(gen_kwargs or {}))
        for image_id, caption in zip(image_ids, captions):
            references = data.references(image_id)
            predictions.append({"image": image_id, "caption": caption,
                                "references": [" ".join(r) for r in references]})
            refs.append(references)
            hyps.append(clean_caption(caption))
        if progress and ((i + 1) % 5 == 0 or (i + 1) == len(loader)):
            print(f"  captioned {len(predictions)}/{len(dataset)} images "
                  f"({time.time() - start:.0f}s)")
    metrics = compute_all(refs, hyps, meteor=meteor)
    metrics["num_images"] = len(predictions)
    return metrics, predictions


def save_results(out_dir: str, metrics: dict, predictions: list, config: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"metrics": metrics, "config": config}, f, indent=2)
    with open(os.path.join(out_dir, "predictions.jsonl"), "w") as f:
        for p in predictions:
            f.write(json.dumps(p) + "\n")


def format_metrics(metrics: dict) -> str:
    keys = ["bleu-1", "bleu-2", "bleu-3", "bleu-4", "meteor", "cider"]
    return "  ".join(f"{k}={metrics[k]:.4f}" for k in keys if k in metrics)


def add_generation_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("decoding")
    g.add_argument("--num-beams", type=int, default=3)
    g.add_argument("--max-new-tokens", type=int, default=30)
    g.add_argument("--min-new-tokens", type=int, default=5)
    g.add_argument("--no-repeat-ngram-size", type=int, default=3)
    g.add_argument("--repetition-penalty", type=float, default=1.0)
    g.add_argument("--prompt", default=None, help='e.g. "a picture of" for zero-shot BLIP')


def generation_kwargs(args) -> dict:
    return dict(num_beams=args.num_beams, max_new_tokens=args.max_new_tokens,
                min_new_tokens=args.min_new_tokens, repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size, prompt=args.prompt)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None, help="folder with Images/ and captions.txt (default: download Flickr8k)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hub id or local checkpoint folder")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--max-images", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--no-meteor", action="store_true")
    add_generation_args(p)
    args = p.parse_args(argv)

    data = load_caption_data(args.data_root or download_dataset("flickr8k"))
    processor, model = load_blip(args.model)
    print(f"Evaluating {args.model} on {args.split} "
          f"({args.max_images or len(data.splits[args.split])} images) ...")
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        metrics, preds = evaluate_split(model, processor, data, args.split,
                                        batch_size=args.batch_size, max_images=args.max_images,
                                        num_workers=args.num_workers, meteor=not args.no_meteor,
                                        gen_kwargs=generation_kwargs(args))
    print(format_metrics(metrics))
    save_results(args.out_dir, metrics, preds, vars(args))
    print(f"Saved metrics.json and predictions.jsonl to {args.out_dir}")


if __name__ == "__main__":
    main()
