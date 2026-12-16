"""End-to-end smoke test: train, checkpoint, resume and caption with a tiny BLIP on CPU."""

import os

import torch

from captioning.data import load_caption_data
from captioning.evaluate import evaluate_split
from captioning.modeling import generate_captions
from captioning.train import build_parser, train


def _args(out_dir, epochs):
    return build_parser().parse_args([
        "--output-dir", str(out_dir), "--epochs", str(epochs), "--batch-size", "4",
        "--grad-accum", "2", "--lr", "1e-3", "--val-max-images", "2", "--eval-batch-size", "2",
        "--num-workers", "0", "--num-beams", "2", "--max-new-tokens", "6", "--min-new-tokens", "1",
    ])


def test_loss_decreases_when_overfitting(tiny_dataset, tiny_blip):
    """The README's sanity check: a model that cannot overfit 4 examples is wired wrong."""
    from captioning.data import TrainCaptionDataset, TrainCollator
    processor, model = tiny_blip
    data = load_caption_data(tiny_dataset)
    batch = TrainCollator(processor, 5)([TrainCaptionDataset(data)[i] for i in range(4)])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(40):
        loss = model(**batch).loss
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.6


def test_train_resume_and_generate(tiny_dataset, tiny_blip, tmp_path):
    processor, model = tiny_blip
    data = load_caption_data(tiny_dataset)
    out = tmp_path / "run"

    summary = train(_args(out, epochs=1), data=data, processor=processor, model=model)
    assert summary["epoch"] == 1
    for f in ["best/config.json", "last/training_state.pt", "metrics.csv", "config.json"]:
        assert os.path.exists(out / f), f

    # Resume: a second call with more epochs continues from last/ (model loaded from disk).
    summary = train(_args(out, epochs=2), data=data)
    assert summary["epoch"] == 2
    with open(out / "metrics.csv") as f:
        assert len(f.read().strip().splitlines()) == 3  # header + 2 epochs

    from transformers import BlipForConditionalGeneration, BlipProcessor
    best = BlipForConditionalGeneration.from_pretrained(out / "best")
    proc = BlipProcessor.from_pretrained(out / "best")
    metrics, preds = evaluate_split(best, proc, data, "test", batch_size=2, num_workers=0,
                                    meteor=False, gen_kwargs=dict(num_beams=2, max_new_tokens=6,
                                                                  min_new_tokens=1))
    assert metrics["num_images"] == len(data.splits["test"]) == len(preds)
    assert all(isinstance(p["caption"], str) for p in preds)

    pv = proc(images=[__import__("PIL.Image", fromlist=["Image"]).new("RGB", (50, 50))],
              return_tensors="pt")["pixel_values"]
    caps = generate_captions(best, proc, pv, num_beams=1, max_new_tokens=5, min_new_tokens=1,
                             prompt="a")
    assert len(caps) == 1
