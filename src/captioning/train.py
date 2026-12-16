"""Fine-tune BLIP on Flickr8k.

    python -m captioning.train --data-root <flickr8k> --output-dir outputs/blip_flickr8k

Built for a free Colab T4 (16 GB):
  * mixed precision (fp16 autocast + GradScaler)
  * gradient accumulation: effective batch = batch_size x grad_accum
  * vision encoder frozen by default (--train-vision to unfreeze)
  * resumable: re-run the same command after a disconnect and it continues
    from <output-dir>/last
  * after every epoch: CIDEr on a validation subset; best model kept in <output-dir>/best

Outputs in <output-dir>:
  best/         model + processor, loadable with from_pretrained (use this for evaluation)
  last/         model + processor + training state, for resuming
  metrics.csv   one row per epoch
  config.json   the arguments used
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from .data import TrainCaptionDataset, TrainCollator, download_dataset, load_caption_data, seed_everything
from .evaluate import add_generation_args, evaluate_split, format_metrics, generation_kwargs
from .modeling import DEFAULT_MODEL, count_parameters, freeze_vision_encoder, load_blip

METRICS_HEADER = ["epoch", "train_loss", "lr", "val_bleu4", "val_cider", "val_meteor", "epoch_minutes"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None, help="folder with Images/ and captions.txt (default: download Flickr8k)")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-length", type=int, default=40, help="max caption tokens during training")
    p.add_argument("--train-vision", action="store_true", help="also fine-tune the vision encoder")
    p.add_argument("--val-max-images", type=int, default=300, help="val images scored each epoch (speed)")
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (smoke tests)")
    p.add_argument("--no-fp16", action="store_true")
    add_generation_args(p)
    return p


def _save(model, processor, path: str) -> None:
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    processor.save_pretrained(path)


def _append_metrics(path: str, row: dict) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRICS_HEADER)
        if new:
            w.writeheader()
        w.writerow(row)


def train(args, data=None, processor=None, model=None) -> dict:
    """Run fine-tuning. `data`, `processor`, `model` can be injected (used by the tests)."""
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = device == "cuda" and not args.no_fp16
    os.makedirs(args.output_dir, exist_ok=True)
    last_dir = os.path.join(args.output_dir, "last")
    best_dir = os.path.join(args.output_dir, "best")
    state_path = os.path.join(last_dir, "training_state.pt")

    if data is None:
        data = load_caption_data(args.data_root or download_dataset("flickr8k"))

    resuming = os.path.exists(state_path)
    if model is None:
        # Resume from our own last checkpoint, otherwise start from the pretrained model.
        processor, model = load_blip(last_dir if resuming else args.model, device)
    model.to(device)
    freeze_vision_encoder(model, freeze=not args.train_vision)
    params = count_parameters(model)
    print(f"Parameters: {params['total'] / 1e6:.1f}M total, {params['trainable'] / 1e6:.1f}M trainable")

    bos = model.config.text_config.bos_token_id
    train_ds = TrainCaptionDataset(data, "train", seed=args.seed)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, collate_fn=TrainCollator(processor, bos, args.max_length),
                        pin_memory=device == "cuda")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    from transformers import get_linear_schedule_with_warmup
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    start_epoch, best_cider, global_step = 1, -1.0, 0
    if resuming:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, best_cider, global_step = state["epoch"] + 1, state["best_cider"], state["global_step"]
        print(f"Resuming after epoch {state['epoch']} (best val CIDEr so far {best_cider:.4f})")

    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    gen_kwargs = generation_kwargs(args)
    summary = {}
    for epoch in range(start_epoch, args.epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        if not args.train_vision:
            model.vision_model.eval()  # frozen: keep dropout/norm layers in inference mode
        t0, running, n = time.time(), 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * args.grad_accum
            n += 1
            if (i + 1) % args.grad_accum == 0 or (i + 1) == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            if (i + 1) % 50 == 0:
                print(f"  epoch {epoch} batch {i + 1}/{len(loader)}  loss={running / n:.4f}  "
                      f"lr={scheduler.get_last_lr()[0]:.2e}  {time.time() - t0:.0f}s")
            if args.max_steps and global_step >= args.max_steps:
                break

        train_loss = running / max(n, 1)
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}. Scoring {args.val_max_images} val images ...")
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            val, _ = evaluate_split(model, processor, data, "val", batch_size=args.eval_batch_size,
                                    max_images=args.val_max_images, num_workers=args.num_workers,
                                    meteor=False, gen_kwargs=gen_kwargs, progress=False)
        print(f"  val: {format_metrics(val)}")

        if val["cider"] > best_cider:
            best_cider = val["cider"]
            _save(model, processor, best_dir)
            print(f"  new best val CIDEr {best_cider:.4f} -> saved {best_dir}")

        _save(model, processor, last_dir)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_cider": best_cider,
                    "global_step": global_step}, state_path)
        _append_metrics(os.path.join(args.output_dir, "metrics.csv"), {
            "epoch": epoch, "train_loss": round(train_loss, 5), "lr": scheduler.get_last_lr()[0],
            "val_bleu4": round(val["bleu-4"], 5), "val_cider": round(val["cider"], 5),
            "val_meteor": "", "epoch_minutes": round((time.time() - t0) / 60, 1)})
        summary = {"epoch": epoch, "train_loss": train_loss, "best_val_cider": best_cider, **val}
        if args.max_steps and global_step >= args.max_steps:
            break

    print(f"Done. Best val CIDEr {best_cider:.4f}. Evaluate the test split with:\n"
          f"  python -m captioning.evaluate --model {best_dir} --out-dir {args.output_dir}/test_eval")
    return summary


def main(argv=None):
    train(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
