"""Fine-tune BLIP on Flickr8k.

    python train.py --data <flickr8k folder> --out <output folder>

Only the text decoder is trained; the image encoder stays frozen. After each
epoch the model captions 300 validation images, and the epoch with the best
CIDEr score is saved to <out>/best. One epoch takes about 3.5 minutes on a T4.
"""

import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from caption import DEVICE, PRETRAINED, load_model
from data import TrainSet, load_flickr8k, make_collate
from evaluate import score_split

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="folder with Images/ and captions.txt")
parser.add_argument("--out", required=True)
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--lr", type=float, default=2e-5)
args = parser.parse_args()

torch.manual_seed(42)
captions, splits = load_flickr8k(args.data)
processor, model = load_model(PRETRAINED)

for p in model.vision_model.parameters():   # freeze the image encoder
    p.requires_grad = False
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"Training {sum(p.numel() for p in trainable) / 1e6:.0f}M of "
      f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f}M parameters")

loader = DataLoader(TrainSet(args.data, captions, splits["train"]), batch_size=args.batch_size,
                    shuffle=True, num_workers=2, collate_fn=make_collate(processor, model.config.text_config.bos_token_id))
optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.05)
total_steps = len(loader) * args.epochs
scheduler = get_linear_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)
scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")   # mixed precision: faster on a T4

os.makedirs(args.out, exist_ok=True)
log_path = os.path.join(args.out, "training_log.csv")
with open(log_path, "w", newline="") as f:
    csv.writer(f).writerow(["epoch", "train_loss", "val_bleu4", "val_cider"])

best_cider = -1.0
for epoch in range(1, args.epochs + 1):
    model.train()
    model.vision_model.eval()   # frozen part stays in inference mode
    total_loss = 0.0
    for step, batch in enumerate(loader, 1):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            loss = model(**batch).loss
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item()
        if step % 50 == 0:
            print(f"  epoch {epoch}  step {step}/{len(loader)}  loss {total_loss / step:.4f}")

    model.eval()
    val, _ = score_split(model, processor, args.data, captions, splits["val"][:300])
    train_loss = total_loss / len(loader)
    print(f"Epoch {epoch}: train loss {train_loss:.4f}  val BLEU-4 {val['bleu-4']:.4f}  val CIDEr {val['cider']:.4f}")
    with open(log_path, "a", newline="") as f:
        csv.writer(f).writerow([epoch, round(train_loss, 4), round(val["bleu-4"], 4), round(val["cider"], 4)])

    if val["cider"] > best_cider:
        best_cider = val["cider"]
        model.save_pretrained(os.path.join(args.out, "best"))
        processor.save_pretrained(os.path.join(args.out, "best"))
        print(f"  saved new best model (val CIDEr {best_cider:.4f})")

print(f"Done. Best val CIDEr {best_cider:.4f}, model in {args.out}/best")
