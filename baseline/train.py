"""
train.py

Training loop for the DecoderRNN. The EncoderCNN is NOT invoked here -- by
this point features have already been extracted into a single local file
(see data/extract_features.py), loaded once into memory below.

Each run trains start-to-finish in one sitting and keeps only the single
best-performing model (by validation BLEU-4). This deliberately does NOT
support resuming an interrupted run -- no epoch number, optimizer state, or
AMP scaler state is persisted. That's a narrower contract than a full
resumable-training setup, chosen because the project's focus is the model
architecture itself, not training infrastructure.
"""

import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import PAD_IDX, START_IDX, END_IDX, FlickrDataset, Vocabulary, collate_fn
from data.extract_features import ensure_local_features
from data.prepare_data import CAPTIONS_JSON_PATH, DRIVE_ROOT, DATASET_NAME, IMAGES_DIR, SPLITS_PATH, VOCAB_PATH
from models.decoder import DecoderRNN
from utils.checkpoint import save_best_model
from utils.metrics import compute_bleu, log_epoch_metrics

# ---------------------------------------------------------------------------
# Local (ephemeral) single-file feature cache. Built once per session by
# re-extracting from the local kagglehub image cache -- never bulk-copied
# from Drive (that approach repeatedly failed; see PROJECT_SUMMARY.md).
# ---------------------------------------------------------------------------
LOCAL_FEATURES_PATH = "/content/features.pt"

# ---------------------------------------------------------------------------
# Paths. Separate checkpoint/metrics location for this experiment --
# deliberately NOT reusing the current best result (val_bleu4=0.2063,
# checkpoints/best_model.pt), so it stays intact for comparison regardless
# of how this run turns out.
# ---------------------------------------------------------------------------
CHECKPOINT_DIR = os.path.join(DRIVE_ROOT, DATASET_NAME, "checkpoints_coverage")
METRICS_CSV_PATH = os.path.join(DRIVE_ROOT, DATASET_NAME, "metrics_coverage.csv")

# ---------------------------------------------------------------------------
# Hyperparameters. Kept as plain module-level constants -- no config-management
# library, per the project constraints.
# ---------------------------------------------------------------------------
EMBED_DIM = 256
DECODER_DIM = 512
ATTENTION_DIM = 256
ENCODER_DIM = 2048  # ResNet50's channel depth; must match the cached feature shape

BATCH_SIZE = 64          # caption-level batch size (not image-level)
LEARNING_RATE = 4e-4
DROPOUT = 0.5
WEIGHT_DECAY = 1e-5
NUM_EPOCHS = 10
MAX_DECODE_LEN = 20       # cap on generated caption length during val BLEU decoding
GRAD_CLIP = 5.0           # clips exploding gradients, common for LSTM decoders

# Coverage / doubly-stochastic attention penalty (Xu et al., "Show, Attend
# and Tell"): pushes the total attention each of the 49 regions receives
# ACROSS the whole caption toward a consistent target, discouraging the
# decoder from re-attending the same region for multiple words. Directly
# motivated by a real observed failure: a test image produced "a woman and
# a woman", where both "woman" tokens' attention heatmaps landed on the
# same region.
#
# One deliberate deviation from the paper's literal formulation, worth
# being upfront about: the paper sums (1 - coverage)^2 over all regions,
# which at this project's scale works out to a very large number (roughly
# 30-45 per sample) compared to the cross-entropy loss (roughly 2-4) --
# using it as-is with a typical lambda would let it dominate and swamp the
# primary objective. Using .mean() over regions instead of .sum() keeps it
# on a comparable numeric scale to cross-entropy, so COVERAGE_LAMBDA=1.0
# acts as a genuine nudge rather than an overwhelming term. This has NOT
# been empirically tuned on a GPU -- watch the printed
# ce_loss vs. coverage_penalty breakdown during training and adjust
# COVERAGE_LAMBDA if the coverage term looks like it's dominating (loss
# swinging wildly, ce_loss no longer improving) or doing nothing
# (coverage_penalty never moves).
COVERAGE_LAMBDA = 1.0


def train_one_epoch(decoder, loader, optimizer, criterion, scaler, device, print_every: int = 50) -> tuple:
    """Run one teacher-forced training epoch. Returns (avg_ce_loss, avg_coverage_penalty).

    Args:
        decoder: DecoderRNN in train() mode.
        loader: DataLoader yielding (features, captions, lengths) batches.
        optimizer: Adam optimizer over decoder.parameters().
        criterion: nn.CrossEntropyLoss(ignore_index=PAD_IDX).
        scaler: torch.amp.GradScaler for mixed-precision training.
        device: "cuda" or "cpu".
        print_every: print a running-loss progress line every this many
            batches, so a long epoch never looks indistinguishable from a
            frozen one.

    Returns:
        (mean cross-entropy loss, mean coverage penalty) across all batches.
    """
    decoder.train()
    total_ce_loss = 0.0
    total_coverage = 0.0
    num_batches = len(loader)

    for batch_idx, (features, captions, lengths) in enumerate(loader):
        features = features.to(device)   # (batch, 49, encoder_dim)
        captions = captions.to(device)   # (batch, seq_len)
        lengths = lengths.to(device)     # (batch,) -- true length incl. <start>/<end>

        optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logits, alphas = decoder(features, captions)  # logits: (batch, seq_len-1, vocab_size), alphas: (batch, seq_len-1, 49)
            targets = captions[:, 1:]  # (batch, seq_len-1) -- predict token t+1 from token t

            ce_loss = criterion(
                logits.reshape(-1, logits.size(-1)),  # (batch * (seq_len-1), vocab_size)
                targets.reshape(-1),                  # (batch * (seq_len-1),)
            )

            # Coverage penalty -- see the COVERAGE_LAMBDA comment above for
            # the full reasoning. Padded timesteps must be masked OUT before
            # summing, or padding would silently contribute "attention" that
            # was never actually generated, corrupting the penalty.
            num_steps = alphas.size(1)
            step_range = torch.arange(num_steps, device=device).unsqueeze(0)  # (1, num_steps)
            valid_mask = (step_range < (lengths - 1).unsqueeze(1)).float()    # (batch, num_steps)
            masked_alphas = alphas * valid_mask.unsqueeze(2)                  # zero out padded timesteps
            coverage = masked_alphas.sum(dim=1)                               # (batch, 49) -- total attention per region across the real caption
            coverage_penalty = ((1.0 - coverage) ** 2).mean(dim=1).mean()     # mean over regions, then over batch

            loss = ce_loss + COVERAGE_LAMBDA * coverage_penalty

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)  # unscale before clipping so the clip threshold is meaningful
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        total_ce_loss += ce_loss.item()
        total_coverage += coverage_penalty.item()

        if (batch_idx + 1) % print_every == 0 or (batch_idx + 1) == num_batches:
            running_avg_ce = total_ce_loss / (batch_idx + 1)
            running_avg_cov = total_coverage / (batch_idx + 1)
            print(f"    batch {batch_idx + 1}/{num_batches}  "
                  f"ce_loss={ce_loss.item():.4f}  coverage_penalty={coverage_penalty.item():.4f}  "
                  f"running_avg_ce={running_avg_ce:.4f}  running_avg_cov={running_avg_cov:.4f}")

    return total_ce_loss / num_batches, total_coverage / num_batches


@torch.no_grad()
def validate(decoder, loader, criterion, device) -> float:
    """Compute average teacher-forced validation loss.

    Args:
        decoder: DecoderRNN in eval() mode.
        loader: DataLoader yielding (features, captions, lengths) val batches.
        criterion: nn.CrossEntropyLoss(ignore_index=PAD_IDX).
        device: "cuda" or "cpu".

    Returns:
        Mean validation loss across all batches.
    """
    decoder.eval()
    total_loss = 0.0
    for features, captions, _lengths in loader:
        features = features.to(device)
        captions = captions.to(device)
        logits, _alphas = decoder(features, captions)
        targets = captions[:, 1:]
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def validate_bleu4(decoder, val_ids, features_dict, captions_by_image, vocab, device) -> float:
    """Greedy-decode every validation image once and compute corpus BLEU-4.

    Args:
        decoder: DecoderRNN in eval() mode.
        val_ids: image filenames in the validation split.
        features_dict: {image_id: (49, 2048) tensor} -- already in memory.
        captions_by_image: {image_id: [tokenized_caption, ...]} ground truth,
            used as BLEU references (NOT numericalized).
        vocab: Vocabulary, used to turn generated ids back into words.
        device: "cuda" or "cpu".

    Returns:
        Corpus BLEU-4 score over the whole validation split.
    """
    decoder.eval()
    references, hypotheses = [], []
    for i, image_id in enumerate(val_ids):
        feature = features_dict[image_id].unsqueeze(0).to(device)  # (1, 49, encoder_dim)
        token_ids, _alphas = decoder.generate_greedy(
            feature, max_len=MAX_DECODE_LEN, start_idx=START_IDX, end_idx=END_IDX
        )
        hypotheses.append(vocab.denumericalize(token_ids))
        references.append(captions_by_image[image_id])
        # generate_greedy requires batch=1, so this loop is inherently
        # sequential -- print progress rather than going silent for the duration.
        if (i + 1) % 200 == 0 or (i + 1) == len(val_ids):
            print(f"    validated {i + 1}/{len(val_ids)} images")
    bleu_scores = compute_bleu(references, hypotheses)
    return bleu_scores["bleu-4"]


def main():
    """Wire together data, model, and utils; train from scratch, keeping the
    single best-performing model by validation BLEU-4."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    vocab = Vocabulary.load(VOCAB_PATH)
    with open(SPLITS_PATH, "r") as f:
        splits = json.load(f)
    with open(CAPTIONS_JSON_PATH, "r") as f:
        captions_by_image = json.load(f)
    print(f"Loaded vocab ({len(vocab)} tokens), "
          f"{len(splits['train'])} train / {len(splits['val'])} val images.")

    features_dict = ensure_local_features(IMAGES_DIR, LOCAL_FEATURES_PATH, device)

    train_dataset = FlickrDataset(splits["train"], captions_by_image, features_dict, vocab)
    val_dataset = FlickrDataset(splits["val"], captions_by_image, features_dict, vocab)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                               collate_fn=collate_fn, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             collate_fn=collate_fn, num_workers=2)

    decoder = DecoderRNN(
        vocab_size=len(vocab), embed_dim=EMBED_DIM, encoder_dim=ENCODER_DIM,
        decoder_dim=DECODER_DIM, attention_dim=ATTENTION_DIM, pad_idx=PAD_IDX,
        dropout=DROPOUT,
    ).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    print(f"Config: batch_size={BATCH_SIZE}  lr={LEARNING_RATE}  weight_decay={WEIGHT_DECAY}  "
          f"dropout={DROPOUT}  embed_dim={EMBED_DIM}  decoder_dim={DECODER_DIM}  "
          f"num_epochs={NUM_EPOCHS}  coverage_lambda={COVERAGE_LAMBDA}")

    best_model_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    best_val_bleu = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n--- Epoch {epoch}/{NUM_EPOCHS} ---")
        train_loss, train_coverage = train_one_epoch(decoder, train_loader, optimizer, criterion, scaler, device)
        val_loss = validate(decoder, val_loader, criterion, device)
        val_bleu4 = validate_bleu4(decoder, splits["val"], features_dict, captions_by_image, vocab, device)

        print(f"Epoch {epoch}/{NUM_EPOCHS}  train_loss={train_loss:.4f}  "
              f"train_coverage_penalty={train_coverage:.4f}  "
              f"val_loss={val_loss:.4f}  val_bleu4={val_bleu4:.4f}")

        if val_bleu4 > best_val_bleu:
            best_val_bleu = val_bleu4
            save_best_model(decoder, best_model_path)
            print(f"  New best model saved (val_bleu4={best_val_bleu:.4f})")

        log_epoch_metrics(METRICS_CSV_PATH, epoch, train_loss, val_loss, val_bleu4, train_coverage)

    print(f"\nTraining complete. Best val_bleu4: {best_val_bleu:.4f}")


if __name__ == "__main__":
    main()