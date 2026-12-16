"""Flickr8k data: parsing, splitting and PyTorch datasets.

The split logic is a copy of the LSTM baseline's `create_splits` (image-level,
80/10/10, seed 42 over sorted filenames), so the BLIP model is evaluated on
exactly the same 810 test images as the baseline.
"""

from __future__ import annotations

import csv
import os
import random
from dataclasses import dataclass

import torch
from PIL import Image
from torch.utils.data import Dataset

from .text import clean_caption, is_degenerate, to_training_text

SPLIT_RATIOS = (0.8, 0.1, 0.1)
SPLIT_SEED = 42

KAGGLE_SLUGS = {
    "flickr8k": "adityajn105/flickr8k",
}


@dataclass
class CaptionData:
    images_dir: str
    captions: dict[str, list[str]]          # image filename -> raw captions (degenerate ones removed)
    splits: dict[str, list[str]]            # "train"/"val"/"test" -> image filenames

    def references(self, image_id: str) -> list[list[str]]:
        """Tokenized reference captions for scoring."""
        return [clean_caption(c) for c in self.captions[image_id]]


def parse_captions_file(path: str) -> dict[str, list[str]]:
    """Parse Kaggle-format captions.txt (header `image,caption`)."""
    captions: dict[str, list[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            captions.setdefault(row["image"].strip(), []).append(row["caption"].strip())
    return captions


def create_splits(image_ids: list[str], ratios=SPLIT_RATIOS, seed: int = SPLIT_SEED):
    """Image-level split, identical to the baseline. Returns (train, val, test)."""
    assert abs(sum(ratios) - 1.0) < 1e-6
    ids = sorted(image_ids)
    random.Random(seed).shuffle(ids)
    n_train = int(len(ids) * ratios[0])
    n_val = int(len(ids) * ratios[1])
    return ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]


def load_caption_data(dataset_root: str) -> CaptionData:
    """Load a Kaggle-layout dataset folder (`Images/` + `captions.txt`)."""
    raw = parse_captions_file(os.path.join(dataset_root, "captions.txt"))
    # Split over ALL image ids before filtering, exactly as the baseline does.
    train, val, test = create_splits(list(raw.keys()))
    clean = {
        img: [c for c in caps if not is_degenerate(clean_caption(c))]
        for img, caps in raw.items()
    }
    assert all(clean.values()), "an image lost all of its captions to filtering"
    return CaptionData(
        images_dir=os.path.join(dataset_root, "Images"),
        captions=clean,
        splits={"train": train, "val": val, "test": test},
    )


def download_dataset(name: str = "flickr8k") -> str:
    """Download via kagglehub (needs KAGGLE_USERNAME / KAGGLE_KEY). Returns the folder."""
    import kagglehub  # imported lazily so the rest of the package works without it

    return kagglehub.dataset_download(KAGGLE_SLUGS[name])


class TrainCaptionDataset(Dataset):
    """One item per training image per epoch, with a random reference caption.

    Flickr8k has 5 captions per image. Iterating over every (image, caption)
    pair means loading and resizing each image 5 times per epoch. Picking one
    caption at random per image per epoch gives the model the same variety
    over a few epochs at a fifth of the I/O cost -- which matters on Colab's
    two CPU cores.
    """

    def __init__(self, data: CaptionData, split: str = "train", seed: int = 0):
        self.data = data
        self.image_ids = list(data.splits[split])
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Call before each epoch so every epoch picks different captions."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        # Derived from (seed, epoch, idx) rather than a shared RNG, so the choice
        # is reproducible and still differs per epoch when DataLoader workers
        # each hold a copy of this dataset.
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007 + idx)
        caption = rng.choice(self.data.captions[image_id])
        image = Image.open(os.path.join(self.data.images_dir, image_id)).convert("RGB")
        return image, to_training_text(caption)


class EvalImageDataset(Dataset):
    """One item per image, for generation."""

    def __init__(self, data: CaptionData, split: str, max_images: int | None = None):
        self.data = data
        ids = list(data.splits[split])
        self.image_ids = ids[:max_images] if max_images else ids

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        image = Image.open(os.path.join(self.data.images_dir, image_id)).convert("RGB")
        return image_id, image


class TrainCollator:
    """Turns (image, text) pairs into BLIP inputs and language-modelling labels.

    Two details that are easy to get wrong:

    1. BLIP's `generate()` replaces the first token with the decoder start
       token ([DEC], `bos_token_id`) and stops at [SEP]. Training therefore
       has to use the same first token, otherwise the model is trained to
       continue from [CLS] but asked at inference time to continue from [DEC].
    2. Padding positions are set to -100 in the labels so they do not count
       towards the loss.
    """

    def __init__(self, processor, bos_token_id: int, max_length: int = 40):
        self.processor = processor
        self.bos_token_id = bos_token_id
        self.max_length = max_length

    def __call__(self, batch):
        images, texts = zip(*batch)
        enc = self.processor(
            images=list(images),
            text=list(texts),
            padding="longest",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].clone()
        input_ids[:, 0] = self.bos_token_id
        labels = input_ids.clone()
        labels[enc["attention_mask"] == 0] = -100
        return {
            "pixel_values": enc["pixel_values"],
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }


class EvalCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        image_ids, images = zip(*batch)
        enc = self.processor(images=list(images), return_tensors="pt")
        return list(image_ids), enc["pixel_values"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
