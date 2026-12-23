"""Flickr8k data for BLIP.

The split is the same as the LSTM baseline's (image-level 80/10/10, seed 42),
so both models are scored on the same 810 test images.
"""

import csv
import os
import random
import re

from PIL import Image
from torch.utils.data import Dataset


def clean_caption(text):
    """Lowercase and keep letters only, like the baseline. Returns a list of words."""
    return re.sub(r"[^a-z\s]", " ", text.lower()).split()


def load_flickr8k(data_root):
    """Read captions.txt and split the images exactly like the baseline.

    Returns (captions, splits): captions maps image name -> list of captions,
    splits maps "train"/"val"/"test" -> list of image names.
    """
    captions = {}
    with open(os.path.join(data_root, "captions.txt"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            captions.setdefault(row["image"].strip(), []).append(row["caption"].strip())

    ids = sorted(captions)
    random.Random(42).shuffle(ids)
    n_train, n_val = int(len(ids) * 0.8), int(len(ids) * 0.1)
    splits = {"train": ids[:n_train],
              "val": ids[n_train:n_train + n_val],
              "test": ids[n_train + n_val:]}

    # Drop the 3 junk captions found in the baseline's data check.
    for img in captions:
        captions[img] = [c for c in captions[img] if " ".join(clean_caption(c)) not in ("a", "broken image")]
    return captions, splits


class TrainSet(Dataset):
    """One item per training image; a random one of its 5 captions each time.

    Seeing a different caption for the same image each epoch gives the same
    variety as using all 5, while loading each image once per epoch.
    """

    def __init__(self, data_root, captions, image_ids):
        self.images_dir = os.path.join(data_root, "Images")
        self.captions = captions
        self.image_ids = image_ids

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, i):
        img = self.image_ids[i]
        image = Image.open(os.path.join(self.images_dir, img)).convert("RGB")
        caption = " ".join(clean_caption(random.choice(self.captions[img])))
        return image, caption


def make_collate(processor, decoder_start_id, max_length=40):
    """Batch images + captions into BLIP inputs and training labels.

    decoder_start_id is BLIP's [DEC] token: model.config.text_config.bos_token_id
    """

    def collate(batch):
        images, texts = zip(*batch)
        enc = processor(images=list(images), text=list(texts), padding="longest",
                        truncation=True, max_length=max_length, return_tensors="pt")
        input_ids = enc["input_ids"]
        # BLIP's generate() starts every caption from [DEC], but the tokenizer
        # starts text with [CLS]. Train with [DEC] so training matches inference.
        input_ids[:, 0] = decoder_start_id
        labels = input_ids.clone()
        labels[enc["attention_mask"] == 0] = -100   # padding doesn't count in the loss
        return {"pixel_values": enc["pixel_values"], "input_ids": input_ids,
                "attention_mask": enc["attention_mask"], "labels": labels}

    return collate
