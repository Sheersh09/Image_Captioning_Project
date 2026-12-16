"""
data/extract_features.py

Extracts CNN features for a set of images into a SINGLE file -- a
{image_id: tensor} dict, saved once with torch.save -- instead of one .pt
file per image.

Why this replaced the original one-file-per-image design: every serious
problem hit while building this project traced back to having 8,091 small
files instead of one. Many small files are slow to move over Drive, fragile
to bulk-copy (rsync/shutil.copytree repeatedly failed on them), and prone to
subtle bugs when tensor slicing interacts with serialization (each file was
silently ballooning to 32x its real size because torch.save() on a batch
slice serializes the whole batch's underlying storage). A single file
sidesteps all of this: one write, one read, no per-file filesystem overhead,
and the whole ~3GB fits comfortably in RAM for the duration of training.
"""

import os

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models.encoder import EncoderCNN


class _ImageOnlyDataset(Dataset):
    """Loads raw images (no captions) for one batched EncoderCNN forward pass."""

    def __init__(self, image_ids: list, images_dir: str, transform):
        self.image_ids = image_ids
        self.images_dir = images_dir
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int):
        image_id = self.image_ids[index]
        image = Image.open(os.path.join(self.images_dir, image_id)).convert("RGB")
        image = self.transform(image)  # (3, 224, 224)
        return image_id, image


def extract_features_to_single_file(image_ids: list, images_dir: str, output_path: str,
                                     device: str, batch_size: int = 32) -> None:
    """Run every image once through a frozen EncoderCNN, saving all results
    as ONE {image_id: (49, 2048) tensor} dict to output_path.

    Args:
        image_ids: every image filename to extract features for.
        images_dir: directory containing the raw .jpg images.
        output_path: single destination file, e.g. "/content/features.pt".
        device: "cuda" on a T4, "cpu" as a fallback.
        batch_size: images per encoder forward pass.
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = _ImageOnlyDataset(image_ids, images_dir, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    encoder = EncoderCNN().to(device)
    encoder.eval()

    features_dict = {}
    processed = 0
    with torch.no_grad():
        for image_ids_batch, images in loader:
            images = images.to(device)
            features = encoder(images)  # (batch, 49, 2048)
            features = features.cpu()
            for img_id, feature in zip(image_ids_batch, features):
                # .contiguous() forces a fresh, correctly-sized copy rather
                # than a view sharing the whole batch's storage -- same fix
                # as before, applied once here instead of 8,091 times.
                features_dict[img_id] = feature.contiguous()
            processed += len(image_ids_batch)
            print(f"  {processed}/{len(image_ids)} features extracted", end="\r")

    print(f"\nSaving {len(features_dict)} features to {output_path} ...")
    torch.save(features_dict, output_path)
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    expected_mb = len(features_dict) * 49 * 2048 * 4 / (1024 * 1024)
    print(f"Done. File size: {size_mb:.1f} MB (expected ~{expected_mb:.0f} MB)")

    # Hard safety net: if this ever balloons again (e.g. a future edit
    # reintroduces a non-contiguous-slice-into-torch.save pattern), fail
    # loudly right here instead of silently writing tens of GB to disk --
    # this exact bug once produced a 97GB file with no warning at all.
    assert size_mb < expected_mb * 1.5, (
        f"Feature file is {size_mb:.0f}MB but should be ~{expected_mb:.0f}MB -- "
        f"this is the non-contiguous-tensor storage bug resurfacing. "
        f"Do not proceed; check that .contiguous() is still applied before every torch.save()."
    )


def ensure_local_features(images_dir: str, local_path: str, device: str) -> dict:
    """Ensure a single local feature file exists, extracting it directly
    from images if it doesn't -- never bulk-copies from Drive. Returns the
    loaded {image_id: (49, 2048) tensor} dict, fully in memory.

    Shared by train.py and evaluate.py so both get the same feature set
    without duplicating extraction logic.

    Args:
        images_dir: local (kagglehub-cached) directory of raw .jpg images.
        local_path: local destination for the single feature file, e.g.
            "/content/features.pt".
        device: "cuda" or "cpu", passed through to extraction if needed.

    Returns:
        {image_id: (49, 2048) tensor} dict.
    """
    if not os.path.exists(local_path):
        all_ids = [f for f in os.listdir(images_dir) if f.endswith(".jpg")]
        print(f"Local feature file missing -- extracting {len(all_ids)} "
              f"images to {local_path} (bypasses Drive entirely)...")
        extract_features_to_single_file(all_ids, images_dir, local_path, device=device)
    else:
        print(f"Local feature file already present at {local_path} -- skipping extraction.")

    print("Loading features into memory...")
    features_dict = torch.load(local_path)
    print(f"Loaded {len(features_dict)} feature tensors into memory.")
    return features_dict
