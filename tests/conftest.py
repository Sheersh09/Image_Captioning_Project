"""Shared fixtures: a tiny fake Flickr-style dataset and a tiny random BLIP.

Nothing here downloads anything, so the whole test suite runs on a laptop CPU
in seconds. The tiny model has the real BLIP architecture with very small
dimensions, which is enough to exercise the data pipeline, loss, generation,
checkpointing and resuming.
"""

import os
import sys

import pytest
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

WORDS = ["a", "dog", "man", "runs", "walks", "on", "the", "grass", "beach", "red", "ball",
         "with", "his", "park", "in", "leash", "brown", "two", "children", "play"]


@pytest.fixture
def tiny_dataset(tmp_path):
    images_dir = tmp_path / "Images"
    images_dir.mkdir()
    lines = ["image,caption"]
    colors = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30)]
    for i in range(20):
        name = f"img_{i:02d}.jpg"
        Image.new("RGB", (64, 48), colors[i % 4]).save(images_dir / name)
        for j in range(5):
            place = ["grass", "beach", "park", "ball", "leash"][j]
            lines.append(f"{name},A dog runs on the {place}.")
    lines.append("img_00.jpg,broken image")  # degenerate caption, must be filtered
    (tmp_path / "captions.txt").write_text("\n".join(lines) + "\n")
    return str(tmp_path)


@pytest.fixture
def tiny_blip(tmp_path):
    from transformers import (BertTokenizerFast, BlipConfig, BlipForConditionalGeneration,
                              BlipImageProcessor, BlipProcessor)

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[DEC]"] + WORDS
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab_file))
    image_processor = BlipImageProcessor(size={"height": 32, "width": 32})
    processor = BlipProcessor(image_processor=image_processor, tokenizer=tokenizer)

    config = BlipConfig(
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                           num_attention_heads=2, image_size=32, patch_size=16),
        text_config=dict(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                         num_hidden_layers=1, num_attention_heads=2, encoder_hidden_size=32,
                         max_position_embeddings=64, pad_token_id=0, sep_token_id=3,
                         bos_token_id=5, eos_token_id=3),
    )
    model = BlipForConditionalGeneration(config)
    return processor, model
