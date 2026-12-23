"""Checks that BLIP is scored on the same test images as the LSTM baseline.

    pytest tests/
"""

import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "blip"))
from data import clean_caption, load_flickr8k  # noqa: E402


def test_clean_caption():
    assert clean_caption("A dog, running (fast) in 2 parks!") == ["a", "dog", "running", "fast", "in", "parks"]


def test_split_matches_baseline(tmp_path):
    names = [f"{i}.jpg" for i in range(8091)]   # Flickr8k has 8091 images
    (tmp_path / "captions.txt").write_text(
        "image,caption\n" + "".join(f"{n},A dog runs.\n" for n in names) + f"{names[0]},broken image\n")
    captions, splits = load_flickr8k(str(tmp_path))

    # The baseline's split (baseline/data/prepare_data.py): sort, shuffle with seed 42, cut 80/10/10.
    expected = sorted(names)
    random.Random(42).shuffle(expected)
    assert splits["test"] == expected[6472 + 809:]
    assert [len(splits[s]) for s in ("train", "val", "test")] == [6472, 809, 810]
    assert captions[names[0]] == ["A dog runs."]   # the junk caption was dropped
