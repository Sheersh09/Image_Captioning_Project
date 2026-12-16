import random

from captioning.data import TrainCaptionDataset, TrainCollator, create_splits, load_caption_data
from captioning.metrics import compute_all
from captioning.text import clean_caption, is_degenerate, to_training_text


def test_clean_caption_matches_baseline_rules():
    assert clean_caption("A dog, running (fast) in 2 parks!") == ["a", "dog", "running", "fast", "in", "parks"]
    assert to_training_text("  Two  Children PLAY. ") == "two children play"
    assert is_degenerate(clean_caption("Broken image."))


def test_splits_are_identical_to_baseline_algorithm():
    ids = [f"{i}.jpg" for i in range(8091)]
    train, val, test = create_splits(ids)
    # Reference implementation copied from baseline/data/prepare_data.py
    ref = sorted(ids)
    random.Random(42).shuffle(ref)
    assert test == ref[6472 + 809:]
    assert (len(train), len(val), len(test)) == (6472, 809, 810)
    assert not set(train) & set(test) and not set(val) & set(test)


def test_load_filters_degenerate_captions(tiny_dataset):
    data = load_caption_data(tiny_dataset)
    assert len(data.captions["img_00.jpg"]) == 5
    assert sum(len(v) for v in data.splits.values()) == 20


def test_caption_choice_changes_with_epoch(tiny_dataset):
    data = load_caption_data(tiny_dataset)
    ds = TrainCaptionDataset(data, "train", seed=0)
    picks = []
    for epoch in range(6):
        ds.set_epoch(epoch)
        picks.append(ds[0][1])
    assert len(set(picks)) > 1


def test_collator_uses_decoder_start_token_and_masks_padding(tiny_dataset, tiny_blip):
    processor, model = tiny_blip
    data = load_caption_data(tiny_dataset)
    ds = TrainCaptionDataset(data, "train")
    collate = TrainCollator(processor, bos_token_id=model.config.text_config.bos_token_id)
    from PIL import Image
    batch = collate([ds[0], (Image.new("RGB", (40, 40)), "a dog")])
    assert (batch["input_ids"][:, 0] == 5).all()               # [DEC], not [CLS]
    assert (batch["labels"][batch["attention_mask"] == 0] == -100).all()
    assert batch["pixel_values"].shape[-2:] == (32, 32)


def test_metrics_perfect_and_bad_captions():
    refs = [[["a", "dog", "runs", "on", "the", "grass"], ["a", "brown", "dog", "runs"]],
            [["two", "children", "play", "on", "the", "beach"]]]
    perfect = [["a", "dog", "runs", "on", "the", "grass"], ["two", "children", "play", "on", "the", "beach"]]
    bad = [["a", "red", "ball"], ["a", "man"]]
    good_scores = compute_all(refs, perfect, meteor=False)
    bad_scores = compute_all(refs, bad, meteor=False)
    assert good_scores["bleu-4"] > 0.9
    assert good_scores["cider"] > bad_scores["cider"]
    assert bad_scores["bleu-4"] < 0.2
