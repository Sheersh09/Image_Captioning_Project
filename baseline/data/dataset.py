"""
data/dataset.py

Reusable, import-safe pieces shared by train.py and evaluate.py:

  - Vocabulary   : word <-> index mapping, built once by prepare_data.py and
                   reloaded (via Vocabulary.load) everywhere else.
  - FlickrDataset: maps (image, caption) pairs to (feature, numericalized
                   caption) pairs, reading features from an in-memory dict
                   (not disk) -- see data/extract_features.py.
  - collate_fn   : pads a batch of variable-length caption tensors.

This module contains NO top-level executable code -- it is safe to `import`
from anywhere without triggering side effects.
"""

import json
import os
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

# Special-token ids. Fixed across the whole project so every file that
# hardcodes e.g. "pad index 0" stays consistent.
PAD_TOKEN, START_TOKEN, END_TOKEN, UNK_TOKEN = "<pad>", "<start>", "<end>", "<unk>"
PAD_IDX, START_IDX, END_IDX, UNK_IDX = 0, 1, 2, 3


class Vocabulary:
    """Bidirectional word <-> index mapping with a frequency-capped vocab.

    Words appearing fewer than `min_freq` times in the training captions are
    mapped to <unk> instead of getting their own index. This keeps the
    embedding table small and avoids the decoder ever needing to predict a
    word it saw once.
    """

    def __init__(self, min_freq: int = 5):
        """Create an empty vocabulary. Call `build` or `load` to populate it."""
        self.min_freq = min_freq
        self.word2idx = {PAD_TOKEN: PAD_IDX, START_TOKEN: START_IDX,
                          END_TOKEN: END_IDX, UNK_TOKEN: UNK_IDX}
        self.idx2word = {idx: word for word, idx in self.word2idx.items()}

    def __len__(self) -> int:
        """Number of tokens in the vocabulary, including the 4 special tokens."""
        return len(self.word2idx)

    def build(self, tokenized_captions: list) -> None:
        """Populate word2idx/idx2word from a list of already-tokenized captions.

        Args:
            tokenized_captions: list of token lists, e.g. [["a", "dog", "runs"], ...].
                Only captions from the TRAINING split should be passed in here --
                building the vocab from val/test captions would leak information
                about words the model is never meant to have "seen" via training.
        """
        counts = Counter(tok for caption in tokenized_captions for tok in caption)
        next_idx = len(self.word2idx)  # 4, right after the special tokens
        for word, freq in sorted(counts.items()):  # sorted() -> deterministic ids
            if freq >= self.min_freq and word not in self.word2idx:
                self.word2idx[word] = next_idx
                self.idx2word[next_idx] = word
                next_idx += 1

    def numericalize(self, tokens: list) -> list:
        """Convert a list of word tokens to a list of ints, wrapped with <start>/<end>.

        Unknown words map to <unk> rather than raising a KeyError.
        """
        ids = [START_IDX]
        ids.extend(self.word2idx.get(tok, UNK_IDX) for tok in tokens)
        ids.append(END_IDX)
        return ids

    def denumericalize(self, ids: list) -> list:
        """Convert a list of ints back to word tokens, stopping at <end> and
        dropping <pad>/<start>/<end> so callers get clean, readable words."""
        words = []
        for idx in ids:
            if idx == END_IDX:
                break
            if idx in (PAD_IDX, START_IDX):
                continue
            words.append(self.idx2word.get(idx, UNK_TOKEN))
        return words

    def save(self, path: str) -> None:
        """Serialize this vocabulary to a JSON file."""
        payload = {
            "min_freq": self.min_freq,
            # JSON object keys must be strings, so idx2word keys are stringified
            # and converted back to int in `load`.
            "word2idx": self.word2idx,
            "idx2word": {str(idx): word for idx, word in self.idx2word.items()},
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        """Reconstruct a Vocabulary previously written by `save`."""
        with open(path, "r") as f:
            payload = json.load(f)
        vocab = cls(min_freq=payload["min_freq"])
        vocab.word2idx = payload["word2idx"]
        vocab.idx2word = {int(idx): word for idx, word in payload["idx2word"].items()}
        return vocab


class FlickrDataset(Dataset):
    """Maps (image, caption) pairs to (feature tensor, numericalized caption).

    Each image contributes one sample per caption it has (Flickr8k has 5
    captions/image), so a single epoch sees every caption, not just one per
    image. Splitting by image (done in prepare_data.py) still guarantees no
    image's captions cross the train/val/test boundary.
    """

    def __init__(self, image_ids: list, captions_by_image: dict,
                 features_dict: dict, vocab: "Vocabulary"):
        """
        Args:
            image_ids: image filenames belonging to this split (train/val/test).
            captions_by_image: {image_filename: [ [tok, tok, ...], ... ]} -- the
                cleaned, tokenized (but not yet numericalized) captions produced
                by prepare_data.py.
            features_dict: {image_filename: (49, 2048) tensor} -- the WHOLE
                feature set, already loaded into memory (see
                data/extract_features.py's ensure_local_features). Every
                __getitem__ call below is a pure dict lookup, no disk I/O.
            vocab: a built/loaded Vocabulary used to numericalize captions on
                the fly.
        """
        self.features_dict = features_dict
        self.vocab = vocab
        # Flatten to one (image_id, caption_tokens) pair per sample.
        self.samples = [
            (image_id, caption)
            for image_id in image_ids
            for caption in captions_by_image[image_id]
        ]

    def __len__(self) -> int:
        """Number of (image, caption) samples in this split."""
        return len(self.samples)

    def __getitem__(self, index: int):
        """Returns (feature, caption_ids) for one (image, caption) sample.

        feature:     FloatTensor (49, 2048) -- cached spatial ResNet50 features.
        caption_ids: LongTensor (caption_len,) -- <start> ... words ... <end>.
        """
        image_id, tokens = self.samples[index]
        feature = self.features_dict[image_id]  # (49, 2048), already in memory
        caption_ids = torch.tensor(self.vocab.numericalize(tokens), dtype=torch.long)
        return feature, caption_ids


def collate_fn(batch: list):
    """Pads a batch of (feature, caption_ids) pairs to the batch's max caption length.

    Args:
        batch: list of (feature (49, 2048), caption_ids (var_len,)) tuples, as
            produced by FlickrDataset.__getitem__ and handed in by the DataLoader.

    Returns:
        features: FloatTensor (batch, 49, 2048) -- stacked, all the same shape already.
        captions: LongTensor (batch, max_len) -- right-padded with PAD_IDX.
        lengths:  LongTensor (batch,) -- true (unpadded) length of each caption,
                  including <start>/<end>, used to build the loss mask in train.py.
    """
    features, captions = zip(*batch)
    features = torch.stack(features, dim=0)  # (batch, 49, 2048)
    lengths = torch.tensor([len(c) for c in captions], dtype=torch.long)  # (batch,)
    captions = pad_sequence(captions, batch_first=True, padding_value=PAD_IDX)  # (batch, max_len)
    return features, captions, lengths
