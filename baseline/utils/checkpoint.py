"""
utils/checkpoint.py

save_best_model / load_model: minimal model-weight checkpointing. Saves the
decoder's weights whenever validation performance improves during a run, and
reloads them later for evaluation.

Deliberately NOT included: resuming an interrupted training run (no epoch
number, optimizer state, or AMP scaler state is saved). Each training run is
expected to go start-to-finish in one sitting; only the single
best-performing model's weights are kept. This is a narrower, simpler
contract than a full resumable-training checkpoint -- appropriate here
because the project's focus is the model architecture itself, not training
infrastructure.
"""

import os

import torch


def save_best_model(model: torch.nn.Module, path: str) -> None:
    """Save a model's weights to `path`.

    Args:
        model: the model whose state_dict() to save.
        path: destination .pt file. Parent directory created if missing.

    Writes to a temp file then renames into place -- cheap insurance so an
    interrupted write (e.g. a Colab disconnect mid-save) never leaves a
    half-written, unloadable file sitting at `path`.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(model.state_dict(), tmp_path)
    os.replace(tmp_path, path)


def load_model(model: torch.nn.Module, path: str, device: str = "cpu") -> None:
    """Load saved weights from `path` into `model`, in place.

    Args:
        model: module to load weights into.
        path: .pt file written by save_best_model.
        device: device to map the loaded weights onto.
    """
    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)