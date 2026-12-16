"""
predict.py

Run the trained model on a single, arbitrary image -- not necessarily one
from the Flickr8k dataset -- and generate a caption for it.

Unlike train.py/evaluate.py, which read pre-extracted features from the
single cached feature file (features.pt), this runs the frozen encoder
FRESH on whatever image is given, since a genuinely new image has no cached
feature by definition. Same model, same weights -- just a different entry
point into it.
"""

import os

import torch
from PIL import Image
from torchvision import transforms

from data.dataset import PAD_IDX, Vocabulary
from data.prepare_data import VOCAB_PATH
from evaluate import CHECKPOINT_DIR, beam_search_decode, visualize_attention
from models.decoder import DecoderRNN
from models.encoder import EncoderCNN
# CHECKPOINT_DIR comes from evaluate.py (baseline checkpoints/), not train.py
# (which points at the coverage experiment), so predict and evaluate use the same model.
from train import ATTENTION_DIM, DECODER_DIM, EMBED_DIM, ENCODER_DIM, MAX_DECODE_LEN
from utils.checkpoint import load_model

DISPLAY_IMAGE_SIZE = 224

_transform = transforms.Compose([
    transforms.Resize((DISPLAY_IMAGE_SIZE, DISPLAY_IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_trained_model(device: str):
    """Load the vocabulary, frozen encoder, and trained decoder weights.

    Call this ONCE per session -- loading ResNet50 + the trained decoder is
    the slow part -- and reuse the returned objects across multiple
    caption_image() calls.

    Returns:
        (encoder, decoder, vocab), all ready for inference.
    """
    vocab = Vocabulary.load(VOCAB_PATH)

    encoder = EncoderCNN().to(device)
    encoder.eval()

    decoder = DecoderRNN(
        vocab_size=len(vocab), embed_dim=EMBED_DIM, encoder_dim=ENCODER_DIM,
        decoder_dim=DECODER_DIM, attention_dim=ATTENTION_DIM, pad_idx=PAD_IDX,
    ).to(device)
    best_model_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    load_model(decoder, best_model_path, device=device)
    decoder.eval()

    print(f"Loaded model (vocab={len(vocab)} tokens) from {best_model_path}")
    return encoder, decoder, vocab


def caption_image(image_path: str, encoder, decoder, vocab, device: str,
                   use_beam: bool = False, show_attention: bool = True) -> str:
    """Generate a caption for a single arbitrary image.

    Args:
        image_path: path to any .jpg/.png -- does NOT need to be from
            Flickr8k or have a pre-cached feature.
        encoder, decoder, vocab: from load_trained_model().
        device: "cuda" or "cpu".
        use_beam: beam search (generally more accurate; no attention
            visualization) vs. greedy (slightly less accurate; supports the
            attention heatmap).
        show_attention: if True and use_beam is False, plots the attention
            heatmap for the generated caption.

    Returns:
        The generated caption as a string.
    """
    image = Image.open(image_path).convert("RGB")
    image_resized = image.resize((DISPLAY_IMAGE_SIZE, DISPLAY_IMAGE_SIZE))
    image_tensor = _transform(image).unsqueeze(0).to(device)  # (1, 3, 224, 224)

    with torch.no_grad():
        features = encoder(image_tensor)  # (1, 49, 2048) -- computed fresh, not from the cache

    if use_beam:
        token_ids = beam_search_decode(decoder, features, max_len=MAX_DECODE_LEN)
        words = vocab.denumericalize(token_ids)
        caption = " ".join(words)
        print(f"Caption (beam search): {caption}")
        return caption

    token_ids, alphas = decoder.generate_greedy(features, max_len=MAX_DECODE_LEN)
    words = vocab.denumericalize(token_ids)
    caption = " ".join(words)
    print(f"Caption (greedy): {caption}")

    if show_attention and len(words) > 0:
        visualize_attention(image_resized, words, alphas[:len(words)])

    return caption
