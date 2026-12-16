"""
evaluate.py

Test-set evaluation for a trained DecoderRNN:
  - Greedy-decode every test image and score corpus BLEU-1..4 + METEOR.
  - Optional beam search (reachable via `use_beam=True` at the bottom of this
    file) as an alternative decoding strategy -- useful for a qualitative
    greedy-vs-beam comparison table, not a different model.
  - Attention-heatmap visualization for a handful of sample test images,
    showing which of the 49 image regions the decoder attended to while
    generating each word.

Like train.py, this only ever loads CACHED (49, 2048) features -- the
EncoderCNN itself is not re-run here.
"""

import json
import os
import random

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image

from data.dataset import END_IDX, START_IDX, Vocabulary
from data.extract_features import ensure_local_features
from data.prepare_data import CAPTIONS_JSON_PATH, DRIVE_ROOT, DATASET_NAME, IMAGES_DIR, SPLITS_PATH, VOCAB_PATH
from models.decoder import DecoderRNN
from utils.checkpoint import load_model
from utils.metrics import compute_bleu, compute_meteor

CHECKPOINT_DIR = os.path.join(DRIVE_ROOT, DATASET_NAME, "checkpoints")
ATTENTION_PLOTS_DIR = os.path.join(DRIVE_ROOT, DATASET_NAME, "attention_plots")
LOCAL_FEATURES_PATH = "/content/features.pt"

EMBED_DIM = 256
DECODER_DIM = 512
ATTENTION_DIM = 256
ENCODER_DIM = 2048

MAX_DECODE_LEN = 20
BEAM_WIDTH = 3
NUM_ATTENTION_SAMPLES = 5
VIZ_SEED = 123  # fixed seed so the same sample images get visualized every run
DISPLAY_IMAGE_SIZE = 224  # must match the resolution features were extracted at


@torch.no_grad()
def beam_search_decode(decoder: DecoderRNN, features: torch.Tensor,
                        beam_width: int = BEAM_WIDTH, max_len: int = MAX_DECODE_LEN,
                        start_idx: int = START_IDX, end_idx: int = END_IDX) -> list:
    """Beam-search decoding for a single image, as an alternative to
    DecoderRNN.generate_greedy. Reuses the trained decoder's own submodules
    (embedding / attention / lstm_cell / fc_out) one step at a time -- this
    lives here rather than in decoder.py because beam search is an
    evaluation-time DECODING STRATEGY, not part of the model architecture
    itself (the spec's forward()/generate_greedy() are unaffected either way).

    Args:
        decoder: trained DecoderRNN in eval() mode.
        features: (1, 49, encoder_dim) cached features for ONE image.
        beam_width: number of hypotheses kept alive at each step.
        max_len: hard cap on generated length (including <start>/<end>).
        start_idx / end_idx: special-token ids.

    Returns:
        token_ids: python list[int], the single best-scoring completed
        sequence (or best partial sequence if max_len was hit first), chosen
        by length-normalized cumulative log-probability so beam search
        doesn't systematically prefer short captions.
    """
    device = features.device
    h0, c0 = decoder.init_hidden_state(features)  # (1, decoder_dim) each

    # Each beam: (token_ids, cumulative_log_prob, h, c)
    beams = [([start_idx], 0.0, h0, c0)]
    completed = []

    for _ in range(max_len - 1):
        if not beams:
            break
        candidates = []
        for tokens, log_prob, h, c in beams:
            input_token = torch.tensor([tokens[-1]], device=device)  # (1,)
            embedding = decoder.embedding(input_token)  # (1, embed_dim)
            context, _alpha = decoder.attention(features, h)  # (1, encoder_dim)
            lstm_input = torch.cat([embedding, context], dim=1)  # (1, embed_dim + encoder_dim)
            new_h, new_c = decoder.lstm_cell(lstm_input, (h, c))  # (1, decoder_dim) each
            step_logits = decoder.fc_out(new_h)  # (1, vocab_size)
            log_probs = F.log_softmax(step_logits, dim=1).squeeze(0)  # (vocab_size,)

            topk_log_probs, topk_ids = log_probs.topk(beam_width)
            for lp, idx in zip(topk_log_probs.tolist(), topk_ids.tolist()):
                candidates.append((tokens + [idx], log_prob + lp, new_h, new_c))

        # Keep only the overall top `beam_width` candidates across ALL beams
        # (not top-k per beam), which is what makes this beam search rather
        # than `beam_width` independent greedy searches.
        candidates.sort(key=lambda item: item[1], reverse=True)
        top_candidates = candidates[:beam_width]

        beams = []
        for tokens, log_prob, h, c in top_candidates:
            if tokens[-1] == end_idx:
                completed.append((tokens, log_prob))
            else:
                beams.append((tokens, log_prob, h, c))

    if not completed:  # max_len was hit before any beam produced <end>
        completed = [(tokens, log_prob) for tokens, log_prob, _, _ in beams]

    # Length-normalized score: without this, beam search systematically
    # favors short sequences, since every extra token can only add a
    # (negative) log-probability.
    best_tokens, _ = max(completed, key=lambda item: item[1] / len(item[0]))
    return best_tokens


@torch.no_grad()
def decode_test_set(decoder: DecoderRNN, test_ids: list, features_dict: dict,
                     captions_by_image: dict, vocab: Vocabulary, device: str,
                     use_beam: bool = False) -> tuple:
    """Decode every test image and pair each hypothesis with its references.

    Args:
        decoder: trained DecoderRNN in eval() mode.
        test_ids: image filenames in the test split.
        features_dict: {image_id: (49, 2048) tensor} -- already in memory.
        captions_by_image: {image_id: [tokenized_caption, ...]} ground truth.
        vocab: Vocabulary, for turning generated ids back into words.
        device: "cuda" or "cpu".
        use_beam: if True, decode with beam_search_decode instead of the
            decoder's built-in greedy generate_greedy.

    Returns:
        references: list of lists of tokenized reference captions (BLEU/METEOR format).
        hypotheses: list of tokenized generated captions, same order as references.
    """
    decoder.eval()
    references, hypotheses = [], []
    for image_id in test_ids:
        feature = features_dict[image_id].unsqueeze(0).to(device)  # (1, 49, encoder_dim)

        if use_beam:
            token_ids = beam_search_decode(decoder, feature)
        else:
            token_ids, _alphas = decoder.generate_greedy(feature, max_len=MAX_DECODE_LEN)

        hypotheses.append(vocab.denumericalize(token_ids))
        references.append(captions_by_image[image_id])
    return references, hypotheses


def visualize_attention(image: Image.Image, words: list, alphas: torch.Tensor,
                         save_path: str = None) -> None:
    """Plot one subplot per generated word, overlaying its attention map on the image.

    Args:
        image: PIL Image, ALREADY resized to 224x224 (same resolution the
            49-region 7x7 feature grid was extracted from), so the upsampled
            attention map lines up with the image pixels.
        words: list of generated word tokens (output of Vocabulary.denumericalize).
        alphas: (num_words, 49) attention weights -- row i is the attention
            distribution used to generate words[i]. Callers must slice
            generate_greedy's raw alphas down to `alphas[:len(words)]` first,
            since generate_greedy's last alpha row corresponds to predicting
            <end>, which denumericalize() does not include as a word.
        save_path: if given, also saves the figure to this path.
    """
    num_words = len(words)
    cols = min(5, max(num_words, 1))
    rows = (num_words + cols - 1) // cols or 1
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = axes.flatten() if num_words > 1 else [axes]

    for i, word in enumerate(words):
        # (49,) -> (1, 1, 7, 7) -> bilinear upsample -> (1, 1, 224, 224) -> (224, 224)
        att_map = alphas[i].view(1, 1, 7, 7)
        att_map = F.interpolate(att_map, size=(DISPLAY_IMAGE_SIZE, DISPLAY_IMAGE_SIZE),
                                 mode="bilinear", align_corners=False)
        att_map = att_map.squeeze().cpu().numpy()

        axes[i].imshow(image)
        axes[i].imshow(att_map, alpha=0.6, cmap="jet")
        axes[i].set_title(word, fontsize=10)
        axes[i].axis("off")

    for ax in axes[num_words:]:
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()
    plt.close(fig)


@torch.no_grad()
def visualize_sample_images(decoder: DecoderRNN, test_ids: list, features_dict: dict,
                             vocab: Vocabulary, device: str,
                             num_samples: int = NUM_ATTENTION_SAMPLES) -> None:
    """Run greedy decoding with attention on a handful of test images and
    plot the resulting heatmaps, so attention quality can be checked by eye.

    Args:
        decoder: trained DecoderRNN in eval() mode.
        test_ids: image filenames in the test split.
        features_dict: {image_id: (49, 2048) tensor} -- already in memory.
        vocab: Vocabulary, for turning generated ids back into words.
        device: "cuda" or "cpu".
        num_samples: how many test images to visualize.
    """
    rng = random.Random(VIZ_SEED)
    sample_ids = rng.sample(test_ids, min(num_samples, len(test_ids)))

    for image_id in sample_ids:
        feature = features_dict[image_id].unsqueeze(0).to(device)  # (1, 49, encoder_dim)
        token_ids, alphas = decoder.generate_greedy(feature, max_len=MAX_DECODE_LEN)
        words = vocab.denumericalize(token_ids)
        # See visualize_attention's docstring for why this slice is needed.
        aligned_alphas = alphas[:len(words)]

        image = Image.open(os.path.join(IMAGES_DIR, image_id)).convert("RGB").resize(
            (DISPLAY_IMAGE_SIZE, DISPLAY_IMAGE_SIZE)
        )
        save_path = os.path.join(ATTENTION_PLOTS_DIR, f"{image_id}.png")
        print(f"{image_id}: {' '.join(words)}")
        visualize_attention(image, words, aligned_alphas, save_path=save_path)


def main():
    """Load the best checkpoint and run full test-set evaluation."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    vocab = Vocabulary.load(VOCAB_PATH)
    with open(SPLITS_PATH, "r") as f:
        splits = json.load(f)
    with open(CAPTIONS_JSON_PATH, "r") as f:
        captions_by_image = json.load(f)
    test_ids = splits["test"]
    print(f"Loaded vocab ({len(vocab)} tokens), {len(test_ids)} test images.")

    features_dict = ensure_local_features(IMAGES_DIR, LOCAL_FEATURES_PATH, device)

    decoder = DecoderRNN(
        vocab_size=len(vocab), embed_dim=EMBED_DIM, encoder_dim=ENCODER_DIM,
        decoder_dim=DECODER_DIM, attention_dim=ATTENTION_DIM,
    ).to(device)
    best_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    load_model(decoder, best_path, device=device)
    decoder.eval()
    print(f"Loaded weights from {best_path}")

    # --- Greedy decoding: the required evaluation path ----------------------
    references, hypotheses = decode_test_set(
        decoder, test_ids, features_dict, captions_by_image, vocab, device, use_beam=False
    )
    bleu_scores = compute_bleu(references, hypotheses)
    meteor = compute_meteor(references, hypotheses)
    print("\n--- Greedy decoding ---")
    for name, score in bleu_scores.items():
        print(f"  {name}: {score:.4f}")
    print(f"  meteor: {meteor:.4f}")

    # --- Beam search: optional, reachable via use_beam=True ------------------
    use_beam = True
    if use_beam:
        beam_references, beam_hypotheses = decode_test_set(
            decoder, test_ids, features_dict, captions_by_image, vocab, device, use_beam=True
        )
        beam_bleu_scores = compute_bleu(beam_references, beam_hypotheses)
        beam_meteor = compute_meteor(beam_references, beam_hypotheses)
        print(f"\n--- Beam search (width={BEAM_WIDTH}) ---")
        for name, score in beam_bleu_scores.items():
            print(f"  {name}: {score:.4f}")
        print(f"  meteor: {beam_meteor:.4f}")

        print("\n--- Greedy vs. beam, a few examples ---")
        for image_id, greedy_words, beam_words in list(zip(test_ids, hypotheses, beam_hypotheses))[:5]:
            print(f"  {image_id}")
            print(f"    greedy: {' '.join(greedy_words)}")
            print(f"    beam:   {' '.join(beam_words)}")

    # --- Attention heatmaps for a handful of sample images --------------------
    print("\n--- Attention heatmaps ---")
    visualize_sample_images(decoder, test_ids, features_dict, vocab, device)


if __name__ == "__main__":
    main()