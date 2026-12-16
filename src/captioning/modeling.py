"""Loading BLIP and generating captions."""

from __future__ import annotations

import torch

DEFAULT_MODEL = "Salesforce/blip-image-captioning-base"


def load_blip(model_name_or_path: str = DEFAULT_MODEL, device: str | None = None):
    """Load processor + model from the Hugging Face Hub or a local checkpoint folder."""
    from transformers import BlipForConditionalGeneration, BlipProcessor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = BlipProcessor.from_pretrained(model_name_or_path)
    model = BlipForConditionalGeneration.from_pretrained(model_name_or_path).to(device)
    return processor, model


def freeze_vision_encoder(model, freeze: bool = True) -> None:
    """Freeze (or unfreeze) the ViT image encoder.

    The vision encoder already produces good image features from pre-training.
    Freezing it means only the text decoder learns the Flickr caption style:
    roughly half the trainable parameters, less GPU memory, faster steps, and
    less risk of overfitting a small dataset.
    """
    for p in model.vision_model.parameters():
        p.requires_grad = not freeze


def count_parameters(model) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


@torch.no_grad()
def generate_captions(model, processor, pixel_values: torch.Tensor, *, num_beams: int = 3,
                      max_new_tokens: int = 30, min_new_tokens: int = 5,
                      repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 3,
                      prompt: str | None = None) -> list[str]:
    """Generate one caption per image in the batch.

    Decoding knobs (all exposed on the CLI):
      num_beams             beam search width; 1 = greedy
      no_repeat_ngram_size  forbids repeating any n-gram -- directly targets
                            the "a woman and a woman" failure seen in the baseline
      min_new_tokens        stops degenerate one-word captions
      prompt                optional text prefix, e.g. "a picture of" (zero-shot BLIP
                            is usually run this way; fine-tuned runs use no prompt)
    """
    model.eval()
    device = next(model.parameters()).device
    kwargs = dict(
        pixel_values=pixel_values.to(device),
        num_beams=num_beams,
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )
    if prompt:
        enc = processor.tokenizer([prompt] * pixel_values.size(0), return_tensors="pt")
        kwargs["input_ids"] = enc["input_ids"].to(device)
        kwargs["attention_mask"] = enc["attention_mask"].to(device)
    out = model.generate(**kwargs)
    captions = processor.batch_decode(out, skip_special_tokens=True)
    if prompt:
        captions = [c[len(prompt):].strip() if c.lower().startswith(prompt.lower()) else c
                    for c in captions]
    return [c.strip() for c in captions]
