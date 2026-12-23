"""Generate captions with BLIP.

    python caption.py photo1.jpg photo2.jpg --model <checkpoint folder>
    python caption.py photo.jpg --prompt "a picture of"      # pretrained BLIP, no fine-tuning
"""

import argparse

import torch
from PIL import Image, ImageOps
from transformers import BlipForConditionalGeneration, BlipProcessor

PRETRAINED = "Salesforce/blip-image-captioning-base"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_path=PRETRAINED):
    processor = BlipProcessor.from_pretrained(model_path)
    model = BlipForConditionalGeneration.from_pretrained(model_path).to(DEVICE).eval()
    return processor, model


@torch.no_grad()
def generate(model, processor, images, prompt=None):
    """Caption a list of PIL images. Returns a list of strings.

    Beam search (3 beams) and no repeated 3-word phrases, which stops loops
    like "a man and a man". A prompt such as "a picture of" helps the
    pretrained model; the fine-tuned model doesn't need one.
    """
    inputs = processor(images=images, text=[prompt] * len(images) if prompt else None,
                       return_tensors="pt").to(DEVICE)
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
        out = model.generate(**inputs, num_beams=3, max_new_tokens=30, min_new_tokens=5,
                             no_repeat_ngram_size=3)
    captions = processor.batch_decode(out, skip_special_tokens=True)
    if prompt:  # drop the prompt from the front of each caption
        captions = [c[len(prompt):].strip() if c.startswith(prompt) else c for c in captions]
    return [c.strip() for c in captions]


def open_image(path):
    """Open a photo the right way up (phones store rotation separately)."""
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def caption_files(paths, model, processor, prompt=None, batch_size=16):
    captions = []
    for i in range(0, len(paths), batch_size):
        captions += generate(model, processor, [open_image(p) for p in paths[i:i + batch_size]], prompt)
    return captions


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", default=PRETRAINED)
    parser.add_argument("--prompt", default=None)
    args = parser.parse_args()

    processor, model = load_model(args.model)
    for path, caption in zip(args.images, caption_files(args.images, model, processor, args.prompt)):
        print(f"{path}: {caption}")
