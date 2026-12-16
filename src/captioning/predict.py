"""Caption your own images.

    python -m captioning.predict assets/test_image.jpg --model outputs/blip_flickr8k/best
    python -m captioning.predict photo1.jpg photo2.jpg --model Salesforce/blip-image-captioning-base --prompt "a picture of"
"""

from __future__ import annotations

import argparse

import torch
from PIL import Image

from .evaluate import add_generation_args, generation_kwargs
from .modeling import DEFAULT_MODEL, generate_captions, load_blip


def caption_images(paths, model, processor, **gen_kwargs) -> list[str]:
    images = [Image.open(p).convert("RGB") for p in paths]
    pixel_values = processor(images=images, return_tensors="pt")["pixel_values"]
    return generate_captions(model, processor, pixel_values, **gen_kwargs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+")
    p.add_argument("--model", default=DEFAULT_MODEL)
    add_generation_args(p)
    args = p.parse_args(argv)
    processor, model = load_blip(args.model)
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        captions = caption_images(args.images, model, processor, **generation_kwargs(args))
    for path, caption in zip(args.images, captions):
        print(f"{path}: {caption}")


if __name__ == "__main__":
    main()
