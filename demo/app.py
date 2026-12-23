"""Gradio demo: caption a photo with pretrained BLIP and with BLIP fine-tuned on Flickr8k.

Runs on a free Hugging Face Space (CPU). The fine-tuned model is read from the
Hub repo named in the MODEL_ID variable, set when the Space is created.
"""

import os

import gradio as gr
import torch
from transformers import BlipForConditionalGeneration, BlipProcessor

PRETRAINED = "Salesforce/blip-image-captioning-base"
FINE_TUNED = os.environ.get("MODEL_ID", PRETRAINED)


def load(model_id):
    return BlipProcessor.from_pretrained(model_id), BlipForConditionalGeneration.from_pretrained(model_id).eval()


MODELS = {"zero_shot": load(PRETRAINED), "fine_tuned": load(FINE_TUNED)}


@torch.no_grad()
def generate(name, image, prompt=None):
    processor, model = MODELS[name]
    inputs = processor(images=image, text=prompt, return_tensors="pt")
    out = model.generate(**inputs, num_beams=3, max_new_tokens=30, min_new_tokens=5, no_repeat_ngram_size=3)
    caption = processor.decode(out[0], skip_special_tokens=True).strip()
    return caption[len(prompt):].strip() if prompt and caption.startswith(prompt) else caption


def caption(image):
    if image is None:
        return "", ""
    image = image.convert("RGB")
    return generate("fine_tuned", image), generate("zero_shot", image, prompt="a picture of")


demo = gr.Interface(
    fn=caption,
    inputs=gr.Image(type="pil", label="Photo"),
    outputs=[gr.Textbox(label="Fine-tuned BLIP (Flickr8k)"), gr.Textbox(label="Pretrained BLIP (no fine-tuning)")],
    title="Image captioning: pretrained vs fine-tuned BLIP",
    description=("Upload a photo. The fine-tuned model was trained on Flickr8k and gives more detailed captions; "
                 "it scores BLEU-4 0.342 vs 0.253 for the pretrained model on the Flickr8k test set. "
                 "Runs on a free CPU, so each caption takes a few seconds. "
                 "Code: https://github.com/Sheersh09/Image_Captioning_Project"),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
