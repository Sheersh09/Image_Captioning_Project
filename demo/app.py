"""Gradio demo: caption a photo with pretrained BLIP and with BLIP fine-tuned on Flickr8k.

Runs on a free Hugging Face ZeroGPU Space: models are loaded once, and a GPU is
attached only while a caption is being generated (@spaces.GPU). Also runs on a
laptop CPU (`python app.py`). The fine-tuned model is read from the Hub repo
named in the MODEL_ID variable, set when the Space is created.
"""

import os

import gradio as gr
import torch
from transformers import BlipForConditionalGeneration, BlipProcessor

try:  # available on Hugging Face Spaces
    import spaces
    gpu = spaces.GPU
    DEVICE = "cuda"
except ImportError:  # running locally
    def gpu(fn):
        return fn
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

PRETRAINED = "Salesforce/blip-image-captioning-base"
FINE_TUNED = os.environ.get("MODEL_ID", PRETRAINED)


def load(model_id):
    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id).to(DEVICE).eval()
    return processor, model


MODELS = {"zero_shot": load(PRETRAINED), "fine_tuned": load(FINE_TUNED)}


def generate(name, image, prompt=None):
    processor, model = MODELS[name]
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = model.generate(**inputs, num_beams=3, max_new_tokens=30, min_new_tokens=5,
                             no_repeat_ngram_size=3)
    caption = processor.decode(out[0], skip_special_tokens=True).strip()
    return caption[len(prompt):].strip() if prompt and caption.startswith(prompt) else caption


@gpu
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
                 "Code: https://github.com/Sheersh09/Image_Captioning_Project"),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
