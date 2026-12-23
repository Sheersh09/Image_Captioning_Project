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
REPO = "https://github.com/Sheersh09/Image_Captioning_Project"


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


RESULTS = """
| Model | BLEU-4 | METEOR | CIDEr |
|---|---|---|---|
| Pretrained BLIP | 0.253 | 0.431 | 0.672 |
| **Fine-tuned BLIP** | **0.342** | **0.556** | **0.973** |

Scores on the Flickr8k test set (810 images). On 85 real-world photos, the fine-tuned model's caption was better or equally good 86% of the time.
"""

with gr.Blocks(title="Image captioning: pretrained vs fine-tuned BLIP") as demo:
    gr.Markdown(
        "# Image captioning: pretrained vs fine-tuned BLIP\n"
        "Upload a photo to compare BLIP before and after fine-tuning on Flickr8k. "
        f"[Code on GitHub]({REPO})",
        elem_classes="center",
    )
    with gr.Row(equal_height=True):
        with gr.Column():
            image = gr.Image(type="pil", label="Photo", height=360)
            with gr.Row():
                clear = gr.ClearButton(value="Clear")
                run = gr.Button("Generate captions", variant="primary")
        with gr.Column():
            fine_tuned = gr.Textbox(label="Fine-tuned BLIP (Flickr8k)", lines=2)
            zero_shot = gr.Textbox(label="Pretrained BLIP (no fine-tuning)", lines=2)
            with gr.Accordion("How the two models compare", open=False):
                gr.Markdown(RESULTS)

    clear.add([image, fine_tuned, zero_shot])
    run.click(caption, inputs=image, outputs=[fine_tuned, zero_shot])

CSS = ".gradio-container {max-width: 1100px !important; margin: auto} .center {text-align: center}"

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo", font=gr.themes.GoogleFont("Inter")), css=CSS)
