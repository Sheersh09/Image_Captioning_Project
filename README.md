# Image Captioning: from an attention LSTM to a fine-tuned vision-language model

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Colab T4](https://img.shields.io/badge/Trained%20on-Colab%20T4%20(free)-F9AB00?logo=googlecolab&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

Generate a one-sentence description of any photo. I built a classic
**CNN + attention LSTM** from scratch, measured where it stops improving, then
**fine-tuned BLIP**, a pre-trained vision-language transformer, on the same data
and test split so the two can be compared directly. Everything runs on a free
Colab GPU.

<p align="center"><img src="assets/test_image.jpg" width="480" alt="A man walking a golden retriever on a leash in a park"></p>

| Model | Caption for the photo above |
|---|---|
| Stage 1: ResNet50 + attention LSTM | *"a man and a woman walking on a sidewalk"* ❌ misses the dog, invents a woman |
| Stage 2a: BLIP, zero-shot | *"a man walking his dog"* ✅ right, but generic |
| Stage 2b: BLIP fine-tuned on Flickr8k | *"a man walking a white dog on a leash"* ✅ dog, leash and coat colour |

---

## Results (Flickr8k test set, 810 images)

| Model | BLEU-1 | BLEU-4 | METEOR* | CIDEr | Training |
|---|---|---|---|---|---|
| ResNet50 + attention LSTM, greedy | 0.615 | 0.200 | 0.418 | – | 10 epochs, 10.6M params |
| ResNet50 + attention LSTM, beam 3 | 0.631 | 0.218 | 0.430 | – | ″ |
| BLIP-base, zero-shot, beam 3 | 0.658 | 0.253 | 0.431 | 0.672 | none |
| **BLIP-base, fine-tuned, beam 3** | **0.748** | **0.342** | **0.556** | **0.973** | 5 epochs, ~18 min on a T4, ViT frozen |

**+57% BLEU-4 over the LSTM, +45% CIDEr over zero-shot BLIP.** Raw numbers and the
training log: [`results/`](results/).
\* NLTK's METEOR, which reads higher than the Java METEOR used in papers; compare it only within this table.

**What the baseline experiments showed** (10 epochs each, best validation BLEU-4):

| Variant | Val BLEU-4 | Takeaway |
|---|---|---|
| Baseline | 0.206 | matches the ~0.195 reported for this architecture on Flickr8k in *Show, Attend and Tell* |
| + stronger regularisation | 0.208 | within noise |
| + coverage (doubly-stochastic attention) penalty | 0.198 | fixed nothing measurable |

Three different tweaks landed within ±0.01, so the limit is the architecture,
not the hyper-parameters. That is the case for Stage 2.

**Fine-tuning BLIP** (validation CIDEr on 300 images after each epoch):

| Epoch | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Train loss | 2.114 | 1.958 | 1.885 | 1.842 | 1.824 |
| Val CIDEr | 0.998 | **1.050** | 1.029 | 1.049 | 1.044 |

Validation CIDEr peaks at epoch 2 while training loss keeps falling: on 6k
images the model starts memorising after two passes. The epoch-2 checkpoint is
the one evaluated.

**What fine-tuning changed** (test images, zero-shot → fine-tuned):

| Zero-shot BLIP | Fine-tuned BLIP | A human reference |
|---|---|---|
| a little girl on a skateboard | a little girl in pink pants and a white shirt is dancing on a sidewalk | a girl dances on a sidewalk |
| a football game being played | a football player in a red uniform is being held up by a referee | a football player in red and white is holding both hands up |
| a group of people playing a game of cricket | a group of men playing a game of croquet ❌ | people playing cricket on a field |

Fine-tuning taught the model Flickr8k's style: who, wearing what, doing what,
where. Average caption length went from 6.5 to 11.0 words. It also introduced
mistakes the pre-trained model didn't make (cricket → croquet). That is the
next thing to study.

---

## How it works

```mermaid
flowchart LR
    subgraph S1["Stage 1 · trained from scratch"]
        A[Image 224×224] --> B["ResNet50<br/>(frozen, ImageNet)"]
        B --> C["49 region<br/>vectors"]
        C --> D["Soft attention"]
        D --> E["LSTM decoder"]
        E --> F["caption"]
        E -. hidden state .-> D
    end
    subgraph S2["Stage 2 · transfer learning"]
        G[Image 384×384] --> H["ViT encoder<br/>(BLIP, frozen)"]
        H --> I["577 patch<br/>embeddings"]
        I --> J["BERT-style decoder<br/>cross-attention<br/>(fine-tuned)"]
        J --> K["caption"]
    end
```

* **Stage 1** learns everything except the image features from 32k Flickr8k
  captions. Attention heatmaps show which image region each word looked at.
* **Stage 2** starts from BLIP, which was pre-trained on millions of image–text
  pairs, and adapts its text decoder to Flickr8k captions with a small learning
  rate.

The ideas behind both stages (attention, teacher forcing, beam search,
transfer learning, mixed precision, the metrics) are written up in
**[docs/CONCEPTS.md](docs/CONCEPTS.md)**.

## Engineering highlights

- **Fair comparison by construction.** Both stages use the same image-level
  80/10/10 split (seed 42) and the same text normalisation. A unit test checks
  that the new split code reproduces the baseline's split exactly.
- **Found a train/inference mismatch most tutorials miss.** BLIP's `generate()`
  starts from a `[DEC]` token, while tokenized training text starts with
  `[CLS]`. The collator swaps it, and a test guards it.
- **Built for free GPUs.** fp16 mixed precision, gradient accumulation, frozen
  vision encoder, and training that **resumes automatically** after a Colab
  disconnect.
- **Fast feedback.** `pytest` runs the whole pipeline (data → loss → train →
  checkpoint → resume → evaluate → caption) on CPU in under 10 seconds, using a
  tiny randomly-initialised BLIP.
- **Scriptable.** Every step is a `python -m captioning.<step>` command; the
  notebooks just call them.

## Repository layout

```
├── src/captioning/          # Stage 2 package (pip install -e .)
│   ├── data.py              #   Flickr8k parsing, split, datasets, collators
│   ├── text.py              #   caption normalisation shared with Stage 1
│   ├── modeling.py          #   load BLIP, freeze encoder, generate
│   ├── train.py             #   fine-tuning loop (AMP, grad accumulation, resume)
│   ├── evaluate.py          #   caption a split + BLEU / METEOR / CIDEr
│   ├── metrics.py
│   └── predict.py           #   caption your own images
├── baseline/                # Stage 1: ResNet50 + attention LSTM (standalone scripts)
├── notebooks/
│   ├── 01_baseline_lstm.ipynb
│   └── 02_blip_finetune.ipynb
├── tests/                   # CPU tests with a tiny BLIP
├── results/                 # metrics.json files behind the tables above
├── docs/CONCEPTS.md         # the deep-learning concepts, explained
└── assets/
```

Large files (datasets, checkpoints, predictions) live on Google Drive, not in git.

## Quickstart

**On Colab (recommended: free T4 GPU).** Open `notebooks/02_blip_finetune.ipynb`
in Colab, or in VS Code with the Colab extension, and run the cells top to
bottom. You'll need a Kaggle API key for the dataset.

**Commands** (on any machine with a GPU):

```bash
pip install -e ".[train]"

# zero-shot score of pre-trained BLIP
python -m captioning.evaluate --prompt "a picture of" --out-dir outputs/zero_shot

# fine-tune (resumable), then score the test split
python -m captioning.train --output-dir outputs/blip_flickr8k --epochs 5
python -m captioning.evaluate --model outputs/blip_flickr8k/best --out-dir outputs/blip_flickr8k/test_eval

# caption your own photos
python -m captioning.predict my_photo.jpg --model outputs/blip_flickr8k/best
```

Without `--data-root`, Flickr8k is downloaded with `kagglehub`
(set `KAGGLE_USERNAME` and `KAGGLE_KEY`).

**Tests** (CPU, no downloads):

```bash
pip install -e ".[dev]" && pytest
```

## Roadmap

- [x] Stage 1: attention LSTM baseline + three ablations
- [x] Stage 2 code: BLIP fine-tuning, evaluation, tests
- [x] Stage 2 results: zero-shot and fine-tuned scores on the test split
- [ ] Unfreeze the vision encoder; tune decoding (beam width, length penalty)
- [ ] Wild set: 100–150 everyday photos from friends (streets, rooms, food, night, text), zero-shot vs fine-tuned, judged per category
- [ ] Scale up the data: Flickr30k, then MS-COCO; nocaps as an out-of-domain test
- [ ] Compare other captioners (GIT, Florence-2) and LoRA vs. full fine-tuning
- [ ] Error analysis: counting, colours, rare objects
- [ ] Gradio demo on Hugging Face Spaces

## References

- Xu et al., 2015. *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.*
- Li et al., 2022. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.*
- Vedantam et al., 2015. *CIDEr: Consensus-based Image Description Evaluation.*
- Dataset: Flickr8k (Hodosh et al., 2013), via Kaggle.
