# Image Captioning: from an attention LSTM to a fine-tuned vision-language model

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Colab T4](https://img.shields.io/badge/Trained%20on-Colab%20T4%20(free)-F9AB00?logo=googlecolab&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/butcher0911/image-captioning-demo)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-blip--flickr8k--captioner-blue)](https://huggingface.co/butcher0911/blip-flickr8k-captioner)

Generate a one-sentence description of any photo. I built a classic
**CNN + attention LSTM** from scratch, measured where it stops improving, then
**fine-tuned BLIP**, a pre-trained vision-language transformer, on the same data
and test split so the two can be compared directly. Everything runs on a free
Colab GPU.

**Try it:** [live demo](https://huggingface.co/spaces/butcher0911/image-captioning-demo): upload a photo and compare the two models side by side. The fine-tuned model is on the Hugging Face Hub as [`butcher0911/blip-flickr8k-captioner`](https://huggingface.co/butcher0911/blip-flickr8k-captioner).

<p align="center"><img src="assets/test_image.jpg" width="360" alt="Sunset over a rocky beach at low tide, with two people standing on the rocks"></p>

| Model | Caption for my photo above |
|---|---|
| BLIP, zero-shot | *"a person walking on the beach"*: right scene, but vague |
| BLIP fine-tuned on Flickr8k | *"a man is walking on the beach at sunset"*: adds the sunset |

Captions come from the live demo. The fine-tuned model adds detail like *sunset*, but neither model notices the rocks and tide pools, and it guesses "a man" for two small figures. These are typical of the limits covered in the [wild-set results](#real-world-photos-wild-set).

---

## Results (Flickr8k test set, 810 images)

| Model | BLEU-1 | BLEU-4 | METEOR* | CIDEr | Training |
|---|---|---|---|---|---|
| ResNet50 + attention LSTM, greedy | 0.615 | 0.200 | 0.418 | – | 10 epochs, 10.6M params |
| ResNet50 + attention LSTM, beam 3 | 0.631 | 0.218 | 0.430 | – | ″ |
| BLIP-base, zero-shot, beam 3 | 0.658 | 0.253 | 0.431 | 0.672 | none |
| **BLIP-base, fine-tuned, beam 3** | **0.748** | **0.342** | **0.556** | **0.973** | 5 epochs, ~18 min on a T4, ViT frozen |

**+57% BLEU-4 over the LSTM, +45% CIDEr over zero-shot BLIP.** Raw numbers and the
training log: [`results/`](results/). (Produced with an earlier, longer version of
`blip/` using the same settings: batch 32, lr 2e-5, frozen image encoder.)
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

### Real-world photos ("wild set")

Benchmarks only show how a model does on its own kind of data. To see whether
fine-tuning on Flickr8k helps or hurts on everyday photos, I collected **85
phone photos from friends**: Indian streets and food, Swiss towns, animals,
vehicles, night scenes, signs. Both BLIP versions captioned each one, and each
pair was judged by hand: which caption describes the photo better?

| Verdict | Photos |
|---|---|
| Fine-tuned better | **41** (48%) |
| Both equally good | 32 (38%) |
| Zero-shot better | 9 (11%) |
| Both wrong | 3 (4%) |

**Fine-tuned is better or as good on 86% of real-world photos.** By category:

| Category | Photos | Fine-tuned better | Both good | Zero-shot better | Both wrong |
|---|---|---|---|---|---|
| Animals | 20 | 11 | 8 | 0 | 1 |
| Vehicles | 11 | 6 | 3 | 2 | 0 |
| Food | 10 | 6 | 2 | 2 | 0 |
| Nature | 9 | 3 | 3 | 2 | 1 |
| Places | 9 | 1 | 6 | 2 | 0 |
| Streets | 8 | 2 | 4 | 1 | 1 |
| People | 6 | 4 | 2 | 0 | 0 |
| Objects | 5 | 4 | 1 | 0 | 0 |
| Night | 4 | 2 | 2 | 0 | 0 |
| Text / signs | 3 | 2 | 1 | 0 | 0 |

- **What fine-tuning added: detail.** *"three white ducks are swimming in a pond"*
  vs. *"ducks swimming in a pond"*; *"two blue and gold macaws"* vs. *"two parrots"*;
  *"a silver plate with two slices of toasted bread"* vs. *"a plate of food"*.
- **What it cost:** some world knowledge (zero-shot names *"an air india plane"*,
  fine-tuned says *"a red and white airplane"*), and occasional wrong details
  (a parked car described as driving, a woman described as a man). A few captions
  are also inconsistent, e.g. a highway called a rural road.
- **Where both fail, the limits of a 0.25B-parameter captioner:** exact species
  (a goose called a duck, a squirrel called a monkey), dish names (noodles called
  pasta), reading text (*"Belgique Bites"* read as *"deluxe bits"*) and landmarks
  (a Swiss waterfall called Niagara).

Every caption and verdict, with a note on each: [`results/wild_set_verdicts.csv`](results/wild_set_verdicts.csv).
The photos stay private.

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
  80/10/10 split (seed 42) and the same caption cleaning. A test checks that
  the BLIP code reproduces the baseline's split exactly.
- **Found a train/inference mismatch most tutorials miss.** BLIP's `generate()`
  starts every caption from a `[DEC]` token, while tokenized training text
  starts with `[CLS]`. Training swaps it so the model learns what it is later
  asked to do.
- **Fits a free GPU.** fp16 mixed precision and a frozen image encoder: 5 epochs
  in about 18 minutes on a Colab T4.
- **Deployed for free.** The demo runs on a ZeroGPU Space: a GPU is attached only while a
  caption is generated. (Hugging Face moved free CPU Spaces behind its PRO plan in 2026;
  ZeroGPU is still free for personal accounts, with PyTorch pinned to a supported version.)
- **Small and readable.** Stage 2 is four short scripts (~300 lines) you can run
  directly; the notebook just calls them.

## Repository layout

```
├── baseline/                # Stage 1: ResNet50 + attention LSTM
├── blip/                    # Stage 2: BLIP fine-tuning
│   ├── data.py              #   Flickr8k loading, split, training batches
│   ├── train.py             #   fine-tune, keep the best epoch
│   ├── evaluate.py          #   caption the test split, BLEU / METEOR / CIDEr
│   └── caption.py           #   caption any photo
├── demo/app.py              # Gradio demo (Hugging Face Space)
├── notebooks/
│   ├── 01_baseline_lstm.ipynb
│   └── 02_blip_finetune.ipynb
├── results/                 # metrics behind the tables above
├── tests/test_data.py       # the split matches the baseline's
├── docs/CONCEPTS.md         # the deep-learning concepts, explained
└── assets/
```

Datasets, model checkpoints and the wild-set photos live on Google Drive, not in git.

## Quickstart

**Use the model** (no training needed):

```python
from transformers import BlipForConditionalGeneration, BlipProcessor
processor = BlipProcessor.from_pretrained("butcher0911/blip-flickr8k-captioner")
model = BlipForConditionalGeneration.from_pretrained("butcher0911/blip-flickr8k-captioner")
```

The demo also has an API ("Use via API" at the bottom of the Space).

**Train and evaluate it yourself on Colab (free T4 GPU):** open `notebooks/02_blip_finetune.ipynb` and run the
cells top to bottom. You'll need a Kaggle API key for the dataset.

**Commands** (from the `blip/` folder, on a machine with a GPU):

```bash
pip install -r ../requirements.txt

python evaluate.py --data <flickr8k folder> --prompt "a picture of" --out results/zero_shot
python train.py    --data <flickr8k folder> --out runs/blip_flickr8k
python evaluate.py --data <flickr8k folder> --model runs/blip_flickr8k/best --out results/fine_tuned
python caption.py  my_photo.jpg --model runs/blip_flickr8k/best
```

The Flickr8k folder is the Kaggle dataset `adityajn105/flickr8k` (`Images/` + `captions.txt`).

## Roadmap

- [x] Stage 1: attention LSTM baseline + three ablations
- [x] Stage 2: fine-tuned BLIP, evaluated on the same test split
- [x] Wild set: 85 everyday photos from friends, zero-shot vs fine-tuned, judged per category
- [x] Live demo on a Hugging Face Space (ZeroGPU) + model on the Hub
- [ ] Build vs. buy: fine-tuned BLIP vs. a hosted multimodal API on the wild set (quality, latency, cost per 1,000 images)

## References

- Xu et al., 2015. *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention.*
- Li et al., 2022. *BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.*
- Vedantam et al., 2015. *CIDEr: Consensus-based Image Description Evaluation.*
- Dataset: Flickr8k (Hodosh et al., 2013), via Kaggle.
