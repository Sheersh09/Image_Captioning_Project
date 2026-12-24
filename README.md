# Image Captioning: from an attention LSTM to a fine-tuned vision-language model

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Colab T4](https://img.shields.io/badge/Trained%20on-Colab%20T4%20(free)-F9AB00?logo=googlecolab&logoColor=white)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/butcher0911/image-captioning-demo)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-blip--flickr8k--captioner-blue)](https://huggingface.co/butcher0911/blip-flickr8k-captioner)

An image captioning system built in two stages: a **CNN + attention LSTM**
trained from scratch as a baseline, and **BLIP**, a pre-trained vision-language
transformer, fine-tuned on the same data and test split so the two can be
compared directly. Trained on a free Colab T4 GPU and deployed as a live demo.

**[Live demo](https://huggingface.co/spaces/butcher0911/image-captioning-demo)** ·
**[Model on the Hugging Face Hub](https://huggingface.co/butcher0911/blip-flickr8k-captioner)**

<p align="center"><img src="assets/test_image.jpg" width="360" alt="Sunset over a rocky beach at low tide, with two people standing on the rocks"></p>

| Model | Caption |
|---|---|
| BLIP, zero-shot | *"a person walking on the beach"* |
| BLIP, fine-tuned on Flickr8k | *"a man is walking on the beach at sunset"* |

---

## Results

Evaluated on the Flickr8k test set (810 images, 5 reference captions each).

| Model | BLEU-4 | METEOR\* | CIDEr |
|---|---|---|---|
| ResNet50 + attention LSTM (baseline) | 0.218 | 0.430 | – |
| BLIP-base, zero-shot | 0.253 | 0.431 | 0.672 |
| **BLIP-base, fine-tuned** | **0.342** | **0.556** | **0.973** |

- **Fine-tuning gave +57% BLEU-4 over the LSTM baseline and +45% CIDEr over zero-shot BLIP**,
  in about 18 minutes of training on a free T4 GPU.
- **The baseline hit an architectural ceiling.** The baseline and two variants (stronger
  regularisation, a coverage penalty) all landed within ±0.01 BLEU-4, so better hyper-parameters weren't
  going to close the gap. That motivated Stage 2.
- **Captions became more detailed.** Average length went from 6.5 to 11.0 words, for example
  *"a little girl on a skateboard"* became *"a little girl in pink pants and a white shirt is
  dancing on a sidewalk"*.
- **Fine-tuning also introduced some errors.** For example, *cricket* became *croquet* on one test image.

<sub>\* NLTK's METEOR, which reads higher than the Java METEOR used in papers; compare it only within
this table. All scores use beam search (3 beams). Raw metrics and logs are in [`results/`](results/),
produced with an earlier revision of `blip/` using identical settings.</sub>

<details>
<summary><b>Full metrics, ablations and training curve</b></summary>

| Model | BLEU-1 | BLEU-4 | METEOR | CIDEr |
|---|---|---|---|---|
| LSTM, greedy | 0.615 | 0.200 | 0.418 | – |
| LSTM, beam 3 | 0.631 | 0.218 | 0.430 | – |
| BLIP zero-shot | 0.658 | 0.253 | 0.431 | 0.672 |
| BLIP fine-tuned | 0.748 | 0.342 | 0.556 | 0.973 |

**Baseline variants** (validation BLEU-4): baseline 0.206 · stronger regularisation 0.208 ·
coverage penalty 0.198. The baseline matches the ~0.195 reported for this architecture in
*Show, Attend and Tell*.

**BLIP fine-tuning** (validation CIDEr per epoch): 0.998 → **1.050** → 1.029 → 1.049 → 1.044.
Validation CIDEr peaked at epoch 2 even though training loss kept falling (2.11 → 1.82), so the
epoch-2 checkpoint is the one evaluated.

| Zero-shot BLIP | Fine-tuned BLIP | Human reference |
|---|---|---|
| a football game being played | a football player in a red uniform is being held up by a referee | a football player in red and white is holding both hands up |
| a group of people playing a game of cricket | a group of men playing a game of croquet | people playing cricket on a field |

</details>

### Real-world photos

Benchmarks only measure performance on the dataset's own kind of images. To check
generalisation, I captioned **85 everyday phone photos** with both BLIP versions:
Indian streets and food, Swiss towns, animals, vehicles, night scenes and signs.
I then judged by hand which caption described each photo better.

**The fine-tuned model was better on 48% of photos and equally good on 38%, so better or
as good on 86% overall.** The zero-shot model was better on 11%, and both were wrong on 4%.

- **Gained: detail.** *"two blue and gold macaws"* instead of *"two parrots"*;
  *"a silver plate with two slices of toasted bread"* instead of *"a plate of food"*.
- **Lost: some world knowledge.** Zero-shot says *"an air india plane"*; fine-tuned says
  *"a red and white airplane"*. It also occasionally gets details wrong, such as calling a woman a man.
- **Both models fail on** exact species, dish names, reading text and landmarks
  (a Swiss waterfall captioned as Niagara).

<details>
<summary><b>Breakdown by category</b></summary>

| Category | Photos | Fine-tuned better | Equal | Zero-shot better | Both wrong |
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

</details>

All captions and verdicts are in [`results/wild_set_verdicts.csv`](results/wild_set_verdicts.csv).
The photos themselves are not published, for privacy.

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
**[docs/CONCEPTS.md](docs/CONCEPTS.md)**. UML diagrams of the code (modules, classes, and the training,
evaluation and demo flows) are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Engineering highlights

- **Fair comparison by construction.** Both stages use the same image-level
  80/10/10 split (seed 42) and the same caption cleaning. A test checks that
  the BLIP code reproduces the baseline's split exactly.
- **Fixed a train/inference token mismatch.** BLIP's `generate()`
  starts every caption from a `[DEC]` token, while tokenized training text
  starts with `[CLS]`. Training swaps it so the model learns what it is later
  asked to do.
- **Fits a free GPU.** fp16 mixed precision and a frozen image encoder: 5 epochs
  in about 18 minutes on a Colab T4.
- **Deployed at zero cost.** The demo runs on a Hugging Face ZeroGPU Space, which
  attaches a GPU only while a caption is being generated.
- **Small and readable.** Stage 2 is four short scripts (~300 lines); the notebook
  only calls them.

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
├── docs/
│   ├── CONCEPTS.md          # the deep-learning concepts, explained
│   └── ARCHITECTURE.md      # UML diagrams of the code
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

The demo can also be called as an API ("Use via API" on the Space).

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

## Acknowledgements

Built on [BLIP](https://github.com/salesforce/BLIP) (Salesforce, BSD-3-Clause) and the
Flickr8k dataset (Hodosh et al., 2013). The baseline follows *Show, Attend and Tell*
(Xu et al., 2015).

## License

MIT, see [LICENSE](LICENSE).
