# Concepts behind this project

Notes on the deep-learning ideas used here, written while building it. Each
section points to the code that implements it.

## 1. Image captioning as conditional language modelling

A caption model learns P(word_t | image, word_1 … word_{t-1}): it predicts the
next word given the image and the words so far. Training uses **teacher
forcing** — the decoder always sees the *true* previous words — and the loss is
cross-entropy over the vocabulary at every position. At inference there are no
true words, so the model feeds back its own predictions (greedy or beam search).

*Code:* `baseline/train.py` (LSTM), `src/captioning/data.py::TrainCollator` (BLIP labels).

## 2. Stage 1 — encoder–decoder with soft attention ("Show, Attend and Tell")

* **Encoder:** a ResNet50 pre-trained on ImageNet, frozen. Its last conv layer
  gives a 7×7 grid = 49 region vectors of 2048 dims.
* **Attention:** at every word, the decoder scores all 49 regions against its
  hidden state, softmaxes the scores into weights α, and takes the weighted sum
  as a "context" vector. The α maps are what the attention heatmaps show.
* **Decoder:** an LSTM cell fed [word embedding; context] at each step.
* **Doubly-stochastic (coverage) penalty:** pushes each region's total
  attention over the caption towards 1, discouraging the model from looking at
  the same region for two different words. It was added after the model
  produced "a woman and a woman"; it did not improve BLEU (0.198 vs 0.206).

**Why it plateaus around BLEU-4 0.20:** the ResNet was trained to classify
ImageNet objects, not to describe scenes, the 7×7 grid is coarse, and the LSTM
learns English from only ~32k captions. The original paper reports the same
ceiling on Flickr8k. On the test photo of a man walking a golden retriever it
outputs *"a man and a woman walking on a sidewalk"*.

## 3. Stage 2 — transfer learning with a vision-language model (BLIP)

BLIP (Li et al., 2022) is pre-trained on millions of web image–text pairs (up
to 129M in the paper) with three objectives at once: matching images to texts (contrastive), deciding whether a
pair matches (classification), and generating the text (language modelling).
The captioning checkpoint used here (`Salesforce/blip-image-captioning-base`)
is a **ViT image encoder** + a **BERT-style text decoder** that cross-attends
to the image patches, already fine-tuned on COCO captions.

**Fine-tuning** keeps all that knowledge and adapts it: the same next-word
cross-entropy loss, on Flickr8k captions, with a small learning rate (2e-5) so
the pre-trained weights move only slightly.

Design choices in `src/captioning/train.py`:

| Choice | Why |
|---|---|
| Freeze the vision encoder (default) | Its features are already good; halves trainable params, saves memory, reduces overfitting on 6k images. `--train-vision` to unfreeze. |
| AdamW + linear warm-up/decay | Standard for transformers: warm-up avoids large early updates that wreck pre-trained weights. |
| Mixed precision (fp16 + GradScaler) | ~2× faster and less memory on a T4. The scaler multiplies the loss so small fp16 gradients don't underflow to zero. |
| Gradient accumulation | Effective batch 32 on a GPU that fits 16. |
| Gradient clipping at 1.0 | Guards against occasional exploding updates. |
| One random caption per image per epoch | Same variety over epochs as using all 5, at 1/5 of the image-loading cost. |
| Select the best epoch by val CIDEr | CIDEr tracks human judgement better than BLEU. |

In the actual run, validation CIDEr peaked at epoch 2 (1.050) while training
loss kept falling to epoch 5: the classic sign of overfitting a small dataset.
Selecting by validation CIDEr, not by the last epoch, is what protects against it.

**The [DEC] token detail.** BLIP's `generate()` starts every caption from a
special decoder-start token ([DEC]). A tokenizer encodes training text starting
with [CLS]. If training doesn't swap [CLS] for [DEC], the model learns to
continue from a token it will never see at inference. `TrainCollator` does the
swap, and a unit test checks it.

## 4. Decoding

* **Greedy:** pick the most likely word each step. Fast, but locally myopic.
* **Beam search (k=3):** keep the k best partial captions; usually +1–2 BLEU.
* **no_repeat_ngram_size=3:** forbids repeating any 3-gram — a blunt but
  effective fix for loops like "a man and a man".
* **Prompting (zero-shot):** starting generation from "a picture of" steers a
  pre-trained BLIP into caption style without any training.

## 5. Evaluation

| Metric | Measures | Caveat |
|---|---|---|
| BLEU-n | n-gram precision vs. 5 references, with a brevity penalty | rewards safe, generic phrasing |
| METEOR | unigram matches incl. stems/synonyms, recall-weighted | NLTK's version reads higher than the paper version |
| CIDEr | TF-IDF-weighted n-gram agreement with the references' consensus | the main captioning metric; rewards informative words |

Fair comparison needs the **same test images** and the **same text
normalisation** for every model. Both are shared between the two stages
(`src/captioning/data.py::create_splits`, `src/captioning/text.py`), and a unit
test checks the split matches the baseline's algorithm.

## 6. Engineering for free GPUs

Colab sessions disconnect. Training writes `last/` (weights + optimizer +
scheduler + scaler state) after every epoch, and re-running the same command
resumes from it. The full pipeline is covered by CPU unit tests that use a tiny
randomly-initialised BLIP, so bugs show up in seconds instead of after an hour
on a GPU.
