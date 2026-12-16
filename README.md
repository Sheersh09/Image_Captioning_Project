# Image Captioning

Goal: an image captioning model that gives near-accurate captions.

- **Stage 1 — Baseline (done, in `baseline/`)**: frozen ResNet50 encoder + LSTM decoder with
  soft attention ("Show, Attend and Tell"), trained on Flickr8k. Best val BLEU-4 ≈ 0.206.
- **Stage 2 — Upgrade (next)**: fine-tune a pretrained vision-language captioner (e.g. BLIP)
  and compare it against the baseline on the same test split.

## Folder layout

```
Image_captioning project/
├── baseline/              # old Colab code, copied from Drive (image_captioning_project/)
│   ├── data/              # prepare_data.py, dataset.py, extract_features.py
│   ├── models/            # encoder.py, decoder.py
│   ├── utils/             # checkpoint.py, metrics.py
│   ├── train.py  evaluate.py  predict.py
│   └── README_old.md      # original README (partly out of date, see below)
├── notebooks/
│   └── colab_run.ipynb    # the notebook you run on a Colab GPU
├── assets/test_image.jpg
└── requirements.txt
```

Training outputs (vocab, splits, checkpoints, metrics, attention plots) are **not** in this folder.
They stay on Google Drive in `My Drive/image_captioning/flickr8k/`.

## Existing results (Flickr8k, 10 epochs each)

| Run | Best val BLEU-4 | Epoch | Checkpoint (on Drive) |
|---|---|---|---|
| Baseline | 0.2063 | 7 | `checkpoints/best_model.pt` |
| Regularized | 0.2082 | 5 | `checkpoints_regularized/best.pt` |
| Coverage penalty | 0.1983 | 6 | `checkpoints_coverage/best_model.pt` |

## Changes made while moving the code here

1. `baseline/predict.py` now loads the **baseline** checkpoint (same as `evaluate.py`).
   Before, it imported `CHECKPOINT_DIR` from `train.py`, which points at the coverage experiment.
2. `baseline/data/prepare_data.py`: `DRIVE_ROOT` can be overridden with the
   `CAPTION_DATA_ROOT` environment variable (default unchanged:
   `/content/drive/MyDrive/image_captioning`).

Everything else is byte-for-byte the code that was on Drive.
Known gap: `README_old.md` describes resumable training via `latest.pt` and 20 epochs; the current
`train.py` trains 10 epochs and keeps only `best_model.pt`. It also writes to `checkpoints_coverage/`
(the last experiment) — change `CHECKPOINT_DIR` / `METRICS_CSV_PATH` / `COVERAGE_LAMBDA` there
before starting a new run.

## How to work: edit locally, train on Colab GPU

### One-time setup

1. Open this folder in VS Code (**File → Open Folder…**). Install these extensions from the
   Extensions view (Ctrl+Shift+X): **Python**, **Jupyter** (Microsoft) and **Colab** (Google).
2. Put the code on GitHub so the Colab machine can fetch it (Colab cannot read files on your PC):
   ```bash
   git init
   git add .
   git commit -m "Baseline image captioning code"
   # create an empty private repo on github.com, then:
   git remote add origin https://github.com/<you>/image-captioning.git
   git push -u origin main
   ```
3. Have your Kaggle username and API key ready (kaggle.com → Settings → API).

### Each session

1. Open `notebooks/colab_run.ipynb` → **Select Kernel → Colab → New Colab Server → GPU (T4)**.
2. Run the cells top to bottom. The notebook:
   - checks the GPU,
   - tries to mount Google Drive (works in Colab in the browser; inside VS Code, `drive.mount()`
     may not be supported — then outputs go to `/content/outputs` and you must download anything
     you want to keep),
   - clones/pulls this repo from GitHub,
   - asks for Kaggle credentials,
   - runs data prep → train → evaluate.

Edit code in VS Code → `git push` → re-run the "get code" cell in the notebook to pull.

**Want old checkpoints and results?** Use Colab in the browser (where Drive mounts): open
`notebooks/colab_run.ipynb` there via **File → Upload notebook**, or upload it to Drive.
