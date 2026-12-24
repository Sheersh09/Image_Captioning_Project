# Architecture: UML diagrams of the code

UML diagrams of how the code is organised and what happens when it runs.
GitHub renders them directly; in VS Code, use the **Markdown Preview Mermaid Support**
extension and press `Ctrl+Shift+V`.

Read the diagrams in this order: 1 gives the big picture, 2–3 show the code
structure, 4–6 show what happens when you run things.

---

## 1. Component diagram: the whole system

Where each piece runs and what it reads or writes.

```mermaid
flowchart LR
    subgraph GH["GitHub repo (code)"]
        BASE["baseline/<br/>Stage 1: LSTM"]
        BLIP["blip/<br/>Stage 2: BLIP scripts"]
        DEMO["demo/app.py<br/>Gradio UI"]
        NB["notebooks/<br/>01 baseline · 02 BLIP"]
        RES["results/<br/>metrics · verdicts CSV"]
    end

    subgraph COLAB["Google Colab (free T4 GPU)"]
        RUN["runs the notebook cells"]
    end

    subgraph DRIVE["Google Drive (private)"]
        CKPT["checkpoints<br/>LSTM + fine-tuned BLIP"]
        WILD["wild_set/photos<br/>85 private photos"]
    end

    KAGGLE[("Kaggle<br/>Flickr8k dataset")]

    subgraph HF["Hugging Face"]
        HUB[("Model repo<br/>blip-flickr8k-captioner")]
        SPACE["Space (ZeroGPU)<br/>live demo"]
    end

    NB -->|git clone| RUN
    RUN -->|download| KAGGLE
    RUN -->|calls| BLIP
    RUN -->|calls| BASE
    RUN -->|save| CKPT
    RUN -->|caption| WILD
    RUN -->|upload model| HUB
    RUN -->|upload app.py| SPACE
    DEMO -.same file.-> SPACE
    SPACE -->|loads weights| HUB
    USER((User)) -->|upload photo| SPACE
```

---

## 2. Module/class diagram: Stage 2 (`blip/` + `demo/`)

The four BLIP scripts are modules, not classes. Each box lists a module's
functions; arrows show which module imports which.

```mermaid
classDiagram
    direction LR

    class data_py["data.py"] {
        +clean_caption(text) str
        +load_flickr8k(data_root) captions, splits
        +make_collate(processor, decoder_start_id, max_length=40) collate
    }

    class TrainSet {
        <<Dataset>>
        +data_root
        +captions
        +image_ids
        +len() int
        +getitem(i) image, random caption
    }

    class caption_py["caption.py"] {
        +PRETRAINED = "Salesforce/blip-image-captioning-base"
        +DEVICE = cuda / cpu
        +load_model(model_path) model, processor
        +generate(model, processor, images, prompt) list~str~
        +open_image(path) PIL.Image
        +caption_files(paths, model, processor, prompt, batch_size) list~str~
        +CLI: python caption.py imgs --model --prompt
    }

    class evaluate_py["evaluate.py"] {
        +compute_metrics(references, hypotheses) dict
        +score_split(model, processor, data_root, captions, image_ids, prompt) metrics, predictions
        +CLI: --data --model --prompt --out
    }

    class train_py["train.py"] {
        +CLI: --data --out --epochs 5 --batch-size 32 --lr 2e-5
        freeze vision_model
        AdamW + warmup + GradScaler
        save best epoch by val CIDEr
    }

    class app_py["demo/app.py"] {
        +PRETRAINED
        +FINE_TUNED = env MODEL_ID
        +MODELS = zero_shot, fine_tuned
        +load(model_id) processor, model
        +generate(name, image, prompt) str
        +caption(image) fine_tuned, zero_shot  @spaces.GPU
        +demo : gr.Blocks
    }

    class test_data["tests/test_data.py"] {
        +test_clean_caption()
        +test_split_matches_baseline()
    }

    data_py *-- TrainSet : defines
    train_py ..> data_py : TrainSet, load_flickr8k, make_collate
    train_py ..> caption_py : DEVICE, PRETRAINED, load_model
    train_py ..> evaluate_py : score_split
    evaluate_py ..> caption_py : caption_files, load_model
    evaluate_py ..> data_py : clean_caption, load_flickr8k
    test_data ..> data_py : tests
    app_py ..> HuggingFaceHub : from_pretrained
    caption_py ..> HuggingFaceHub : from_pretrained

    class HuggingFaceHub {
        <<external>>
        BlipProcessor
        BlipForConditionalGeneration
    }
```

**Rule of thumb:** `data.py` and `caption.py` are the base layer (they import
nothing from the project), `evaluate.py` builds on both, and `train.py` sits on top.
`demo/app.py` stands alone, so the Space doesn't need the rest of the repo.

---

## 3. Class diagram: Stage 1 (`baseline/`)

```mermaid
classDiagram
    direction TB

    class Vocabulary {
        +min_freq = 5
        +word2idx
        +idx2word
        +build(tokenized_captions)
        +numericalize(tokens) list~int~
        +denumericalize(ids) list~str~
        +save(path)
        +load(path)$ Vocabulary
    }

    class FlickrDataset {
        <<Dataset>>
        +image_ids
        +captions_by_image
        +features
        +getitem(i) feature, caption ids
    }

    class EncoderCNN {
        <<nn.Module>>
        ResNet50, frozen
        +forward(images) 49 x 2048 regions
    }

    class BahdanauAttention {
        <<nn.Module>>
        +forward(features, hidden) context, alpha
    }

    class DecoderRNN {
        <<nn.Module>>
        +embedding
        +attention : BahdanauAttention
        +lstm_cell
        +init_hidden_state(features) h, c
        +forward(features, captions) predictions, alphas
        +generate_greedy(features, max_len) words, alphas
    }

    class prepare_data_py["data/prepare_data.py"] {
        +clean_caption(raw) tokens
        +is_degenerate(tokens) bool
        +parse_captions_file(path) dict
        +create_splits(image_ids, ratios, seed)
        +main() writes captions, splits, vocab
    }

    class extract_features_py["data/extract_features.py"] {
        +extract_features_to_single_file(...)
        +ensure_local_features(images_dir, local_path, device) dict
    }

    class train_py_b["train.py"] {
        +train_one_epoch(...) loss
        +validate(...) val loss
        +validate_bleu4(...) BLEU-4
        +main()
    }

    class evaluate_py_b["evaluate.py"] {
        +beam_search_decode(decoder, features, ...) words
        +decode_test_set(...)
        +visualize_attention(...)
        +main()
    }

    class predict_py["predict.py"] {
        +load_trained_model(device)
        +caption_image(path, encoder, decoder, vocab, device, use_beam)
    }

    class utils["utils/"] {
        +save_best_model(model, path)
        +load_model(model, path, device)
        +compute_bleu(refs, hyps) dict
        +compute_meteor(refs, hyps) float
        +log_epoch_metrics(...)
    }

    DecoderRNN *-- BahdanauAttention : has
    prepare_data_py ..> Vocabulary : builds
    extract_features_py ..> EncoderCNN : runs once, caches features
    train_py_b ..> FlickrDataset
    train_py_b ..> DecoderRNN : trains
    train_py_b ..> utils
    evaluate_py_b ..> DecoderRNN
    evaluate_py_b ..> utils
    predict_py ..> EncoderCNN
    predict_py ..> DecoderRNN
    predict_py ..> evaluate_py_b : beam_search_decode
    FlickrDataset ..> Vocabulary
```

**Key idea:** the encoder runs **once** over all images (`extract_features.py`)
and the features are cached, so training only runs the decoder. That's why
training doesn't take hours.

---

## 4. Sequence diagram: fine-tuning BLIP (`train.py`)

```mermaid
sequenceDiagram
    autonumber
    participant NB as Notebook cell
    participant T as train.py
    participant D as data.py
    participant C as caption.py
    participant E as evaluate.py
    participant FS as Drive (OUT folder)

    NB->>T: python train.py --data DATA --out OUT
    T->>D: load_flickr8k(DATA)
    D-->>T: captions, splits (6472 / 809 / 810)
    T->>C: load_model(PRETRAINED)
    C-->>T: model, processor
    T->>T: freeze vision_model, AdamW, warmup schedule, GradScaler
    T->>D: TrainSet + make_collate(processor, bos_token_id)
    Note over D: collate swaps [CLS] → [DEC]<br/>pad labels → -100

    loop each of 5 epochs
        loop each batch of 32
            T->>T: fp16 forward → loss → scaler.backward
            T->>T: clip grads (1.0) → optimizer.step → scheduler.step
        end
        T->>E: score_split(model, val 300 images)
        E->>C: caption_files(...)
        C-->>E: captions
        E-->>T: metrics (CIDEr)
        T->>FS: append row to training_log.csv
        alt CIDEr > best so far
            T->>FS: save model to OUT/best
        end
    end
```

---

## 5. Sequence diagram: evaluating on the test set (`evaluate.py`)

```mermaid
sequenceDiagram
    autonumber
    participant NB as Notebook cell
    participant E as evaluate.py
    participant D as data.py
    participant C as caption.py
    participant M as metrics (NLTK, pycocoevalcap)

    NB->>E: python evaluate.py --data DATA --model OUT/best --out test_eval
    E->>D: load_flickr8k(DATA)
    D-->>E: captions, test ids (810)
    E->>C: load_model(OUT/best)
    E->>C: caption_files(test images, batch 16)
    Note over C: beam 3, max 30 tokens,<br/>no_repeat_ngram 3
    C-->>E: 810 captions
    E->>D: clean_caption(each caption)
    E->>M: compute_metrics(5 refs per image, hypotheses)
    M-->>E: BLEU-1..4, METEOR, CIDEr
    E->>NB: writes metrics.json + predictions.json
```

Zero-shot evaluation is the same call with `--prompt "a picture of"` and no `--model`.

---

## 6. Sequence diagram: one request to the live demo

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant G as Gradio UI (gr.Blocks)
    participant A as app.py caption()
    participant Z as ZeroGPU
    participant FT as Fine-tuned BLIP
    participant ZS as Pretrained BLIP

    Note over A,ZS: At startup: both models loaded once<br/>(fine-tuned from MODEL_ID on the Hub)
    U->>G: upload photo, click "Generate captions"
    G->>A: caption(image)
    A->>Z: @spaces.GPU: request a GPU
    Z-->>A: GPU attached
    A->>FT: generate("fine_tuned", image)
    FT-->>A: "a man is walking on the beach at sunset"
    A->>ZS: generate("zero_shot", image, prompt="a picture of")
    ZS-->>A: "a person walking on the beach"
    A-->>Z: function returns, GPU released
    A-->>G: (fine_tuned, zero_shot)
    G-->>U: shows both captions
```

---

## 7. Activity diagram: the data pipeline

```mermaid
flowchart TD
    A["captions.txt<br/>40,455 captions, 8,091 images"] --> B["clean_caption<br/>lowercase, letters only"]
    B --> C{"degenerate?<br/>'a', 'broken image'"}
    C -->|yes| X["drop"]
    C -->|no| D["group by image"]
    D --> E["sort image ids, shuffle with seed 42"]
    E --> F["split 80 / 10 / 10 by IMAGE"]
    F --> G["train 6,472"]
    F --> H["val 809"]
    F --> I["test 810"]
    G --> J["TrainSet: 1 random caption per image per epoch"]
    H --> K["300 images: pick best epoch"]
    I --> L["final metrics, reported once"]
```

Splitting by **image** (not by caption) means no test photo is ever seen in
training, even with a different caption.
