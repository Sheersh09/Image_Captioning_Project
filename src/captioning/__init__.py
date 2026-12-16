"""Image captioning: fine-tuning a pretrained vision-language model (BLIP).

Modules
-------
text      caption cleaning (identical to the LSTM baseline, so metrics are comparable)
data      Flickr8k loading, image-level train/val/test split, PyTorch datasets
metrics   BLEU-1..4, METEOR, CIDEr
modeling  loading BLIP, freezing parts of it, parameter counts
train     fine-tuning loop (mixed precision, gradient accumulation, resumable checkpoints)
evaluate  caption a split and score it (zero-shot or fine-tuned)
predict   caption your own images
"""

__version__ = "0.2.0"
