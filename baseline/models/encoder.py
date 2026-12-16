"""
models/encoder.py

EncoderCNN: a frozen, pretrained ResNet50 used purely as a fixed feature
extractor. It is only ever invoked inside prepare_data.py's one-time feature
extraction pass -- by the time train.py / evaluate.py run, features are
already cached to disk, so this file does not need to be imported there.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class EncoderCNN(nn.Module):
    """Frozen ResNet50 spatial feature extractor.

    Loads ImageNet-pretrained ResNet50, strips the average-pool + classifier
    head, and freezes every remaining parameter. The forward pass returns the
    last convolutional block's activations as a sequence of spatial "regions"
    rather than a single pooled vector, because Bahdanau attention (see
    models/decoder.py) needs multiple regions to attend over at each decoding
    step -- pooling to one vector would throw that information away.

    Input:  (batch, 3, 224, 224) ImageNet-normalized images.
    Output: (batch, 49, 2048)    49 = 7x7 spatial grid, 2048 = ResNet50's
                                  final channel depth.
    """

    def __init__(self):
        """Build the encoder and freeze all of its weights."""
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        # Keep every layer up to (but not including) avgpool/fc, i.e. everything
        # through `layer4`. This is what preserves the 7x7 spatial grid.
        modules = list(resnet.children())[:-2]  # drop AdaptiveAvgPool2d + Linear
        self.resnet = nn.Sequential(*modules)

        # Freeze all weights: this encoder is never fine-tuned. Frozen batch-norm
        # statistics also mean we don't need train()/eval() gymnastics on this
        # module beyond the eval() called once in prepare_data.py.
        for param in self.resnet.parameters():
            param.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract spatial features from a batch of images.

        Args:
            images: (batch, 3, 224, 224) float tensor, ImageNet-normalized.

        Returns:
            (batch, 49, 2048) float tensor -- 49 spatial regions, 2048-dim each.
        """
        # (batch, 3, 224, 224) -> (batch, 2048, 7, 7)
        # Memory note: this is the single largest activation in the whole
        # pipeline. On a T4, keep the feature-extraction batch size modest
        # (e.g. 32-64 at 224x224) -- it is only run once per image in
        # prepare_data.py, so there's no need to push it higher.
        features = self.resnet(images)  # (batch, 2048, 7, 7)

        batch_size, channels, height, width = features.shape
        # (batch, 2048, 7, 7) -> (batch, 2048, 49) -> (batch, 49, 2048)
        # Flattening the spatial grid into a sequence of 49 "regions" is what
        # lets the decoder's attention module treat this like a sequence to
        # attend over, one region per position.
        features = features.view(batch_size, channels, height * width)  # (batch, 2048, 49)
        features = features.permute(0, 2, 1)  # (batch, 49, 2048)
        return features
