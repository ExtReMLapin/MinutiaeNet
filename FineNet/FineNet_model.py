"""Code for FineNet in paper "Robust Minutiae Extractor: Integrating Deep Networks and Fingerprint Domain Knowledge" at ICB 2018
  https://arxiv.org/pdf/1712.09401.pdf

  If you use whole or partial function in this code, please cite paper:

  @inproceedings{Nguyen_MinutiaeNet,
    author    = {Dinh-Luan Nguyen and Kai Cao and Anil K. Jain},
    title     = {Robust Minutiae Extractor: Integrating Deep Networks and Fingerprint Domain Knowledge},
    booktitle = {The 11th International Conference on Biometrics, 2018},
    year      = {2018},
    }
"""

from __future__ import absolute_import
from __future__ import division

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import itertools
import matplotlib
matplotlib.use('Agg')  # headless backend
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class Conv2dBn(nn.Module):
    """Conv2d + optional BatchNorm (affine=False when scale=False) + optional activation."""
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding='same',
                 activation='relu', use_bias=False):
        super().__init__()
        if isinstance(kernel_size, (list, tuple)):
            if padding == 'same':
                pad = tuple(k // 2 for k in kernel_size)
            else:
                pad = 0
        else:
            if padding == 'same':
                pad = kernel_size // 2
            elif padding == 'valid':
                pad = 0
            else:
                pad = padding

        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride,
                              padding=pad, bias=use_bias)
        # Keras scale=False means no gamma, but still has beta (center).
        # Use affine=True with gamma=1 to preserve beta from weights.
        self.bn = nn.BatchNorm2d(out_ch, affine=True) if not use_bias else None
        if activation == 'relu':
            self.act = nn.ReLU(inplace=True)
        else:
            self.act = None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.act is not None:
            x = self.act(x)
        return x


class InceptionResNetBlock(nn.Module):
    """Inception-ResNet block. Types: block35, block17, block8."""

    def __init__(self, in_ch, block_type, scale=0.17, activation='relu'):
        super().__init__()
        self.block_type = block_type
        self.scale = scale
        self.activation = activation

        if block_type == 'block35':
            # in_ch = 320
            self.branch_0 = Conv2dBn(in_ch, 32, 1)
            self.branch_1 = nn.Sequential(
                Conv2dBn(in_ch, 32, 1),
                Conv2dBn(32, 32, 3)
            )
            self.branch_2 = nn.Sequential(
                Conv2dBn(in_ch, 32, 1),
                Conv2dBn(32, 48, 3),
                Conv2dBn(48, 64, 3)
            )
            mixed_ch = 32 + 32 + 64  # 128
            self.up = Conv2dBn(mixed_ch, in_ch, 1, use_bias=True, activation=None)

        elif block_type == 'block17':
            # in_ch = 1088
            self.branch_0 = Conv2dBn(in_ch, 192, 1)
            self.branch_1 = nn.Sequential(
                Conv2dBn(in_ch, 128, 1),
                Conv2dBn(128, 160, (1, 7)),
                Conv2dBn(160, 192, (7, 1))
            )
            mixed_ch = 192 + 192  # 384
            self.up = Conv2dBn(mixed_ch, in_ch, 1, use_bias=True, activation=None)

        elif block_type == 'block8':
            # in_ch = 2080
            self.branch_0 = Conv2dBn(in_ch, 192, 1)
            self.branch_1 = nn.Sequential(
                Conv2dBn(in_ch, 192, 1),
                Conv2dBn(192, 224, (1, 3)),
                Conv2dBn(224, 256, (3, 1))
            )
            mixed_ch = 192 + 256  # 448
            self.up = Conv2dBn(mixed_ch, in_ch, 1, use_bias=True, activation=None)

        if activation == 'relu':
            self.act = nn.ReLU(inplace=True)
        else:
            self.act = None

    def forward(self, x):
        b0 = self.branch_0(x)
        b1 = self.branch_1(x)
        if self.block_type == 'block35':
            b2 = self.branch_2(x)
            mixed = torch.cat([b0, b1, b2], dim=1)
        else:
            mixed = torch.cat([b0, b1], dim=1)
        up = self.up(mixed)
        x = x + up * self.scale
        if self.act is not None:
            x = self.act(x)
        return x


# ---------------------------------------------------------------------------
# FineNet
# ---------------------------------------------------------------------------

class FineNet(nn.Module):
    """Inception-ResNet V2 variant for minutiae classification.
    Input: (N, 3, 224, 224) float tensor
    Output: (N, num_classes) probability vector (softmax)
    """

    def __init__(self, num_classes=2):
        super().__init__()

        # ---- Stem: 224×224×3 → 25×25×192 ----
        # (approximate spatial dims, actual depends on padding)
        self.stem_conv1 = Conv2dBn(3, 32, 3, stride=2, padding='valid')    # 111×111
        self.stem_conv2 = Conv2dBn(32, 32, 3, padding='valid')              # 109×109
        self.stem_conv3 = Conv2dBn(32, 64, 3, padding='same')               # 109×109
        self.stem_pool1 = nn.MaxPool2d(3, stride=2)                         # 54×54
        self.stem_conv4 = Conv2dBn(64, 80, 1, padding='valid')              # 54×54
        self.stem_conv5 = Conv2dBn(80, 192, 3, padding='valid')             # 52×52
        self.stem_pool2 = nn.MaxPool2d(3, stride=2)                         # 25×25

        # ---- mixed_5b: Inception-A  25×25×192 → 25×25×320 ----
        self.mixed_5b_b0 = Conv2dBn(192, 96, 1)
        self.mixed_5b_b1 = nn.Sequential(Conv2dBn(192, 48, 1), Conv2dBn(48, 64, 5))
        self.mixed_5b_b2 = nn.Sequential(Conv2dBn(192, 64, 1), Conv2dBn(64, 96, 3), Conv2dBn(96, 96, 3))
        self.mixed_5b_bp = nn.Sequential(nn.AvgPool2d(3, stride=1, padding=1), Conv2dBn(192, 64, 1))
        # 96+64+96+64 = 320

        # ---- 10x block35 ----
        self.block35 = nn.ModuleList([InceptionResNetBlock(320, 'block35', scale=0.17) for _ in range(10)])

        # ---- mixed_6a: Reduction-A  25×25×320 → 12×12×1088 ----
        self.red_a_b0 = Conv2dBn(320, 384, 3, stride=2, padding='valid')
        self.red_a_b1 = nn.Sequential(
            Conv2dBn(320, 256, 1),
            Conv2dBn(256, 256, 3),
            Conv2dBn(256, 384, 3, stride=2, padding='valid')
        )
        self.red_a_bp = nn.MaxPool2d(3, stride=2)
        # 384+384+320 = 1088

        # ---- 20x block17 ----
        self.block17 = nn.ModuleList([InceptionResNetBlock(1088, 'block17', scale=0.1) for _ in range(20)])

        # ---- mixed_7a: Reduction-B  12×12×1088 → 5×5×2080 ----
        self.red_b_b0 = nn.Sequential(
            Conv2dBn(1088, 256, 1),
            Conv2dBn(256, 384, 3, stride=2, padding='valid')
        )
        self.red_b_b1 = nn.Sequential(
            Conv2dBn(1088, 256, 1),
            Conv2dBn(256, 288, 3, stride=2, padding='valid')
        )
        self.red_b_b2 = nn.Sequential(
            Conv2dBn(1088, 256, 1),
            Conv2dBn(256, 288, 3),
            Conv2dBn(288, 320, 3, stride=2, padding='valid')
        )
        self.red_b_bp = nn.MaxPool2d(3, stride=2)
        # 384+288+320+1088 = 2080

        # ---- 10x block8 ----
        self.block8 = nn.ModuleList([InceptionResNetBlock(2080, 'block8', scale=0.2) for _ in range(9)])
        self.block8_last = InceptionResNetBlock(2080, 'block8', scale=1.0, activation=None)

        # ---- Final ----
        self.conv_7b = Conv2dBn(2080, 1536, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.predictions = nn.Linear(1536, num_classes)

    def forward(self, x):
        # Stem
        x = self.stem_conv1(x)
        x = self.stem_conv2(x)
        x = self.stem_conv3(x)
        x = self.stem_pool1(x)
        x = self.stem_conv4(x)
        x = self.stem_conv5(x)
        x = self.stem_pool2(x)

        # mixed_5b
        b0 = self.mixed_5b_b0(x)
        b1 = self.mixed_5b_b1(x)
        b2 = self.mixed_5b_b2(x)
        bp = self.mixed_5b_bp(x)
        x = torch.cat([b0, b1, b2, bp], dim=1)  # 320ch

        # 10x block35
        for blk in self.block35:
            x = blk(x)

        # Reduction-A
        b0 = self.red_a_b0(x)
        b1 = self.red_a_b1(x)
        bp = self.red_a_bp(x)
        x = torch.cat([b0, b1, bp], dim=1)  # 1088ch

        # 20x block17
        for blk in self.block17:
            x = blk(x)

        # Reduction-B
        b0 = self.red_b_b0(x)
        b1 = self.red_b_b1(x)
        b2 = self.red_b_b2(x)
        bp = self.red_b_bp(x)
        x = torch.cat([b0, b1, b2, bp], dim=1)  # 2080ch

        # 10x block8
        for blk in self.block8:
            x = blk(x)
        x = self.block8_last(x)

        # Final
        x = self.conv_7b(x)
        x = self.avg_pool(x).flatten(1)
        x = torch.softmax(self.predictions(x), dim=1)
        return x

    def load_from_keras_h5(self, h5_path):
        """Load FineNet weights from Keras HDF5 file."""
        import sys, os
        sys.path.append(os.path.dirname(os.path.abspath(__file__)) + '/../CoarseNet')
        from load_weights import load_finenet_weights
        load_finenet_weights(self, h5_path)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def FineNetmodel(num_classes=2, pretrained_path=None, input_shape=None):
    """Backward-compatible factory function."""
    model = FineNet(num_classes=num_classes)
    if pretrained_path is not None:
        print('Loading FineNet weights from %s' % pretrained_path)
        model.load_from_keras_h5(pretrained_path)
    return model


def plot_confusion_matrix(cm, classes, normalize=False,
                          title='Confusion matrix', cmap=plt.cm.Blues):
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')

    print(cm)

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, cm[i, j], horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
