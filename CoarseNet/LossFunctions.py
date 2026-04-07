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

import torch
import torch.nn.functional as F
import numpy as np

from CoarseNet_utils import ori2angle

EPS = 1e-7


def orientation_loss(y_true, y_pred, lamb=1.):
    """Weighted cross-entropy + orientation coherence loss.
    y_true, y_pred: (N, C, H, W) tensors, C=90 orientation channels
    """
    y_pred = y_pred.clamp(EPS, 1 - EPS)

    # ROI mask: positions where orientation is labelled (sum > 0)
    label_seg = (y_true.sum(dim=1, keepdim=True) > 0).float()  # (N,1,H,W)

    # Weighted cross-entropy
    lamb_pos, lamb_neg = 1., 1.
    logloss = lamb_pos * y_true * torch.log(y_pred) + lamb_neg * (1 - y_true) * torch.log(1 - y_pred)
    logloss = logloss * label_seg
    logloss = -logloss.sum() / (label_seg.sum() + EPS)

    # Coherence loss: nearby orientations should agree
    mean_kernal = torch.tensor(
        np.reshape(np.array([[1,1,1],[1,1,1],[1,1,1]], dtype=np.float32) / 8., [1, 1, 3, 3]),
        dtype=torch.float32, device=y_pred.device
    )

    sin2angle_ori, cos2angle_ori, modulus_ori = ori2angle(y_pred)  # each (N,1,H,W)

    sin2angle = F.conv2d(sin2angle_ori, mean_kernal, padding=1)
    cos2angle = F.conv2d(cos2angle_ori, mean_kernal, padding=1)
    modulus   = F.conv2d(modulus_ori,   mean_kernal, padding=1)

    coherence = torch.sqrt(sin2angle**2 + cos2angle**2) / (modulus + EPS)
    coherenceloss = label_seg.sum() / ((coherence * label_seg).sum() + EPS) - 1
    return logloss + lamb * coherenceloss


def orientation_output_loss(y_true, y_pred):
    """Simple weighted cross-entropy for minutiae orientation.
    y_true, y_pred: (N, C, H, W) tensors
    """
    y_pred = y_pred.clamp(EPS, 1 - EPS)

    label_seg = (y_true.sum(dim=1, keepdim=True) > 0).float()

    lamb_pos, lamb_neg = 1., 1.
    logloss = lamb_pos * y_true * torch.log(y_pred) + lamb_neg * (1 - y_true) * torch.log(1 - y_pred)
    logloss = logloss * label_seg
    logloss = -logloss.sum() / (label_seg.sum() + EPS)
    return logloss


def segmentation_loss(y_true, y_pred, lamb=1.):
    """Weighted cross-entropy + TV smoothness loss.
    y_true, y_pred: (N, 1, H, W) tensors
    """
    y_pred = y_pred.clamp(EPS, 1 - EPS)

    total_elements = y_true.numel()
    label_pos = (y_true > 0.0).float()
    pos_count = label_pos.sum() + EPS
    lamb_pos = 0.5 * total_elements / pos_count
    lamb_neg = 1. / (2. - 1. / lamb_pos)

    logloss = lamb_pos * y_true * torch.log(y_pred) + lamb_neg * (1 - y_true) * torch.log(1 - y_pred)
    logloss = -(logloss.sum(dim=1, keepdim=True)).mean()

    smooth_kernal = torch.tensor(
        np.reshape(np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]], dtype=np.float32) / 8., [1, 1, 3, 3]),
        dtype=torch.float32, device=y_pred.device
    )
    smoothloss = F.conv2d(y_pred, smooth_kernal, padding=1).abs().mean()

    return logloss + lamb * smoothloss


def minutiae_score_loss(y_true, y_pred):
    """Weighted cross-entropy for minutiae score map.
    y_true: (N, 1, H, W) with values -1 (neg), 0 (ignore), 1 (pos)
    y_pred: (N, 1, H, W) in [0,1]
    """
    y_pred = y_pred.clamp(EPS, 1 - EPS)

    label_seg = (y_true != 0.0).float()
    y_true_pos = torch.where(y_true < 0.0, torch.zeros_like(y_true), y_true)

    total_elements = label_seg.sum() + EPS
    lamb_pos, lamb_neg = 10., 0.5

    logloss = lamb_pos * y_true_pos * torch.log(y_pred) + lamb_neg * (1 - y_true_pos) * torch.log(1 - y_pred)
    logloss = logloss * label_seg
    logloss = -logloss.sum() / total_elements
    return logloss
