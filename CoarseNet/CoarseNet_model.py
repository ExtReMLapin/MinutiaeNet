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

from time import time
from datetime import datetime
from CoarseNet_utils import *
from scipy import ndimage
import cv2
import sys, os
sys.path.append(os.path.realpath('../FineNet'))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from MinutiaeNet_utils import *
from LossFunctions import *


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBn(nn.Module):
    """Conv2d + BatchNorm2d (no activation)."""
    def __init__(self, in_ch, out_ch, ksize, stride=1, dilation=1, padding=None):
        super().__init__()
        if padding is None:
            padding = dilation * (ksize // 2)
        self.conv = nn.Conv2d(in_ch, out_ch, ksize, stride=stride,
                              dilation=dilation, padding=padding, bias=True)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return self.bn(self.conv(x))


class ConvBnPReLU(nn.Module):
    """Conv2d + BatchNorm2d + PReLU."""
    def __init__(self, in_ch, out_ch, ksize, stride=1, dilation=1, padding=None):
        super().__init__()
        if padding is None:
            padding = dilation * (ksize // 2)
        self.conv = nn.Conv2d(in_ch, out_ch, ksize, stride=stride,
                              dilation=dilation, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        # shared_axes=[1,2] in Keras ↔ one alpha per channel in PyTorch
        self.prelu = nn.PReLU(num_parameters=out_ch, init=0.0)

    def forward(self, x):
        return self.prelu(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# CoarseNet
# ---------------------------------------------------------------------------

class CoarseNet(nn.Module):
    """PyTorch reimplementation of the Keras CoarseNetmodel."""

    def __init__(self):
        super().__init__()

        # ---- Initial convolutions ----
        self.conv_1_0 = ConvBnPReLU(1, 64, 5)
        self.conv_1_1 = ConvBnPReLU(64, 64, 3)
        self.conv_1_2 = ConvBnPReLU(64, 64, 3)
        self.pool1 = nn.MaxPool2d(2, 2)

        # ---- Block 1: 3 residual units, 128ch ----
        # Residual a: 64→128 projection in first conv
        self.conv_2_1 = ConvBnPReLU(64, 128, 3)
        self.conv_2_2 = ConvBnPReLU(128, 128, 3)
        self.conv_2_3 = ConvBnPReLU(128, 128, 3)
        # Residual b
        self.conv_2_1b = ConvBnPReLU(128, 128, 3)
        self.conv_2_2b = ConvBnPReLU(128, 128, 3)
        self.conv_2_3b = ConvBnPReLU(128, 128, 3)
        # Residual c
        self.conv_2_1c = ConvBnPReLU(128, 128, 3)
        self.conv_2_2c = ConvBnPReLU(128, 128, 3)
        self.conv_2_3c = ConvBnPReLU(128, 128, 3)
        self.pool2 = nn.MaxPool2d(2, 2)

        # ---- Block 2: 2 residual units, 256ch ----
        self.conv_3_1 = ConvBnPReLU(128, 256, 3)
        self.conv_3_2 = ConvBnPReLU(256, 256, 3)
        self.conv_3_3 = ConvBnPReLU(256, 256, 3)
        self.conv_3_1b = ConvBnPReLU(256, 256, 3)
        self.conv_3_2b = ConvBnPReLU(256, 256, 3)
        self.conv_3_3b = ConvBnPReLU(256, 256, 3)
        self.pool3 = nn.MaxPool2d(2, 2)

        # ---- Block 3: 1 residual unit, 512→256ch ----
        self.conv_3_1c = ConvBnPReLU(256, 512, 3)
        self.conv_3_2c = ConvBnPReLU(512, 512, 3)
        self.conv_3_3c = ConvBnPReLU(512, 512, 3)
        self.conv_3_4c = ConvBnPReLU(512, 256, 3)

        # ---- ASPP branches ----
        # level_2 from conv_block3 (dilation=1)
        self.atrousconv_4_1 = ConvBnPReLU(256, 256, 3, dilation=1)
        self.conv_ori_1_1   = ConvBnPReLU(256, 128, 1)
        self.ori_1_2        = nn.Conv2d(128, 90, 1, padding=0)
        self.conv_seg_1_1   = ConvBnPReLU(256, 128, 1)
        self.seg_1_2        = nn.Conv2d(128, 1, 1, padding=0)

        # level_3 from conv_block2 (dilation=4)
        self.atrousconv_4_2 = ConvBnPReLU(256, 256, 3, dilation=4)
        self.conv_ori_2_1   = ConvBnPReLU(256, 128, 1)
        self.ori_2_2        = nn.Conv2d(128, 90, 1, padding=0)
        self.conv_seg_2_1   = ConvBnPReLU(256, 128, 1)
        self.seg_2_2        = nn.Conv2d(128, 1, 1, padding=0)

        # level_4 from conv_block2 (dilation=8)
        self.atrousconv_4_3 = ConvBnPReLU(256, 256, 3, dilation=8)
        self.conv_ori_3_1   = ConvBnPReLU(256, 128, 1)
        self.ori_3_2        = nn.Conv2d(128, 90, 1, padding=0)
        self.conv_seg_3_1   = ConvBnPReLU(256, 128, 1)
        self.seg_3_2        = nn.Conv2d(128, 1, 1, padding=0)

        # ---- Gabor enhancement convolutions (frozen) ----
        filters_cos, filters_sin = gabor_bank(stride=2, Lambda=8)
        # Keras shape: (25, 25, 1, 90) → PyTorch: (90, 1, 25, 25)
        gabor_cos_t = torch.tensor(filters_cos.transpose(3, 2, 0, 1), dtype=torch.float32)
        gabor_sin_t = torch.tensor(filters_sin.transpose(3, 2, 0, 1), dtype=torch.float32)
        self.enh_img_real_1 = nn.Conv2d(1, 90, 25, padding=12, bias=True)
        self.enh_img_imag_1 = nn.Conv2d(1, 90, 25, padding=12, bias=True)
        with torch.no_grad():
            self.enh_img_real_1.weight.copy_(gabor_cos_t)
            self.enh_img_real_1.bias.zero_()
            self.enh_img_imag_1.weight.copy_(gabor_sin_t)
            self.enh_img_imag_1.bias.zero_()
        for p in list(self.enh_img_real_1.parameters()) + list(self.enh_img_imag_1.parameters()):
            p.requires_grad = False

        # ---- Minutiae path Block 1: 2 residuals, 64ch, 9x9 ----
        self.conv_mnt_1_1  = ConvBnPReLU(2, 64, 9)
        self.conv_mnt_1_2  = ConvBnPReLU(64, 64, 9)
        self.conv_mnt_1_3  = ConvBnPReLU(64, 64, 9)
        self.conv_mnt_1_1b = ConvBnPReLU(64, 64, 9)
        self.conv_mnt_1_2b = ConvBnPReLU(64, 64, 9)
        self.conv_mnt_1_3b = ConvBnPReLU(64, 64, 9)
        self.mnt_pool1 = nn.MaxPool2d(2, 2)

        # ---- Minutiae path Block 2: 2 residuals, 128ch, 5x5 ----
        self.conv_mnt_2_1  = ConvBnPReLU(64, 128, 5)
        self.conv_mnt_2_2  = ConvBnPReLU(128, 128, 5)
        self.conv_mnt_2_3  = ConvBnPReLU(128, 128, 5)
        self.conv_mnt_2_1b = ConvBnPReLU(128, 128, 5)
        self.conv_mnt_2_2b = ConvBnPReLU(128, 128, 5)
        self.conv_mnt_2_3b = ConvBnPReLU(128, 128, 5)
        self.mnt_pool2 = nn.MaxPool2d(2, 2)

        # ---- Minutiae path Block 3: custom residual, 256ch, 3x3 ----
        self.conv_mnt_3_1 = ConvBnPReLU(128, 256, 3)
        self.conv_mnt_3_2 = ConvBnPReLU(256, 256, 3)
        self.conv_mnt_3_3 = ConvBnPReLU(256, 256, 3)
        self.conv_mnt_3_4 = ConvBnPReLU(256, 256, 3)
        self.mnt_pool3 = nn.MaxPool2d(2, 2)

        # ---- Minutiae output heads ----
        # mnt_o: concat(mnt_conv, ori_out_1) → 256+90 ch
        self.conv_mnt_o_1_1 = ConvBnPReLU(256 + 90, 256, 1)
        self.mnt_o_1_2      = nn.Conv2d(256, 180, 1, padding=0)

        self.conv_mnt_w_1_1 = ConvBnPReLU(256, 256, 1)
        self.mnt_w_1_2      = nn.Conv2d(256, 8, 1, padding=0)

        self.conv_mnt_h_1_1 = ConvBnPReLU(256, 256, 1)
        self.mnt_h_1_2      = nn.Conv2d(256, 8, 1, padding=0)

        self.conv_mnt_s_1_1 = ConvBnPReLU(256, 256, 1)
        self.mnt_s_1_2      = nn.Conv2d(256, 1, 1, padding=0)

    def forward(self, x, mode='train'):
        """
        x: (N, 1, H, W) float tensor in [0, 1]
        mode: 'train' | 'deploy'
        Returns in train mode: (ori_out_1, ori_out_2, seg_out, mnt_o_out, mnt_w_out, mnt_h_out, mnt_s_out)
        Returns in deploy mode: (enh_img, enh_img_imag, enh_img_real, ori_out_1, ori_out_2, seg_out, mnt_o_out, mnt_w_out, mnt_h_out, mnt_s_out)
        """
        # ---- Normalize ----
        bn_img = img_normalization_torch(x)

        # ---- Initial convolutions ----
        c = self.conv_1_0(bn_img)
        c = self.conv_1_1(c)
        c = self.conv_1_2(c)
        c = self.pool1(c)          # 200×200×64

        # ---- Block 1 ----
        c1 = self.conv_2_1(c)
        c  = self.conv_2_3(self.conv_2_2(c1))
        c  = c + c1

        c1 = self.conv_2_1b(c)
        c  = self.conv_2_3b(self.conv_2_2b(c1))
        c  = c + c1

        c1 = self.conv_2_1c(c)
        c  = self.conv_2_3c(self.conv_2_2c(c1))
        c  = c + c1
        conv_block1 = self.pool2(c)  # 100×100×128

        # ---- Block 2 ----
        c1 = self.conv_3_1(conv_block1)
        c  = self.conv_3_3(self.conv_3_2(c1))
        c  = c + c1

        c1 = self.conv_3_1b(c)
        c  = self.conv_3_3b(self.conv_3_2b(c1))
        c  = c + c1
        conv_block2 = self.pool3(c)  # 50×50×256

        # ---- Block 3 ----
        c1         = self.conv_3_1c(conv_block2)
        c          = self.conv_3_3c(self.conv_3_2c(c1))
        c          = c + c1
        conv_block3 = self.conv_3_4c(c)  # 50×50×256

        # ---- ASPP ----
        level_2 = self.atrousconv_4_1(conv_block3)   # dilation=1
        ori_1   = self.ori_1_2(self.conv_ori_1_1(level_2))
        seg_1   = self.seg_1_2(self.conv_seg_1_1(level_2))

        level_3 = self.atrousconv_4_2(conv_block2)   # dilation=4
        ori_2   = self.ori_2_2(self.conv_ori_2_1(level_3))
        seg_2   = self.seg_2_2(self.conv_seg_2_1(level_3))

        level_4 = self.atrousconv_4_3(conv_block2)   # dilation=8
        ori_3   = self.ori_3_2(self.conv_ori_3_1(level_4))
        seg_3   = self.seg_3_2(self.conv_seg_3_1(level_4))

        # Sum fusion
        ori_out   = ori_1 + ori_2 + ori_3
        ori_out_1 = torch.sigmoid(ori_out)   # 50×50×90
        ori_out_2 = torch.sigmoid(ori_out)   # same

        seg_out = torch.sigmoid(seg_1 + seg_2 + seg_3)  # 50×50×1

        # ---- Enhancement ----
        filter_img_real = self.enh_img_real_1(x)   # 400×400×90
        filter_img_imag = self.enh_img_imag_1(x)

        # Select dominant orientation direction
        ori_peak = ori_highest_peak_torch(ori_out_1)   # 50×50×90
        ori_peak = select_max_torch(ori_peak)

        # Upsample ×8 (nearest neighbour, same as UpSampling2D)
        upsample_ori = F.interpolate(ori_peak, scale_factor=8, mode='nearest')  # 400×400×90
        # softsign = x / (1 + |x|)
        seg_round     = seg_out / (1 + seg_out.abs())
        upsample_seg  = F.interpolate(seg_round, scale_factor=8, mode='nearest')  # 400×400×1

        # Gabor-enhanced image
        mul_real      = filter_img_real * upsample_ori   # element-wise, 400×400×90
        enh_img_real  = mul_real.sum(dim=1, keepdim=True)   # 400×400×1  (name='enh_img_real_2')
        mul_imag      = filter_img_imag * upsample_ori
        enh_img_imag  = mul_imag.sum(dim=1, keepdim=True)   # 400×400×1  (name='enh_img_imag_2')

        enh_img       = torch.atan2(enh_img_imag, enh_img_real + 1e-7)   # phase  (name='phase_img')
        enh_seg_img   = torch.cat([enh_img, upsample_seg], dim=1)  # 400×400×2  (name='phase_seg_img')

        # ---- Minutiae path ----
        # Block 1
        m1  = self.conv_mnt_1_1(enh_seg_img)
        m   = self.conv_mnt_1_3(self.conv_mnt_1_2(m1))
        m   = m + m1

        m1  = self.conv_mnt_1_1b(m)
        m   = self.conv_mnt_1_3b(self.conv_mnt_1_2b(m1))
        m   = m + m1
        m   = self.mnt_pool1(m)   # 200×200×64

        # Block 2
        m1  = self.conv_mnt_2_1(m)
        m   = self.conv_mnt_2_3(self.conv_mnt_2_2(m1))
        m   = m + m1

        m1  = self.conv_mnt_2_1b(m)
        m   = self.conv_mnt_2_3b(self.conv_mnt_2_2b(m1))
        m   = m + m1
        m   = self.mnt_pool2(m)   # 100×100×128

        # Block 3 (different residual pattern from paper)
        mnt_conv1 = self.conv_mnt_3_1(m)
        mnt_conv2 = self.conv_mnt_3_2(mnt_conv1)
        mnt_conv3 = self.conv_mnt_3_3(mnt_conv2)
        mnt_conv3 = mnt_conv3 + mnt_conv1
        mnt_conv4 = self.conv_mnt_3_4(mnt_conv3)
        mnt_conv4 = mnt_conv4 + mnt_conv2
        mnt_conv  = self.mnt_pool3(mnt_conv4)   # 50×50×256

        # ---- Output heads ----
        mnt_o_1   = torch.cat([mnt_conv, ori_out_1], dim=1)  # 50×50×346
        mnt_o_out = torch.sigmoid(self.mnt_o_1_2(self.conv_mnt_o_1_1(mnt_o_1)))   # 180ch

        mnt_w_out = torch.sigmoid(self.mnt_w_1_2(self.conv_mnt_w_1_1(mnt_conv)))  # 8ch
        mnt_h_out = torch.sigmoid(self.mnt_h_1_2(self.conv_mnt_h_1_1(mnt_conv)))  # 8ch
        mnt_s_out = torch.sigmoid(self.mnt_s_1_2(self.conv_mnt_s_1_1(mnt_conv)))  # 1ch

        if mode == 'deploy':
            return enh_img, enh_img_imag, enh_img_real, ori_out_1, ori_out_2, seg_out, mnt_o_out, mnt_w_out, mnt_h_out, mnt_s_out
        else:
            return ori_out_1, ori_out_2, seg_out, mnt_o_out, mnt_w_out, mnt_h_out, mnt_s_out

    def load_from_keras_h5(self, weights_path):
        """Load pre-trained weights from a Keras HDF5 file."""
        from load_weights import load_coarsenet_weights
        load_coarsenet_weights(self, weights_path)


# ---------------------------------------------------------------------------
# Helper: convert numpy arrays (NHWC) to/from PyTorch tensors (NCHW)
# ---------------------------------------------------------------------------

def to_tensor(arr, device):
    """(N, H, W, C) numpy → (N, C, H, W) float tensor"""
    return torch.tensor(arr.transpose(0, 3, 1, 2), dtype=torch.float32).to(device)

def to_numpy_nhwc(t):
    """(N, C, H, W) tensor → (N, H, W, C) numpy"""
    return t.cpu().numpy().transpose(0, 2, 3, 1)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(input_shape=(400, 400), train_set=None,
          output_dir='../output_CoarseNet/' + datetime.now().strftime('%Y%m%d-%H%M%S'),
          pretrain_dir=None, batch_size=1, test_set=None, learning_config=None, logging=None):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    img_name, folder_name, img_size = get_maximum_img_size_and_names(train_set, None, max_size=input_shape)

    model = CoarseNet().to(device)
    if pretrain_dir is not None and os.path.exists(pretrain_dir):
        if pretrain_dir.endswith('.h5'):
            model.load_from_keras_h5(pretrain_dir)
        else:
            model.load_state_dict(torch.load(pretrain_dir, map_location=device))
        logging.info("Loaded weights from %s", pretrain_dir)

    # Extract optimizer params from learning_config dict or use defaults
    if isinstance(learning_config, dict):
        lr = learning_config.get('lr', 0.005)
    else:
        lr = 0.005

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    loss_weights = {'seg': 0.5, 'mnt_w': 0.5, 'mnt_h': 0.5, 'mnt_o': 100., 'mnt_s': 50.}

    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(output_dir)
    except Exception:
        writer = None

    Best_F1_result = 0
    Best_loss = 1e7

    for epoch in range(1000):
        outdir = "%s/saved_best_loss/" % output_dir
        mkdir(outdir)

        for i, train_batch in enumerate(load_data((img_name, folder_name, img_size), rand=True, aug=0.7, batch_size=batch_size)):
            model.train()
            optimizer.zero_grad()

            image       = to_tensor(train_batch[0], device)  # (N,1,H,W)
            seg_label   = to_tensor(train_batch[3], device)  # (N,1,H/8,W/8)
            mnt_w_label = to_tensor(train_batch[4], device)  # (N,8,H/8,W/8)
            mnt_h_label = to_tensor(train_batch[5], device)
            mnt_o_label = to_tensor(train_batch[6], device)  # (N,180,H/8,W/8) wait, need to check dims
            mnt_s_label = to_tensor(train_batch[7], device)

            ori_out_1, ori_out_2, seg_out, mnt_o_out, mnt_w_out, mnt_h_out, mnt_s_out = model(image)

            loss_seg   = segmentation_loss(seg_label, seg_out) * loss_weights['seg']
            loss_mnt_o = orientation_output_loss(mnt_o_label, mnt_o_out) * loss_weights['mnt_o']
            loss_mnt_w = orientation_output_loss(mnt_w_label, mnt_w_out) * loss_weights['mnt_w']
            loss_mnt_h = orientation_output_loss(mnt_h_label, mnt_h_out) * loss_weights['mnt_h']
            loss_mnt_s = minutiae_score_loss(mnt_s_label, mnt_s_out) * loss_weights['mnt_s']

            total_loss = loss_seg + loss_mnt_o + loss_mnt_w + loss_mnt_h + loss_mnt_s
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.9)
            optimizer.step()

            loss_val = total_loss.item()
            if Best_loss > loss_val:
                savedir = "%s%s_%d_%.4f.pt" % (outdir, str(epoch), i, loss_val)
                torch.save(model.state_dict(), savedir)
                Best_loss = loss_val

            if i % max(1, 2 // batch_size) == 0:
                logging.info("epoch=%d, step=%d, loss=%.4f", epoch, i, loss_val)
                if writer:
                    step = epoch * 10000 + i
                    writer.add_scalar('loss/total', loss_val, step)
                    writer.add_scalar('loss/seg', loss_seg.item(), step)
                    writer.add_scalar('loss/mnt_o', loss_mnt_o.item(), step)
                    writer.add_scalar('loss/mnt_s', loss_mnt_s.item(), step)

        if epoch % 10 == 0:
            outdir_models = "%s/saved_models/" % output_dir
            mkdir(outdir_models)
            savedir = "%s%s.pt" % (outdir_models, str(epoch))
            torch.save(model.state_dict(), savedir)

            if test_set:
                for folder in test_set:
                    try:
                        p, r, f, pl, rl, fl = evaluate_training(savedir, [folder], logging=logging)
                        if f > Best_F1_result:
                            Best_F1_result = f
                        if writer:
                            writer.add_scalar('eval/Precision', p, epoch)
                            writer.add_scalar('eval/Recall', r, epoch)
                            writer.add_scalar('eval/F1', f, epoch)
                    except Exception as e:
                        logging.warning("Evaluation failed: %s", str(e))

    if writer:
        writer.close()


def evaluate_training(model_dir, test_set, logging=None, FineNet_path=None):
    logging.info("Evaluating %s:" % str(test_set))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    img_name, folder_name, img_size = get_maximum_img_size_and_names(test_set)

    model = CoarseNet().to(device)
    if model_dir.endswith('.h5'):
        model.load_from_keras_h5(model_dir)
    else:
        model.load_state_dict(torch.load(model_dir, map_location=device))
    model.eval()

    ave_prf_nms, ave_prf_nms_location = [], []

    for j, test in enumerate(load_data((img_name, folder_name, img_size), rand=False, aug=0.0, batch_size=1)):
        with torch.no_grad():
            image_t = to_tensor(test[0], device)
            outputs = model(image_t, mode='train')

        ori_out_1_np = to_numpy_nhwc(outputs[0])
        ori_out_2_np = to_numpy_nhwc(outputs[1])
        seg_out_np   = to_numpy_nhwc(outputs[2])
        mnt_o_np     = to_numpy_nhwc(outputs[3])
        mnt_w_np     = to_numpy_nhwc(outputs[4])
        mnt_h_np     = to_numpy_nhwc(outputs[5])
        mnt_s_np     = to_numpy_nhwc(outputs[6])

        mnt_gt = label2mnt(test[7], test[4], test[5], test[6])

        mnt_s_out = mnt_s_np * seg_out_np

        final_minutiae_score_threshold = 0.45
        early_minutiae_thres = final_minutiae_score_threshold + 0.05

        while final_minutiae_score_threshold >= 0:
            mnt = label2mnt(mnt_s_out, mnt_w_np, mnt_h_np, mnt_o_np, thresh=early_minutiae_thres)
            mnt_nms_1 = py_cpu_nms(mnt, 0.5)
            mnt_nms_2 = nms(mnt)
            if mnt_nms_1.shape[0] > 4 and mnt_nms_2.shape[0] > 4:
                break
            final_minutiae_score_threshold -= 0.05
            early_minutiae_thres -= 0.05

        mnt_nms = fuse_nms(mnt_nms_1, mnt_nms_2)
        mnt_nms = mnt_nms[mnt_nms[:, 3] > early_minutiae_thres, :]

        if mnt_nms.shape[0] > 0:
            mnt_nms = mnt_nms[mnt_nms[:, 3] > final_minutiae_score_threshold, :]

        p, r, f, l, o = metric_P_R_F(mnt_gt, mnt_nms, 16, np.pi / 6)
        ave_prf_nms.append([p, r, f, l, o])
        p, r, f, l, o = metric_P_R_F(mnt_gt, mnt_nms, 16, np.pi)
        ave_prf_nms_location.append([p, r, f, l, o])

    if logging:
        ave = np.mean(np.array(ave_prf_nms), 0)
        logging.info("Precision: %f\tRecall: %f\tF1: %f\tLoc: %f\tOri: %f",
                     ave[0], ave[1], ave[2], ave[3], ave[4])

    ave_prf_nms = np.mean(np.array(ave_prf_nms), 0)
    ave_prf_nms_location = np.mean(np.array(ave_prf_nms_location), 0)
    return ave_prf_nms[0], ave_prf_nms[1], ave_prf_nms[2], \
           ave_prf_nms_location[0], ave_prf_nms_location[1], ave_prf_nms_location[2]


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def _run_model_on_image(model, image_np, device):
    """Run model on a single grayscale image (H, W) or (H, W, 1).
    Returns all outputs as numpy arrays in NHWC format.
    """
    if image_np.ndim == 2:
        image_np = image_np[:, :, np.newaxis]
    image_batch = image_np[np.newaxis].astype(np.float32) / 255.0  # (1, H, W, 1)
    model.eval()
    with torch.no_grad():
        image_t = to_tensor(image_batch, device)
        outs = model(image_t, mode='deploy')
    return [to_numpy_nhwc(o) for o in outs]


def _post_process_seg(seg_out_np):
    """Morphological post-processing on segmentation output."""
    round_seg = np.round(np.squeeze(seg_out_np))
    seg = 1 - round_seg
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10))
    seg = cv2.morphologyEx(seg.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    seg = cv2.morphologyEx(seg, cv2.MORPH_OPEN, kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    seg = cv2.dilate(seg, kernel)
    return seg


def deploy_with_GT(deploy_set, output_dir, model_path, FineNet_path=None, set_name=None):
    if set_name is None:
        set_name = deploy_set.split('/')[-2]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    img_name, folder_name, img_size = get_maximum_img_size_and_names(deploy_set)

    mkdir(output_dir + '/' + set_name + '/')
    mkdir(output_dir + '/' + set_name + '/mnt_results/')
    mkdir(output_dir + '/' + set_name + '/seg_results/')
    mkdir(output_dir + '/' + set_name + '/OF_results/')

    logging.info("Predicting %s:", set_name)

    model = CoarseNet().to(device)
    if model_path.endswith('.h5'):
        model.load_from_keras_h5(model_path)
    else:
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    isHavingFineNet = False
    model_FineNet = None
    if isHavingFineNet and FineNet_path is not None:
        from FineNet_model import FineNet
        model_FineNet = FineNet(num_classes=2).to(device)
        model_FineNet.load_from_keras_h5(FineNet_path)
        model_FineNet.eval()

    time_c = []
    ave_prf_nms = []

    for i, test in enumerate(load_data((img_name, folder_name, img_size), rand=False, aug=0.0, batch_size=1)):
        logging.info("%s %d / %d: %s", set_name, i + 1, len(img_name), img_name[i])
        time_start = time()

        from PIL import Image as PILImage
        image = np.array(PILImage.open(deploy_set + 'img_files/' + img_name[i] + '.bmp').convert('L'))
        mask  = np.array(PILImage.open(deploy_set + 'seg_files/' + img_name[i] + '.bmp').convert('L')) / 255.0

        img_size_curr = np.array(image.shape, dtype=np.int32) // 8 * 8
        image = image[:img_size_curr[0], :img_size_curr[1]]
        mask  = mask[:img_size_curr[0], :img_size_curr[1]]

        original_image = image.copy()

        texture_img = FastEnhanceTexture(image, sigma=2.5, show=False)
        dir_map, fre_map = get_maps_STFT(texture_img, patch_size=64, block_size=16, preprocess=True)

        outs = _run_model_on_image(model, image, device)
        enh_img, enh_img_imag, enh_img_real, ori_out_1, ori_out_2, seg_out, mnt_o_out, mnt_w_out, mnt_h_out, mnt_s_out = outs

        time_afterconv = time()

        seg_out_post = _post_process_seg(seg_out)

        mnt_gt = label2mnt(test[7], test[4], test[5], test[6])

        final_minutiae_score_threshold = 0.45
        early_minutiae_thres = final_minutiae_score_threshold + 0.05

        while final_minutiae_score_threshold >= 0:
            mnt = label2mnt(np.squeeze(mnt_s_out) * np.round(np.squeeze(seg_out_post)),
                            mnt_w_out, mnt_h_out, mnt_o_out, thresh=early_minutiae_thres)
            mnt_nms_1 = py_cpu_nms(mnt, 0.5)
            mnt_nms_2 = nms(mnt)
            if mnt_nms_1.shape[0] > 4 and mnt_nms_2.shape[0] > 4:
                break
            final_minutiae_score_threshold -= 0.05
            early_minutiae_thres -= 0.05

        mnt_nms = fuse_nms(mnt_nms_1, mnt_nms_2)
        mnt_nms = mnt_nms[mnt_nms[:, 3] > early_minutiae_thres, :]

        if isHavingFineNet and model_FineNet is not None:
            patch_minu_radio = 22
            mnt_refined = []
            for idx_minu in range(mnt_nms.shape[0]):
                try:
                    x_begin = int(mnt_nms[idx_minu, 1]) - patch_minu_radio
                    y_begin = int(mnt_nms[idx_minu, 0]) - patch_minu_radio
                    patch_minu = original_image[x_begin:x_begin + 2*patch_minu_radio,
                                                y_begin:y_begin + 2*patch_minu_radio]
                    patch_minu = cv2.resize(patch_minu, dsize=(224, 224), interpolation=cv2.INTER_NEAREST)
                    patch_t = torch.tensor(
                        np.stack([patch_minu]*3, axis=0)[np.newaxis].astype(np.float32) / 255.0
                    ).to(device)
                    with torch.no_grad():
                        prob = model_FineNet(patch_t).cpu().numpy()[0]
                    tmp_mnt = mnt_nms[idx_minu, :].copy()
                    tmp_mnt[3] = (4 * tmp_mnt[3] + prob[0]) / 5
                    mnt_refined.append(tmp_mnt)
                except Exception:
                    mnt_refined.append(mnt_nms[idx_minu, :])
            mnt_nms = np.array(mnt_refined)

        if mnt_nms.shape[0] > 0:
            mnt_nms = mnt_nms[mnt_nms[:, 3] > final_minutiae_score_threshold, :]

        final_mask = ndimage.zoom(np.round(np.squeeze(seg_out_post)), [8, 8], order=0)

        show_orientation_field(original_image, dir_map + np.pi, mask=final_mask,
                               fname="%s/%s/OF_results/%s_OF.jpg" % (output_dir, set_name, img_name[i]))
        fuse_minu_orientation(dir_map, mnt_nms, mode=3)

        time_afterpost = time()
        mnt_writer(mnt_nms, img_name[i], img_size_curr,
                   "%s/%s/mnt_results/%s.mnt" % (output_dir, set_name, img_name[i]))
        draw_minutiae_overlay_with_score(image, mnt_nms, mnt_gt[:, :3],
                                         "%s/%s/%s_minu.jpg" % (output_dir, set_name, img_name[i]),
                                         saveimage=True)

        from PIL import Image as PILImage2
        PILImage2.fromarray((final_mask * 255).astype(np.uint8)).save(
            "%s/%s/seg_results/%s_seg.jpg" % (output_dir, set_name, img_name[i]))

        time_afterdraw = time()
        time_c.append([time_afterconv - time_start, time_afterpost - time_afterconv,
                        time_afterdraw - time_afterpost])
        logging.info("load+conv: %.3fs, seg-postpro+nms: %.3f, draw: %.3f",
                     time_c[-1][0], time_c[-1][1], time_c[-1][2])

        p, r, f, l, o = metric_P_R_F(mnt_gt, mnt_nms)
        ave_prf_nms.append([p, r, f, l, o])
        print(p, r, f)

    time_c = np.mean(np.array(time_c), axis=0)
    ave_prf_nms = np.mean(np.array(ave_prf_nms), 0)
    print("Precision: %f\tRecall: %f\tF1-measure: %f" % (ave_prf_nms[0], ave_prf_nms[1], ave_prf_nms[2]))
    logging.info("Average: load+conv: %.3fs, post+nms: %.3f, draw: %.3f", time_c[0], time_c[1], time_c[2])


def inference(deploy_set, output_dir, model_path, FineNet_path=None, set_name=None,
              file_ext='.bmp', isHavingFineNet=False):
    if set_name is None:
        set_name = deploy_set.split('/')[-2]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    mkdir(output_dir + '/' + set_name + '/')
    mkdir(output_dir + '/' + set_name + '/mnt_results/')
    mkdir(output_dir + '/' + set_name + '/seg_results/')
    mkdir(output_dir + '/' + set_name + '/OF_results/')

    logging.info("Predicting %s:", set_name)

    _, img_name = get_files_in_folder(deploy_set + 'img_files/', file_ext)
    print(deploy_set)

    model = CoarseNet().to(device)
    if model_path.endswith('.h5'):
        model.load_from_keras_h5(model_path)
    else:
        model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    model_FineNet = None
    if isHavingFineNet and FineNet_path is not None:
        from FineNet_model import FineNet
        model_FineNet = FineNet(num_classes=2).to(device)
        model_FineNet.load_from_keras_h5(FineNet_path)
        model_FineNet.eval()

    time_c = []

    for i in range(len(img_name)):
        print(i)

        from PIL import Image as PILImage
        image = np.array(PILImage.open(deploy_set + 'img_files/' + img_name[i] + file_ext).convert('L'))

        img_size_curr = np.array(image.shape, dtype=np.int32) // 8 * 8

        try:
            mask = np.array(PILImage.open(deploy_set + 'seg_files/' + img_name[i] + '.jpg').convert('L')) / 255.0
        except Exception:
            mask = np.ones((img_size_curr[0], img_size_curr[1]))

        image = image[:img_size_curr[0], :img_size_curr[1]]
        mask  = mask[:img_size_curr[0], :img_size_curr[1]]

        original_image = image.copy()

        texture_img = FastEnhanceTexture(image, sigma=2.5, show=False)
        dir_map, fre_map = get_maps_STFT(texture_img, patch_size=64, block_size=16, preprocess=True)

        image = image * mask

        logging.info("%s %d / %d: %s", set_name, i + 1, len(img_name), img_name[i])
        time_start = time()

        outs = _run_model_on_image(model, image, device)
        enh_img, enh_img_imag, enh_img_real, ori_out_1, ori_out_2, seg_out, mnt_o_out, mnt_w_out, mnt_h_out, mnt_s_out = outs
        time_afterconv = time()

        seg_out_post = _post_process_seg(seg_out)

        max_num_minu = 20
        min_num_minu = 6
        early_minutiae_thres = 0.5

        mnt = label2mnt(np.squeeze(mnt_s_out) * np.round(np.squeeze(seg_out_post)),
                        mnt_w_out, mnt_h_out, mnt_o_out, thresh=0)

        mnt_nms_1 = py_cpu_nms(mnt, 0.5)
        mnt_nms_2 = nms(mnt)
        if mnt_nms_1.shape[0] > 0:
            mnt_nms_1 = mnt_nms_1[mnt_nms_1[:, 3].argsort()[::-1]]

        mnt_nms_1_copy = mnt_nms_1.copy()
        mnt_nms_2_copy = mnt_nms_2.copy()

        while early_minutiae_thres > 0:
            mnt_nms_1 = mnt_nms_1_copy[mnt_nms_1_copy[:, 3] > early_minutiae_thres, :]
            mnt_nms_2 = mnt_nms_2_copy[mnt_nms_2_copy[:, 3] > early_minutiae_thres, :]
            if mnt_nms_1.shape[0] > max_num_minu or mnt_nms_2.shape[0] > max_num_minu:
                mnt_nms_1 = mnt_nms_1[:max_num_minu, :]
                mnt_nms_2 = mnt_nms_2[:max_num_minu, :]
            if mnt_nms_1.shape[0] > min_num_minu and mnt_nms_2.shape[0] > min_num_minu:
                break
            early_minutiae_thres -= 0.05

        mnt_nms = fuse_nms(mnt_nms_1, mnt_nms_2)
        final_minutiae_score_threshold = early_minutiae_thres - 0.05

        if isHavingFineNet and model_FineNet is not None:
            patch_minu_radio = 22
            mnt_refined = []
            for idx_minu in range(mnt_nms.shape[0]):
                try:
                    x_begin = int(mnt_nms[idx_minu, 1]) - patch_minu_radio
                    y_begin = int(mnt_nms[idx_minu, 0]) - patch_minu_radio
                    patch_minu = original_image[x_begin:x_begin + 2*patch_minu_radio,
                                                y_begin:y_begin + 2*patch_minu_radio]
                    patch_minu = cv2.resize(patch_minu, dsize=(224, 224), interpolation=cv2.INTER_NEAREST)
                    patch_t = torch.tensor(
                        np.stack([patch_minu]*3, axis=0)[np.newaxis].astype(np.float32) / 255.0
                    ).to(device)
                    with torch.no_grad():
                        prob = model_FineNet(patch_t).cpu().numpy()[0]
                    tmp_mnt = mnt_nms[idx_minu, :].copy()
                    tmp_mnt[3] = (4 * tmp_mnt[3] + prob[0]) / 5
                    mnt_refined.append(tmp_mnt)
                except Exception:
                    mnt_refined.append(mnt_nms[idx_minu, :])
            mnt_nms = np.array(mnt_refined)

        if mnt_nms.shape[0] > 0:
            mnt_nms = mnt_nms[mnt_nms[:, 3] > final_minutiae_score_threshold, :]

        final_mask = ndimage.zoom(np.round(np.squeeze(seg_out_post).astype(float)), [8, 8], order=0)

        show_orientation_field(original_image, dir_map + np.pi, mask=final_mask,
                               fname="%s/%s/OF_results/%s_OF.jpg" % (output_dir, set_name, img_name[i]))
        fuse_minu_orientation(dir_map, mnt_nms, mode=3)

        time_afterpost = time()
        mnt_writer(mnt_nms, img_name[i], img_size_curr,
                   "%s/%s/mnt_results/%s.mnt" % (output_dir, set_name, img_name[i]))
        draw_minutiae(image, mnt_nms,
                      "%s/%s/%s_minu.jpg" % (output_dir, set_name, img_name[i]), saveimage=True)

        from PIL import Image as PILImage2
        PILImage2.fromarray((final_mask * 255).astype(np.uint8)).save(
            "%s/%s/seg_results/%s_seg.jpg" % (output_dir, set_name, img_name[i]))

        time_afterdraw = time()
        time_c.append([time_afterconv - time_start, time_afterpost - time_afterconv,
                        time_afterdraw - time_afterpost])
        logging.info("load+conv: %.3fs, post+nms: %.3f, draw: %.3f",
                     time_c[-1][0], time_c[-1][1], time_c[-1][2])

    time_c = np.mean(np.array(time_c), axis=0)
    logging.info("Average: load+conv: %.3fs, post+nms: %.3f, draw: %.3f", time_c[0], time_c[1], time_c[2])


def fuse_minu_orientation(dir_map, mnt, mode=1, block_size=16):
    """Fuse minutiae orientation with orientation field."""
    blkH, blkW = dir_map.shape
    dir_map = dir_map % (2 * np.pi)

    if mode == 1 or mode == 3:
        for k in range(mnt.shape[0]):
            ori_value = dir_map[int(mnt[k, 1] // block_size), int(mnt[k, 0] // block_size)]
            mnt_ori = mnt[k, 2] % (2 * np.pi)

            # Find closest compatible direction (0–2π minutiae, 0–π orientation field)
            candidates = [ori_value, ori_value + np.pi, ori_value - np.pi]
            candidates = [c % (2 * np.pi) for c in candidates]
            diffs = [abs(mnt_ori - c) for c in candidates]
            diffs = [min(d, 2*np.pi - d) for d in diffs]
            best = candidates[diffs.index(min(diffs))]

            if mode == 1:
                mnt[k, 2] = best
            else:  # mode 3: average
                mnt[k, 2] = (mnt_ori + best) / 2.0
