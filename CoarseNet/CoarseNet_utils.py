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

from functools import partial, reduce
from multiprocessing import Pool
from MinutiaeNet_utils import *
from scipy import ndimage, sparse
from scipy.signal.windows import gaussian as _scipy_gaussian
import scipy.signal as signal
if not hasattr(signal, 'gaussian'):
    signal.gaussian = _scipy_gaussian
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def sub_load_data(data, img_size, aug):
    img_name, dataset = data

    img = np.array(Image.open(dataset+'img_files/'+img_name+'.bmp').convert('L'))

    try:
        seg = np.array(Image.open(dataset + 'seg_files/' + img_name + '.bmp').convert('L'))
    except:
        seg = np.ones_like(img)

    try:
        ali = np.array(Image.open(dataset+'ori_files/'+img_name+'.jpg').convert('L'))
    except:
        ali = np.zeros_like(img)
    mnt = np.array(mnt_reader(dataset+'mnt_files/'+img_name+'.mnt'), dtype=float)

    if any(img.shape != img_size):
        # random pad mean values to reach required shape
        if np.random.rand()<aug:
            tra = np.int32(np.random.rand(2)*(np.array(img_size)-np.array(img.shape)))
        else:
            tra = np.int32(0.5*(np.array(img_size)-np.array(img.shape)))

        img_t = np.ones(img_size)*np.mean(img)
        seg_t = np.zeros(img_size)
        ali_t = np.ones(img_size)*np.mean(ali)

        img_t[tra[0]:tra[0]+img.shape[0],tra[1]:tra[1]+img.shape[1]] = img
        seg_t[tra[0]:tra[0]+img.shape[0],tra[1]:tra[1]+img.shape[1]] = seg
        ali_t[tra[0]:tra[0]+img.shape[0],tra[1]:tra[1]+img.shape[1]] = ali

        img = img_t
        seg = seg_t
        ali = ali_t
        mnt = mnt+np.array([tra[1],tra[0],0])

    if np.random.rand()<aug:
        # random rotation [0 - 360] & translation img_size / 4
        rot = np.random.rand() * 360
        tra = (np.random.rand(2)-0.5) / 2 * img_size
        img = ndimage.rotate(img, rot, reshape=False, mode='reflect')
        img = ndimage.shift(img, tra, mode='reflect')
        seg = ndimage.rotate(seg, rot, reshape=False, mode='constant')
        seg = ndimage.shift(seg, tra, mode='constant')
        ali = ndimage.rotate(ali, rot, reshape=False, mode='reflect')
        ali = ndimage.shift(ali, tra, mode='reflect')
        mnt_r = point_rot(mnt[:, :2], rot/180*np.pi, img.shape, img.shape)
        mnt = np.column_stack((mnt_r+tra[[1, 0]], mnt[:, 2]-rot/180*np.pi))

    # only keep mnt that stay in pic & not on border
    mnt = mnt[(8<=mnt[:,0])*(mnt[:,0]<img_size[1]-8)*(8<=mnt[:, 1])*(mnt[:,1]<img_size[0]-8), :]
    return img, seg, ali, mnt

use_multiprocessing = False
def load_data(dataset, tra_ori_model=None, rand=False, aug=0.0, batch_size=1, sample_rate=None):

    if type(dataset[0]) == str:
        img_name, folder_name, img_size = get_maximum_img_size_and_names(dataset, sample_rate)
    else:
        img_name, folder_name, img_size = dataset

    if rand:
        rand_idx = np.arange(len(img_name))
        np.random.shuffle(rand_idx)
        img_name = img_name[rand_idx]
        folder_name = folder_name[rand_idx]

    if batch_size > 1 and use_multiprocessing==True:
        p = Pool(batch_size)

    p_sub_load_data = partial(sub_load_data, img_size=img_size, aug=aug)

    for i in range(0, len(img_name), batch_size):
        have_alignment = np.ones([batch_size, 1, 1, 1])
        image = np.zeros((batch_size, img_size[0], img_size[1], 1))
        segment = np.zeros((batch_size, img_size[0], img_size[1], 1))
        alignment = np.zeros((batch_size, img_size[0], img_size[1], 1))

        minutiae_w = np.zeros((batch_size, img_size[0]//8, img_size[1]//8, 1))-1
        minutiae_h = np.zeros((batch_size, img_size[0]//8, img_size[1]//8, 1))-1
        minutiae_o = np.zeros((batch_size, img_size[0]//8, img_size[1]//8, 1))-1

        batch_name = [img_name[(i+j)%len(img_name)] for j in range(batch_size)]
        batch_f_name = [folder_name[(i+j)%len(img_name)] for j in range(batch_size)]

        if batch_size > 1 and use_multiprocessing==True:
            results = p.map(p_sub_load_data, zip(batch_name, batch_f_name))
        else:
            results = list(map(p_sub_load_data, zip(batch_name, batch_f_name)))

        for j in range(batch_size):
            img, seg, ali, mnt = results[j]
            if np.sum(ali) == 0:
                have_alignment[j, 0, 0, 0] = 0
            image[j, :, :, 0] = img / 255.0
            segment[j, :, :, 0] = seg / 255.0
            alignment[j, :, :, 0] = ali / 255.0
            if mnt.shape[0] > 0:
                minutiae_w[j, (mnt[:, 1]/8).astype(int), (mnt[:, 0]/8).astype(int), 0] = mnt[:, 0] % 8
                minutiae_h[j, (mnt[:, 1]/8).astype(int), (mnt[:, 0]/8).astype(int), 0] = mnt[:, 1] % 8
                minutiae_o[j, (mnt[:, 1]/8).astype(int), (mnt[:, 0]/8).astype(int), 0] = mnt[:, 2]

        # get seg
        label_seg = segment[:, ::8, ::8, :]
        label_seg[label_seg>0] = 1
        label_seg[label_seg<=0] = 0
        minutiae_seg = (minutiae_o!=-1).astype(float)

        # get ori & mnt — use numpy-based orientation estimation
        orientation_np = compute_orientation_numpy(alignment)
        orientation_np = orientation_np/np.pi*180+90
        orientation_np[orientation_np>=180.0] = 0.0  # orientation [0, 180)
        minutiae_o = minutiae_o/np.pi*180+90  # [90, 450)
        minutiae_o[minutiae_o>360] = minutiae_o[minutiae_o>360]-360  # to current coordinate system [0, 360)
        minutiae_ori_o = np.copy(minutiae_o)  # copy one
        minutiae_ori_o[minutiae_ori_o>=180] = minutiae_ori_o[minutiae_ori_o>=180]-180  # for strong ori label [0,180)

        # ori 2 gaussian
        gaussian_pdf = signal.gaussian(361, 3)
        y = np.reshape(np.arange(1, 180, 2), [1,1,1,-1])
        delta = np.array(np.abs(orientation_np - y), dtype=int)
        delta = np.minimum(delta, 180-delta)+180
        label_ori = gaussian_pdf[delta]

        # ori_o 2 gaussian
        delta = np.array(np.abs(minutiae_ori_o - y), dtype=int)
        delta = np.minimum(delta, 180-delta)+180
        label_ori_o = gaussian_pdf[delta]

        # mnt_o 2 gaussian
        y = np.reshape(np.arange(1, 360, 2), [1,1,1,-1])
        delta = np.array(np.abs(minutiae_o - y), dtype=int)
        delta = np.minimum(delta, 360-delta)+180
        label_mnt_o = gaussian_pdf[delta]

        # w 2 gaussian
        gaussian_pdf = signal.gaussian(17, 2)
        y = np.reshape(np.arange(0, 8), [1,1,1,-1])
        delta = (minutiae_w-y+8).astype(int)
        label_mnt_w = gaussian_pdf[delta]

        # h 2 gaussian
        delta = (minutiae_h-y+8).astype(int)
        label_mnt_h = gaussian_pdf[delta]

        # mnt cls label -1:neg, 0:no care, 1:pos
        label_mnt_s = np.copy(minutiae_seg)
        label_mnt_s[label_mnt_s==0] = -1  # neg to -1
        label_mnt_s = (label_mnt_s+ndimage.maximum_filter(label_mnt_s, size=(1,3,3,1)))/2  # around 3*3 pos -> 0

        # apply segmentation
        label_ori = label_ori * label_seg * have_alignment
        label_ori_o = label_ori_o * minutiae_seg
        label_mnt_o = label_mnt_o * minutiae_seg
        label_mnt_w = label_mnt_w * minutiae_seg
        label_mnt_h = label_mnt_h * minutiae_seg
        yield image, label_ori, label_ori_o, label_seg, label_mnt_w, label_mnt_h, label_mnt_o, label_mnt_s, batch_name

    if batch_size > 1 and use_multiprocessing==True:
        p.close()
        p.join()
    return


# ---------------------------------------------------------------------------
# Pure numpy helpers (used in data loading)
# ---------------------------------------------------------------------------

def merge_mul_np(arrays):
    return reduce(lambda x, y: x*y, arrays)

def merge_sum_np(arrays):
    return reduce(lambda x, y: x+y, arrays)

def reduce_sum_np(x):
    return np.sum(x, axis=-1, keepdims=True)

def merge_concat_np(arrays):
    return np.concatenate(arrays, axis=-1)


# ---------------------------------------------------------------------------
# PyTorch helpers (used in model forward() and loss functions)
# ---------------------------------------------------------------------------

kernal2angle = np.reshape(np.arange(1, 180, 2, dtype=float), [1, 1, 1, 90]) / 90. * np.pi  # 2angle = angle*2
sin2angle_np, cos2angle_np = np.sin(kernal2angle), np.cos(kernal2angle)

# PyTorch version: ori shape (N, C, H, W)
_kernal2angle_t = torch.tensor(
    np.reshape(np.arange(1, 180, 2, dtype=np.float32), [1, 90, 1, 1]) / 90. * np.pi
)

def ori2angle(ori):
    """ori: (N, 90, H, W) tensor -> sin2angle, cos2angle, modulus each (N,1,H,W)"""
    k = _kernal2angle_t.to(ori.device)
    sin2angle_ori = (ori * torch.sin(k)).sum(dim=1, keepdim=True)
    cos2angle_ori = (ori * torch.cos(k)).sum(dim=1, keepdim=True)
    modulus_ori = torch.sqrt(sin2angle_ori**2 + cos2angle_ori**2)
    return sin2angle_ori, cos2angle_ori, modulus_ori


def ori_highest_peak_torch(y_pred, length=180):
    """Apply circular Gaussian smoothing along channel dim to find dominant orientation peak.
    y_pred: (N, C, H, W) — returns smoothed version (N, C, H, W)
    """
    N, C, H, W = y_pred.shape
    # Build 1D Gaussian kernel from the center row of gausslabel
    glabel = gausslabel(length=length, stride=2).astype(np.float32)  # (1,1,C,C)
    k1d = glabel[0, 0, C // 2, :]  # center row → (C,)
    k1d = k1d / k1d.sum()
    k1d_t = torch.tensor(k1d, dtype=torch.float32, device=y_pred.device).view(1, 1, C)

    # Reshape for 1D conv: (N*H*W, 1, C)
    x = y_pred.permute(0, 2, 3, 1).reshape(N * H * W, 1, C)
    # Circular padding so output size = C
    pad = C // 2
    x_padded = torch.cat([x[:, :, -pad:], x, x[:, :, :pad]], dim=2)  # (NHW, 1, 2*pad+C)
    smoothed = F.conv1d(x_padded, k1d_t)  # output size = (2*pad+C - C + 1) = pad+1 ≠ C
    # Fix: use stride=1 with padding on both sides so output = C
    # Actually use padding='same' equivalent: pad to get output size = C
    # Simpler: use symmetric padding of (C-1)//2 on each side
    x_padded2 = torch.cat([x[:, :, -(C-1)//2:], x, x[:, :, :(C-1)//2]], dim=2)
    smoothed = F.conv1d(x_padded2, k1d_t)  # output size = ((C-1)//2 + C + (C-1)//2) - C + 1 = C
    return smoothed.reshape(N, H, W, C).permute(0, 3, 1, 2)


def select_max_torch(x):
    """Select the dominant orientation channel and set it to 1/(sum).
    x: (N, C, H, W) — returns hard selection (N, C, H, W)
    """
    eps = 1e-7
    x_max = x.max(dim=1, keepdim=True).values
    x_norm = x / (x_max + eps)
    x_hard = torch.where(x_norm > 0.999, x_norm, torch.zeros_like(x_norm))
    x_hard = x_hard / (x_hard.sum(dim=1, keepdim=True) + eps)
    return x_hard


def img_normalization_torch(img_input, m0=0.0, var0=1.0):
    """Normalize image tensor. img_input: (N, C, H, W)"""
    m = img_input.mean(dim=[1, 2, 3], keepdim=True)
    var = img_input.var(dim=[1, 2, 3], keepdim=True)
    after = torch.sqrt(var0 * (img_input - m) ** 2 / (var + 1e-7))
    return torch.where(img_input > m, m0 + after, m0 - after)


# ---------------------------------------------------------------------------
# Pure numpy orientation estimation (replaces Keras tra_ori_model)
# ---------------------------------------------------------------------------

def compute_orientation_numpy(alignment, stride=8, window=17):
    """Compute orientation field from alignment images.
    alignment: (N, H, W, 1) float array in [0,1]
    Returns: (N, H//stride, W//stride, 1) array of orientations in radians
    """
    from scipy.ndimage import uniform_filter
    results = []
    for img in alignment[:, :, :, 0]:
        img_f = img.astype(np.float32)
        # Sobel gradients
        sobelx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        sobely = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        from scipy.ndimage import convolve
        Ix = convolve(img_f, sobelx, mode='reflect')
        Iy = convolve(img_f, sobely, mode='reflect')
        Ix2 = Ix * Ix
        Iy2 = Iy * Iy
        Ixy = Ix * Iy
        # Window sum (stride)
        Gxx = uniform_filter(Ix2, size=window)[::stride, ::stride]
        Gyy = uniform_filter(Iy2, size=window)[::stride, ::stride]
        Gxy = uniform_filter(Ixy, size=window)[::stride, ::stride]
        # Orientation
        theta = np.arctan2(2 * Gxy, Gxx - Gyy) + np.pi
        # Smooth with Gaussian
        gauss = gaussian2d((5, 5), 1).astype(np.float32)
        from scipy.ndimage import convolve as ndi_convolve
        phi_x = ndi_convolve(np.cos(theta), gauss, mode='reflect')
        phi_y = ndi_convolve(np.sin(theta), gauss, mode='reflect')
        theta_smooth = np.arctan2(phi_y, phi_x) / 2
        results.append(theta_smooth[:, :, np.newaxis])
    return np.array(results)  # (N, H//stride, W//stride, 1)


# ---------------------------------------------------------------------------
# Metric functions (numpy-based, used in training loop logging)
# ---------------------------------------------------------------------------

def ori_acc_delta_k_np(y_true, y_pred, k=10, max_delta=180):
    """y_true, y_pred: (N, H, W, C) numpy arrays"""
    label_seg = (y_true.sum(axis=-1) > 0).astype(float)
    # Smooth pred
    angle = np.argmax(y_pred, axis=-1).astype(float) * 2.0 + 1.0
    angle_t = np.argmax(y_true, axis=-1).astype(float) * 2.0 + 1.0
    angle_delta = np.abs(angle_t - angle)
    acc = (np.minimum(angle_delta, max_delta - angle_delta) <= k).astype(float)
    acc = acc * label_seg
    denom = label_seg.sum() + 1e-7
    return acc.sum() / denom

def ori_acc_delta_10(y_true, y_pred):
    return ori_acc_delta_k_np(y_true, y_pred, 10)

def ori_acc_delta_20(y_true, y_pred):
    return ori_acc_delta_k_np(y_true, y_pred, 20)

def mnt_acc_delta_10(y_true, y_pred):
    return ori_acc_delta_k_np(y_true, y_pred, 10, 360)

def mnt_acc_delta_20(y_true, y_pred):
    return ori_acc_delta_k_np(y_true, y_pred, 20, 360)


def seg_acc_pos(y_true, y_pred):
    y_true = np.where(y_true < 0, 0, y_true)
    acc = (y_true == np.round(y_pred)).astype(float)
    return acc[y_true > 0].mean() if y_true.sum() > 0 else 0.0

def seg_acc_neg(y_true, y_pred):
    y_true = np.where(y_true < 0, 0, y_true)
    acc = (y_true == np.round(y_pred)).astype(float)
    neg = 1 - y_true
    return (acc * neg).sum() / (neg.sum() + 1e-7)

def seg_acc_all(y_true, y_pred):
    y_true = np.where(y_true < 0, 0, y_true)
    return (y_true == np.round(y_pred)).mean()

def mnt_mean_delta(y_true, y_pred):
    label_seg = (y_true.sum(axis=-1) > 0).astype(float)
    pos = np.argmax(y_pred, axis=-1).astype(float)
    pos_t = np.argmax(y_true, axis=-1).astype(float)
    pos_delta = np.abs(pos_t - pos) * label_seg
    return pos_delta.sum() / (label_seg.sum() + 1e-7)


# ---------------------------------------------------------------------------
# Minutiae reconstruction from model output maps
# ---------------------------------------------------------------------------

def label2mnt(mnt_s_out, mnt_w_out, mnt_h_out, mnt_o_out, thresh=0.5):
    mnt_s_out = np.squeeze(mnt_s_out)
    mnt_w_out = np.squeeze(mnt_w_out)
    mnt_h_out = np.squeeze(mnt_h_out)
    mnt_o_out = np.squeeze(mnt_o_out)
    assert len(mnt_s_out.shape)==2 and len(mnt_w_out.shape)==3 and len(mnt_h_out.shape)==3 and len(mnt_o_out.shape)==3

    # get cls results
    mnt_sparse = sparse.coo_matrix(mnt_s_out>thresh)
    mnt_list = np.array(list(zip(mnt_sparse.row, mnt_sparse.col)), dtype=np.int32)
    if mnt_list.shape[0] == 0:
        return np.zeros((0, 4))

    # get regression results
    mnt_w_out = np.argmax(mnt_w_out, axis=-1)
    mnt_h_out = np.argmax(mnt_h_out, axis=-1)
    mnt_o_out = np.argmax(mnt_o_out, axis=-1)

    # get final mnt
    mnt_final = np.zeros((len(mnt_list), 4))
    mnt_final[:, 0] = mnt_sparse.col*8 + mnt_w_out[mnt_list[:,0], mnt_list[:,1]]
    mnt_final[:, 1] = mnt_sparse.row*8 + mnt_h_out[mnt_list[:,0], mnt_list[:,1]]
    mnt_final[:, 2] = (mnt_o_out[mnt_list[:,0], mnt_list[:,1]]*2-89.)/180*np.pi
    mnt_final[mnt_final[:, 2]<0.0, 2] = mnt_final[mnt_final[:, 2]<0.0, 2]+2*np.pi
    mnt_final[:, 2] = (-mnt_final[:, 2]) % (2*np.pi)
    mnt_final[:, 3] = mnt_s_out[mnt_list[:,0], mnt_list[:, 1]]

    return mnt_final


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def get_maximum_img_size_and_names(dataset, sample_rate=None, max_size=None):
    if isinstance(dataset, str):
        dataset = [dataset]
    if sample_rate is None:
        sample_rate = [1]*len(dataset)
    img_name, folder_name, img_size = [], [], []

    for folder, rate in zip(dataset, sample_rate):
        _, img_name_t = get_files_in_folder(folder, 'img_files/*'+'.bmp')
        img_name.extend(img_name_t.tolist()*rate)
        folder_name.extend([folder]*img_name_t.shape[0]*rate)

        img_size.append(np.array(
            Image.open(folder + 'img_files/' + img_name_t[0] + '.bmp').convert('L')
        ).shape)

    img_name = np.asarray(img_name)
    folder_name = np.asarray(folder_name)
    img_size = np.max(np.asarray(img_size), axis=0)
    # let img_size % 8 == 0
    img_size = np.array(np.ceil(img_size / 8) * 8, dtype=np.int32)
    return img_name, folder_name, img_size
