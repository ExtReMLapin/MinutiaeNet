"""
Load pre-trained Keras HDF5 weights into PyTorch CoarseNet / FineNet models.

Keras convention  : NHWC (channels last), Conv kernel shape (H, W, in, out)
PyTorch convention: NCHW (channels first), Conv kernel shape (out, in, H, W)
"""

import h5py
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _get_module(model, path):
    """Navigate a module by dot-separated attribute path, e.g. 'conv_1_0.conv'."""
    obj = model
    for part in path.split('.'):
        obj = getattr(obj, part)
    return obj


def _load_conv(module, layer_weights):
    kernel = np.array(layer_weights['kernel:0'])           # (H, W, in, out)
    kernel = np.transpose(kernel, (3, 2, 0, 1)).astype(np.float32)  # (out, in, H, W)
    module.weight.data.copy_(torch.tensor(kernel))
    if 'bias:0' in layer_weights and module.bias is not None:
        bias = np.array(layer_weights['bias:0']).astype(np.float32)
        module.bias.data.copy_(torch.tensor(bias))


def _load_bn(module, layer_weights):
    module.weight.data.copy_(torch.tensor(np.array(layer_weights['gamma:0']).astype(np.float32)))
    module.bias.data.copy_(torch.tensor(np.array(layer_weights['beta:0']).astype(np.float32)))
    module.running_mean.data.copy_(torch.tensor(np.array(layer_weights['moving_mean:0']).astype(np.float32)))
    module.running_var.data.copy_(torch.tensor(np.array(layer_weights['moving_variance:0']).astype(np.float32)))


def _load_prelu(module, layer_weights):
    alpha = np.array(layer_weights['alpha:0']).squeeze().astype(np.float32)  # (1,1,C) → (C,)
    module.weight.data.copy_(torch.tensor(alpha))


def _get_layer_weights(f, layer_name):
    """Get the weight dict for a named layer from the h5 file."""
    if layer_name in f:
        sub = f[layer_name]
        # Keras 2.x stores weights under layer_name/layer_name/...
        if layer_name in sub:
            return sub[layer_name]
        # fallback: directly
        return sub
    raise KeyError(f"Layer '{layer_name}' not found in h5 file. Available: {list(f.keys())[:10]}")


# ---------------------------------------------------------------------------
# CoarseNet weight mapping
# ---------------------------------------------------------------------------
# Format: (h5_layer_name, pytorch_module_path, weight_type)
# weight_type: 'conv' | 'bn' | 'prelu'

def _build_coarsenet_triples():
    triples = []

    def add_cbp(h5_conv, h5_bn, h5_prelu, pt_path):
        """Add Conv+BN+PReLU triple."""
        triples.append((h5_conv,   pt_path + '.conv',  'conv'))
        triples.append((h5_bn,     pt_path + '.bn',    'bn'))
        triples.append((h5_prelu,  pt_path + '.prelu', 'prelu'))

    # ---- Initial convolutions ----
    add_cbp('conv1_0',  'bn-1_0',  'prelu-1_0',  'conv_1_0')
    add_cbp('conv1_1',  'bn-1_1',  'prelu-1_1',  'conv_1_1')
    add_cbp('conv1_2',  'bn-1_2',  'prelu-1_2',  'conv_1_2')

    # ---- Block 1 ----
    add_cbp('conv2_1',  'bn-2_1',  'prelu-2_1',  'conv_2_1')
    add_cbp('conv2_2',  'bn-2_2',  'prelu-2_2',  'conv_2_2')
    add_cbp('conv2_3',  'bn-2_3',  'prelu-2_3',  'conv_2_3')
    add_cbp('conv2_1b', 'bn-2_1b', 'prelu-2_1b', 'conv_2_1b')
    add_cbp('conv2_2b', 'bn-2_2b', 'prelu-2_2b', 'conv_2_2b')
    add_cbp('conv2_3b', 'bn-2_3b', 'prelu-2_3b', 'conv_2_3b')
    add_cbp('conv2_1c', 'bn-2_1c', 'prelu-2_1c', 'conv_2_1c')
    add_cbp('conv2_2c', 'bn-2_2c', 'prelu-2_2c', 'conv_2_2c')
    add_cbp('conv2_3c', 'bn-2_3c', 'prelu-2_3c', 'conv_2_3c')

    # ---- Block 2 ----
    add_cbp('conv3_1',  'bn-3_1',  'prelu-3_1',  'conv_3_1')
    add_cbp('conv3_2',  'bn-3_2',  'prelu-3_2',  'conv_3_2')
    add_cbp('conv3_3',  'bn-3_3',  'prelu-3_3',  'conv_3_3')
    add_cbp('conv3_1b', 'bn-3_1b', 'prelu-3_1b', 'conv_3_1b')
    add_cbp('conv3_2b', 'bn-3_2b', 'prelu-3_2b', 'conv_3_2b')
    add_cbp('conv3_3b', 'bn-3_3b', 'prelu-3_3b', 'conv_3_3b')

    # ---- Block 3 ----
    add_cbp('conv3_1c', 'bn-3_1c', 'prelu-3_1c', 'conv_3_1c')
    add_cbp('conv3_2c', 'bn-3_2c', 'prelu-3_2c', 'conv_3_2c')
    add_cbp('conv3_3c', 'bn-3_3c', 'prelu-3_3c', 'conv_3_3c')
    add_cbp('conv3_4c', 'bn-3_4c', 'prelu-3_4c', 'conv_3_4c')

    # ---- ASPP ----
    add_cbp('conv4_1',       'bn-4_1', 'prelu-4_1', 'atrousconv_4_1')
    add_cbp('atrousconv4_2', 'bn-4_2', 'prelu-4_2', 'atrousconv_4_2')
    add_cbp('atrousconv4_3', 'bn-4_3', 'prelu-4_3', 'atrousconv_4_3')

    # ASPP ori/seg heads
    add_cbp('convori_1_1', 'bn-ori_1_1', 'prelu-ori_1_1', 'conv_ori_1_1')
    add_cbp('convori_2_1', 'bn-ori_2_1', 'prelu-ori_2_1', 'conv_ori_2_1')
    add_cbp('convori_3_1', 'bn-ori_3_1', 'prelu-ori_3_1', 'conv_ori_3_1')
    add_cbp('convseg_1_1', 'bn-seg_1_1', 'prelu-seg_1_1', 'conv_seg_1_1')
    add_cbp('convseg_2_1', 'bn-seg_2_1', 'prelu-seg_2_1', 'conv_seg_2_1')
    add_cbp('convseg_3_1', 'bn-seg_3_1', 'prelu-seg_3_1', 'conv_seg_3_1')

    # ASPP output Conv2D (no BN/PReLU)
    triples.append(('ori_1_2', 'ori_1_2', 'conv'))
    triples.append(('ori_2_2', 'ori_2_2', 'conv'))
    triples.append(('ori_3_2', 'ori_3_2', 'conv'))
    triples.append(('seg_1_2', 'seg_1_2', 'conv'))
    triples.append(('seg_2_2', 'seg_2_2', 'conv'))
    triples.append(('seg_3_2', 'seg_3_2', 'conv'))

    # ---- Gabor convolutions ----
    triples.append(('enh_img_real_1', 'enh_img_real_1', 'conv'))
    triples.append(('enh_img_imag_1', 'enh_img_imag_1', 'conv'))

    # ---- Minutiae path Block 1 ----
    add_cbp('convmnt_1_1',  'bn-mnt_1_1',  'prelu-mnt_1_1',  'conv_mnt_1_1')
    add_cbp('convmnt_1_2',  'bn-mnt_1_2',  'prelu-mnt_1_2',  'conv_mnt_1_2')
    add_cbp('convmnt_1_3',  'bn-mnt_1_3',  'prelu-mnt_1_3',  'conv_mnt_1_3')
    add_cbp('convmnt_1_1b', 'bn-mnt_1_1b', 'prelu-mnt_1_1b', 'conv_mnt_1_1b')
    add_cbp('convmnt_1_2b', 'bn-mnt_1_2b', 'prelu-mnt_1_2b', 'conv_mnt_1_2b')
    add_cbp('convmnt_1_3b', 'bn-mnt_1_3b', 'prelu-mnt_1_3b', 'conv_mnt_1_3b')

    # ---- Minutiae path Block 2 ----
    add_cbp('convmnt_2_1',  'bn-mnt_2_1',  'prelu-mnt_2_1',  'conv_mnt_2_1')
    add_cbp('convmnt_2_2',  'bn-mnt_2_2',  'prelu-mnt_2_2',  'conv_mnt_2_2')
    add_cbp('convmnt_2_3',  'bn-mnt_2_3',  'prelu-mnt_2_3',  'conv_mnt_2_3')
    add_cbp('convmnt_2_1b', 'bn-mnt_2_1b', 'prelu-mnt_2_1b', 'conv_mnt_2_1b')
    add_cbp('convmnt_2_2b', 'bn-mnt_2_2b', 'prelu-mnt_2_2b', 'conv_mnt_2_2b')
    add_cbp('convmnt_2_3b', 'bn-mnt_2_3b', 'prelu-mnt_2_3b', 'conv_mnt_2_3b')

    # ---- Minutiae path Block 3 ----
    add_cbp('convmnt_3_1', 'bn-mnt_3_1', 'prelu-mnt_3_1', 'conv_mnt_3_1')
    add_cbp('convmnt_3_2', 'bn-mnt_3_2', 'prelu-mnt_3_2', 'conv_mnt_3_2')
    add_cbp('convmnt_3_3', 'bn-mnt_3_3', 'prelu-mnt_3_3', 'conv_mnt_3_3')
    add_cbp('convmnt_3_4', 'bn-mnt_3_4', 'prelu-mnt_3_4', 'conv_mnt_3_4')

    # ---- Minutiae output heads (Conv+BN+PReLU) ----
    add_cbp('convmnt_o_1_1', 'bn-mnt_o_1_1', 'prelu-mnt_o_1_1', 'conv_mnt_o_1_1')
    add_cbp('convmnt_w_1_1', 'bn-mnt_w_1_1', 'prelu-mnt_w_1_1', 'conv_mnt_w_1_1')
    add_cbp('convmnt_h_1_1', 'bn-mnt_h_1_1', 'prelu-mnt_h_1_1', 'conv_mnt_h_1_1')
    add_cbp('convmnt_s_1_1', 'bn-mnt_s_1_1', 'prelu-mnt_s_1_1', 'conv_mnt_s_1_1')

    # ---- Minutiae output Conv2D (no BN/PReLU) ----
    triples.append(('mnt_o_1_2', 'mnt_o_1_2', 'conv'))
    triples.append(('mnt_w_1_2', 'mnt_w_1_2', 'conv'))
    triples.append(('mnt_h_1_2', 'mnt_h_1_2', 'conv'))
    triples.append(('mnt_s_1_2', 'mnt_s_1_2', 'conv'))

    return triples


def load_coarsenet_weights(model, h5_path, strict=True, verbose=False):
    """Load CoarseNet weights from a Keras HDF5 file into the PyTorch model.

    Args:
        model: CoarseNet instance
        h5_path: path to CoarseNet.h5
        strict: if True, raise error on missing layers; if False, warn and skip
        verbose: print each loaded layer name
    """
    triples = _build_coarsenet_triples()
    loaded, skipped = 0, 0

    with h5py.File(h5_path, 'r') as f:
        for h5_name, pt_path, wtype in triples:
            try:
                lw = _get_layer_weights(f, h5_name)
            except KeyError as e:
                if strict:
                    raise
                print(f"[load_coarsenet] WARNING: {e}, skipping")
                skipped += 1
                continue

            try:
                module = _get_module(model, pt_path)
            except AttributeError:
                msg = f"[load_coarsenet] PyTorch module not found: '{pt_path}'"
                if strict:
                    raise AttributeError(msg)
                print(f"WARNING: {msg}, skipping")
                skipped += 1
                continue

            if wtype == 'conv':
                _load_conv(module, lw)
            elif wtype == 'bn':
                _load_bn(module, lw)
            elif wtype == 'prelu':
                _load_prelu(module, lw)

            if verbose:
                print(f"[load_coarsenet] Loaded {h5_name} → {pt_path} ({wtype})")
            loaded += 1

    print(f"[load_coarsenet] Loaded {loaded} layers, skipped {skipped} from {h5_path}")


# ---------------------------------------------------------------------------
# FineNet weight loading (loaded after FineNet model is defined)
# ---------------------------------------------------------------------------

def _load_bn_no_gamma(module, layer_weights):
    """Load BN where Keras used scale=False (no gamma). Sets weight=1, loads beta+stats."""
    if 'beta:0' in layer_weights and module.bias is not None:
        module.bias.data.copy_(torch.tensor(np.array(layer_weights['beta:0']).astype(np.float32)))
    if module.weight is not None:
        module.weight.data.fill_(1.0)  # gamma=1 since scale=False
    module.running_mean.data.copy_(torch.tensor(np.array(layer_weights['moving_mean:0']).astype(np.float32)))
    module.running_var.data.copy_(torch.tensor(np.array(layer_weights['moving_variance:0']).astype(np.float32)))


def _build_finenet_triples():
    """Build ordered list of (h5_name, pytorch_path, weight_type) for FineNet.

    The h5 file stores weights under model_weights/. Conv layers are numbered
    conv2d_1..203 in Keras build order; batch_normalization_N matches conv2d_N.
    Block projection convs are stored separately as blockXX_N_conv.
    weight_type: 'conv' | 'bn_no_gamma' | 'conv_bias' | 'dense'
    """
    triples = []
    conv_idx = [0]  # mutable counter

    def add_conv_bn(pt_base):
        """Add a regular Conv2dBn (no bias conv + BN with scale=False)."""
        conv_idx[0] += 1
        n = conv_idx[0]
        triples.append((f'conv2d_{n}',           pt_base + '.conv',  'conv'))
        triples.append((f'batch_normalization_{n}', pt_base + '.bn', 'bn_no_gamma'))

    def add_block_up(h5_name, pt_path):
        """Add a block projection conv (bias=True, no BN)."""
        triples.append((h5_name, pt_path + '.conv', 'conv_bias'))

    # ---- Stem ----
    add_conv_bn('stem_conv1')
    add_conv_bn('stem_conv2')
    add_conv_bn('stem_conv3')
    add_conv_bn('stem_conv4')
    add_conv_bn('stem_conv5')

    # ---- mixed_5b ----
    add_conv_bn('mixed_5b_b0')
    add_conv_bn('mixed_5b_b1.0')
    add_conv_bn('mixed_5b_b1.1')
    add_conv_bn('mixed_5b_b2.0')
    add_conv_bn('mixed_5b_b2.1')
    add_conv_bn('mixed_5b_b2.2')
    add_conv_bn('mixed_5b_bp.1')

    # ---- 10x block35 ----
    for i in range(10):
        base = f'block35.{i}'
        add_conv_bn(f'{base}.branch_0')
        add_conv_bn(f'{base}.branch_1.0')
        add_conv_bn(f'{base}.branch_1.1')
        add_conv_bn(f'{base}.branch_2.0')
        add_conv_bn(f'{base}.branch_2.1')
        add_conv_bn(f'{base}.branch_2.2')
        add_block_up(f'block35_{i+1}_conv', f'{base}.up')

    # ---- Reduction-A (mixed_6a) ----
    add_conv_bn('red_a_b0')
    add_conv_bn('red_a_b1.0')
    add_conv_bn('red_a_b1.1')
    add_conv_bn('red_a_b1.2')

    # ---- 20x block17 ----
    for i in range(20):
        base = f'block17.{i}'
        add_conv_bn(f'{base}.branch_0')
        add_conv_bn(f'{base}.branch_1.0')
        add_conv_bn(f'{base}.branch_1.1')
        add_conv_bn(f'{base}.branch_1.2')
        add_block_up(f'block17_{i+1}_conv', f'{base}.up')

    # ---- Reduction-B (mixed_7a) ----
    add_conv_bn('red_b_b0.0')
    add_conv_bn('red_b_b0.1')
    add_conv_bn('red_b_b1.0')
    add_conv_bn('red_b_b1.1')
    add_conv_bn('red_b_b2.0')
    add_conv_bn('red_b_b2.1')
    add_conv_bn('red_b_b2.2')

    # ---- 9x block8 + 1 block8_last ----
    for i in range(9):
        base = f'block8.{i}'
        add_conv_bn(f'{base}.branch_0')
        add_conv_bn(f'{base}.branch_1.0')
        add_conv_bn(f'{base}.branch_1.1')
        add_conv_bn(f'{base}.branch_1.2')
        add_block_up(f'block8_{i+1}_conv', f'{base}.up')
    # last block8 (scale=1.0, no activation)
    add_conv_bn('block8_last.branch_0')
    add_conv_bn('block8_last.branch_1.0')
    add_conv_bn('block8_last.branch_1.1')
    add_conv_bn('block8_last.branch_1.2')
    add_block_up('block8_10_conv', 'block8_last.up')

    # ---- Final conv ----
    conv_idx[0] += 1   # conv_7b is NOT a conv2d_N, handled separately below
    triples.append(('conv_7b',    'conv_7b.conv', 'conv'))
    triples.append(('conv_7b_bn', 'conv_7b.bn',   'bn_no_gamma'))

    # ---- Dense ----
    triples.append(('prediction', 'predictions', 'dense'))

    return triples


def load_finenet_weights(model, h5_path, strict=False, verbose=False):
    """Load FineNet weights from a Keras HDF5 file using explicit sequential mapping."""
    triples = _build_finenet_triples()
    loaded, skipped = 0, 0

    with h5py.File(h5_path, 'r') as f:
        mw = f['model_weights']

        for h5_name, pt_path, wtype in triples:
            # Navigate h5: model_weights/layer_name/layer_name/weight
            if h5_name not in mw:
                if strict:
                    raise KeyError(f"[load_finenet] h5 layer not found: {h5_name}")
                if verbose:
                    print(f"[load_finenet] SKIP (not in h5): {h5_name}")
                skipped += 1
                continue

            grp = mw[h5_name]
            lw = grp[h5_name] if h5_name in grp else grp

            try:
                module = _get_module(model, pt_path)
            except AttributeError:
                msg = f"[load_finenet] PyTorch module not found: '{pt_path}'"
                if strict:
                    raise AttributeError(msg)
                print(f"WARNING: {msg}, skipping")
                skipped += 1
                continue

            try:
                if wtype == 'conv':
                    _load_conv(module, lw)
                elif wtype == 'conv_bias':
                    _load_conv(module, lw)
                elif wtype == 'bn_no_gamma':
                    _load_bn_no_gamma(module, lw)
                elif wtype == 'dense':
                    # Linear: h5 kernel (in, out) → PyTorch weight (out, in)
                    kernel = np.array(lw['kernel:0']).astype(np.float32).T
                    module.weight.data.copy_(torch.tensor(kernel))
                    if 'bias:0' in lw and module.bias is not None:
                        module.bias.data.copy_(torch.tensor(np.array(lw['bias:0']).astype(np.float32)))
            except Exception as e:
                msg = f"[load_finenet] Error loading {h5_name} → {pt_path}: {e}"
                if strict:
                    raise RuntimeError(msg)
                print(f"WARNING: {msg}")
                skipped += 1
                continue

            if verbose:
                print(f"[load_finenet] Loaded {h5_name} → {pt_path} ({wtype})")
            loaded += 1

    print(f"[load_finenet] Loaded {loaded} layers, skipped {skipped} from {h5_path}")
