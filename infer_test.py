"""
End-to-end MinutiaeNet inference on ./images_test/ images.
Scales high-resolution images down to ~400px tall, runs CoarseNet and FineNet,
then evaluates against JSON bounding-box annotations.

Usage:
    python infer_test.py [--threshold 0.45] [--max_images 5] [--output_dir results/]
"""

import sys, os, json, argparse
import numpy as np
from PIL import Image
import torch
from scipy.ndimage import maximum_filter

# ---- path setup ----
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'CoarseNet'))
sys.path.insert(0, os.path.join(ROOT, 'FineNet'))

from CoarseNet_model import CoarseNet
from FineNet_model import FineNet
from load_weights import load_coarsenet_weights, load_finenet_weights

# ---- constants ----
COARSENET_H5  = os.path.join(ROOT, 'Models', 'CoarseNet.h5')
FINENET_H5    = os.path.join(ROOT, 'Models', 'FineNet.h5')
IMAGE_DIR     = os.path.join(ROOT, 'images_test')
TARGET_HEIGHT = 400          # downscale all images to this height
COARSENET_STRIDE = 8         # CoarseNet output stride (output cell = 8 input pixels)
PATCH_SIZE    = 224          # FineNet input patch size (in original-scale pixels)
MIN_SEG_SCORE = 0.1          # segmentation threshold


def load_models(device):
    print("Loading CoarseNet...")
    coarse = CoarseNet()
    load_coarsenet_weights(coarse, COARSENET_H5)
    coarse.to(device).eval()

    print("Loading FineNet...")
    fine = FineNet(num_classes=2)
    load_finenet_weights(fine, FINENET_H5)
    fine.to(device).eval()

    return coarse, fine


def scale_image(pil_img, target_height=TARGET_HEIGHT):
    """Scale image to target_height maintaining aspect ratio."""
    orig_w, orig_h = pil_img.size
    scale = target_height / orig_h
    new_w = int(round(orig_w * scale))
    new_h = target_height
    # Make dimensions divisible by 8 (required for CoarseNet stride)
    new_w = (new_w // 8) * 8
    new_h = (new_h // 8) * 8
    actual_scale_x = new_w / orig_w
    actual_scale_y = new_h / orig_h
    resized = pil_img.resize((new_w, new_h), Image.BILINEAR)
    return resized, actual_scale_x, actual_scale_y


def coarsenet_inference(model, img_gray_pil, device):
    """Run CoarseNet on a grayscale PIL image.
    Returns (mnt_s_np, seg_np) as numpy arrays with shape (H//8, W//8).
    """
    img_np = np.array(img_gray_pil, dtype=np.float32) / 255.0
    img_t = torch.tensor(img_np[None, None]).to(device)  # (1, 1, H, W)

    with torch.no_grad():
        outputs = model(img_t)

    # outputs: ori1, ori2, seg, mnt_o, mnt_w, mnt_h, mnt_s
    seg_np  = outputs[2].squeeze().cpu().numpy()   # (H//8, W//8) in [-1,1]
    mnt_s_np = outputs[6].squeeze().cpu().numpy()  # (H//8, W//8) in [0,1]
    return mnt_s_np, seg_np


def extract_finenet_patch(img_gray_pil, cx_orig, cy_orig, patch_size=PATCH_SIZE):
    """Extract a patch at (cx_orig, cy_orig) in original image coordinates."""
    w, h = img_gray_pil.size
    half = patch_size // 2
    left  = max(0, cx_orig - half)
    top   = max(0, cy_orig - half)
    right = min(w, cx_orig + half)
    bot   = min(h, cy_orig + half)
    patch = img_gray_pil.crop((left, top, right, bot))
    patch = patch.resize((patch_size, patch_size), Image.BILINEAR)
    # Convert grayscale → RGB (FineNet expects 3-channel)
    patch_rgb = patch.convert('RGB')
    arr = np.array(patch_rgb, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)  # (3, H, W)


def run_finenet_batch(model, patches, device, batch_size=64):
    """Run FineNet on a list of (3,224,224) numpy patches. Returns P(minutiae) for each."""
    if not patches:
        return np.array([])
    scores = []
    for i in range(0, len(patches), batch_size):
        batch = np.stack(patches[i:i+batch_size])  # (B, 3, 224, 224)
        t = torch.tensor(batch).to(device)
        with torch.no_grad():
            out = model(t)  # (B, 2), softmax
        scores.extend(out[:, 1].cpu().numpy())  # class 1 = minutiae
    return np.array(scores)


BORDER_CELLS = 2  # exclude this many output cells from each image border


def detect_minutiae(mnt_s_np, seg_np, scale_x, scale_y, threshold=0.45):
    """Detect minutiae: threshold mnt_s_np with border exclusion.
    Returns list of (x_orig, y_orig, score) in original image coordinates.
    """
    # Mask out image borders (padding artifacts)
    h, w = mnt_s_np.shape
    work = mnt_s_np.copy()
    work[:BORDER_CELLS, :] = 0
    work[-BORDER_CELLS:, :] = 0
    work[:, :BORDER_CELLS] = 0
    work[:, -BORDER_CELLS:] = 0

    candidates = []
    rows, cols = np.where(work > threshold)
    for r, c in zip(rows, cols):
        cx_scaled = (c + 0.5) * COARSENET_STRIDE
        cy_scaled = (r + 0.5) * COARSENET_STRIDE
        cx_orig = int(round(cx_scaled / scale_x))
        cy_orig = int(round(cy_scaled / scale_y))
        score = float(mnt_s_np[r, c])
        candidates.append((cx_orig, cy_orig, score))
    return candidates


def match_against_annotations(detected, annotations, tolerance_factor=1.5):
    """Match detected minutiae against annotation bounding boxes.

    A detection is a True Positive if its center falls inside any annotation box
    (expanded by tolerance_factor on each side).

    Returns (tp, fp, fn, matched_det_indices, matched_ann_indices).
    """
    matched_det = set()
    matched_ann = set()

    for ann_idx, ann in enumerate(annotations):
        sa = ann.get('shape_attributes', {})
        if sa.get('name') != 'rect':
            continue
        ax, ay = sa['x'], sa['y']
        aw, ah = sa['width'], sa['height']
        # Expand bounding box
        margin_x = aw * (tolerance_factor - 1) / 2
        margin_y = ah * (tolerance_factor - 1) / 2
        x1 = ax - margin_x
        y1 = ay - margin_y
        x2 = ax + aw + margin_x
        y2 = ay + ah + margin_y

        for det_idx, (cx, cy, _score) in enumerate(detected):
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                matched_det.add(det_idx)
                matched_ann.add(ann_idx)
                break  # one detection matches one annotation

    tp = len(matched_ann)
    fp = len(detected) - len(matched_det)
    fn = len(annotations) - tp
    return tp, fp, fn, matched_det, matched_ann


def process_image(img_path, json_path, coarse_model, fine_model, device,
                  threshold=0.45, output_dir=None):
    """Full pipeline for one image. Returns metrics dict."""
    print(f"\n--- {os.path.basename(img_path)} ---")

    # Load image
    orig_img = Image.open(img_path).convert('L')  # grayscale
    orig_w, orig_h = orig_img.size
    print(f"  Original size: {orig_w}×{orig_h}")

    # Load annotations
    with open(json_path) as fp:
        ann_data = json.load(fp)
    annotations = [r for r in ann_data.get('regions', [])
                   if r.get('shape_attributes', {}).get('name') == 'rect']
    print(f"  Annotations: {len(annotations)}")

    # Scale image for CoarseNet
    scaled_img, scale_x, scale_y = scale_image(orig_img, TARGET_HEIGHT)
    scaled_w, scaled_h = scaled_img.size
    print(f"  Scaled size: {scaled_w}×{scaled_h} (scale_x={scale_x:.3f}, scale_y={scale_y:.3f})")

    # CoarseNet inference
    mnt_s_np, seg_np = coarsenet_inference(coarse_model, scaled_img, device)
    print(f"  mnt_s range: [{mnt_s_np.min():.3f}, {mnt_s_np.max():.3f}]")
    print(f"  seg  range: [{seg_np.min():.3f}, {seg_np.max():.3f}]")

    # Initial candidates from CoarseNet
    candidates = detect_minutiae(mnt_s_np, seg_np, scale_x, scale_y, threshold=threshold)
    print(f"  CoarseNet candidates (thr={threshold}): {len(candidates)}")

    # FineNet refinement
    if fine_model is not None and len(candidates) > 0:
        patches = [extract_finenet_patch(orig_img, cx, cy) for cx, cy, _ in candidates]
        fine_scores = run_finenet_batch(fine_model, patches, device)
        # Keep only candidates that FineNet classifies as minutiae (score > 0.5)
        candidates_refined = [(cx, cy, s) for (cx, cy, _), s in zip(candidates, fine_scores) if s > 0.5]
        print(f"  After FineNet (score>0.5): {len(candidates_refined)}")
    else:
        candidates_refined = candidates

    # Evaluate without FineNet
    tp0, fp0, fn0, _, _ = match_against_annotations(candidates, annotations)
    # Evaluate with FineNet
    tp1, fp1, fn1, _, _ = match_against_annotations(candidates_refined, annotations)

    def prf(tp, fp, fn):
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    prec0, rec0, f10 = prf(tp0, fp0, fn0)
    prec1, rec1, f11 = prf(tp1, fp1, fn1)

    print(f"  CoarseNet only  — TP={tp0}, FP={fp0}, FN={fn0} | P={prec0:.2f} R={rec0:.2f} F1={f10:.2f}")
    print(f"  CoarseNet+Fine  — TP={tp1}, FP={fp1}, FN={fn1} | P={prec1:.2f} R={rec1:.2f} F1={f11:.2f}")

    # Save visualization if output_dir specified
    if output_dir:
        save_visualization(orig_img, annotations, candidates, candidates_refined,
                           img_path, output_dir)

    return {
        'file': os.path.basename(img_path),
        'n_annotations': len(annotations),
        'n_candidates_coarse': len(candidates),
        'n_candidates_fine': len(candidates_refined),
        'tp0': tp0, 'fp0': fp0, 'fn0': fn0,
        'tp1': tp1, 'fp1': fp1, 'fn1': fn1,
        'prec0': prec0, 'rec0': rec0, 'f10': f10,
        'prec1': prec1, 'rec1': rec1, 'f11': f11,
    }


def save_visualization(orig_img, annotations, candidates_coarse, candidates_fine,
                       img_path, output_dir):
    """Save an annotated image showing detections vs ground truth."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))

    # Downsample for display
    display_scale = min(1.0, 1200 / max(orig_img.size))
    dw = int(orig_img.size[0] * display_scale)
    dh = int(orig_img.size[1] * display_scale)
    disp_img = orig_img.resize((dw, dh), Image.BILINEAR)

    ax.imshow(np.array(disp_img), cmap='gray', aspect='equal')

    # Draw annotation boxes (green)
    for ann in annotations:
        sa = ann['shape_attributes']
        rx = sa['x'] * display_scale
        ry = sa['y'] * display_scale
        rw = sa['width'] * display_scale
        rh = sa['height'] * display_scale
        rect = mpatches.Rectangle((rx, ry), rw, rh,
                                   linewidth=1, edgecolor='lime', facecolor='none')
        ax.add_patch(rect)

    # Draw CoarseNet candidates (red ×)
    for cx, cy, score in candidates_coarse:
        ax.plot(cx * display_scale, cy * display_scale, 'rx', markersize=4, markeredgewidth=1)

    # Draw FineNet-confirmed candidates (blue o)
    for cx, cy, score in candidates_fine:
        ax.plot(cx * display_scale, cy * display_scale, 'b+', markersize=5, markeredgewidth=1.5)

    ax.set_title(f"{os.path.basename(img_path)}\n"
                 f"Green=GT, Red×=CoarseNet({len(candidates_coarse)}), Blue+=FineNet({len(candidates_fine)})")
    ax.axis('off')
    plt.tight_layout()

    out_name = os.path.splitext(os.path.basename(img_path))[0] + '_result.jpg'
    plt.savefig(os.path.join(output_dir, out_name), dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  Saved visualization → {os.path.join(output_dir, out_name)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threshold', type=float, default=0.45)
    parser.add_argument('--max_images', type=int, default=0, help='0=all')
    parser.add_argument('--output_dir', type=str, default='results/')
    parser.add_argument('--no_finenet', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    device = torch.device('cpu' if args.cpu else ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")

    coarse_model, fine_model = load_models(device)
    if args.no_finenet:
        fine_model = None

    # Collect image/json pairs
    pairs = []
    for fname in sorted(os.listdir(IMAGE_DIR)):
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            continue
        json_path = os.path.join(IMAGE_DIR, fname + '.json')
        if not os.path.exists(json_path):
            continue
        pairs.append((os.path.join(IMAGE_DIR, fname), json_path))

    if args.max_images > 0:
        pairs = pairs[:args.max_images]

    print(f"\nProcessing {len(pairs)} images...")

    all_results = []
    for img_path, json_path in pairs:
        try:
            result = process_image(img_path, json_path, coarse_model, fine_model,
                                   device, threshold=args.threshold,
                                   output_dir=args.output_dir)
            all_results.append(result)
        except Exception as e:
            print(f"ERROR on {img_path}: {e}")
            import traceback; traceback.print_exc()

    # Summary
    if all_results:
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        tot_ann  = sum(r['n_annotations'] for r in all_results)
        tot_tp0  = sum(r['tp0'] for r in all_results)
        tot_fp0  = sum(r['fp0'] for r in all_results)
        tot_fn0  = sum(r['fn0'] for r in all_results)
        tot_tp1  = sum(r['tp1'] for r in all_results)
        tot_fp1  = sum(r['fp1'] for r in all_results)
        tot_fn1  = sum(r['fn1'] for r in all_results)

        def prf(tp, fp, fn):
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1   = 2*prec*rec / (prec+rec) if (prec+rec) > 0 else 0.0
            return prec, rec, f1

        p0, r0, f0 = prf(tot_tp0, tot_fp0, tot_fn0)
        p1, r1, f1 = prf(tot_tp1, tot_fp1, tot_fn1)

        print(f"Total annotations: {tot_ann}")
        print(f"CoarseNet only  — TP={tot_tp0}, FP={tot_fp0}, FN={tot_fn0} | "
              f"Precision={p0:.3f}, Recall={r0:.3f}, F1={f0:.3f}")
        print(f"CoarseNet+Fine  — TP={tot_tp1}, FP={tot_fp1}, FN={tot_fn1} | "
              f"Precision={p1:.3f}, Recall={r1:.3f}, F1={f1:.3f}")


if __name__ == '__main__':
    main()
