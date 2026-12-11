"""
eval_color.py
Evaluate color preservation: compare H/S distance between enhanced images and original.
Fixed: uint8 conversion for correct HSV range, proper cropping for all resolutions.
Usage: python3 eval_color.py
"""

import os
import numpy as np
import cv2
import glob

ORIGINAL_DIR = 'data/test_data/real'
BASELINE_DIR = 'data/result_Zero_DCE++/real'
HSV_DIR = 'data/result_Zero_DCE++/hsv_preserve'
SCALE_FACTOR = 12


def load_and_crop(orig_path, enh_path):
    """加载原图和增强图，原图按 scale_factor 裁剪到增强图尺寸"""
    orig = cv2.imread(orig_path)
    enh = cv2.imread(enh_path)

    if orig is None or enh is None:
        raise FileNotFoundError(f"Cannot read: {orig_path} or {enh_path}")

    h = (orig.shape[0] // SCALE_FACTOR) * SCALE_FACTOR
    w = (orig.shape[1] // SCALE_FACTOR) * SCALE_FACTOR
    orig_cropped = orig[0:h, 0:w, :]

    return orig_cropped, enh


def hsv_hs_distance(img1, img2):
    """计算两张图在 H/S 通道上的平均绝对差异（uint8 确保 H 范围 0~179）"""
    if img1.dtype != np.uint8:
        img1 = (img1 * 255).astype(np.uint8)
    if img2.dtype != np.uint8:
        img2 = (img2 * 255).astype(np.uint8)

    hsv1 = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
    hsv2 = cv2.cvtColor(img2, cv2.COLOR_BGR2HSV)

    h_diff = np.minimum(
        np.abs(hsv1[:, :, 0].astype(np.int32) - hsv2[:, :, 0].astype(np.int32)),
        179 - np.abs(hsv1[:, :, 0].astype(np.int32) - hsv2[:, :, 0].astype(np.int32))
    )
    s_diff = np.abs(hsv1[:, :, 1].astype(np.int32) - hsv2[:, :, 1].astype(np.int32))

    return float(np.mean(h_diff)), float(np.mean(s_diff))


def main():
    original_list = sorted(glob.glob(os.path.join(ORIGINAL_DIR, '*')))

    print(f"{'Image':<20} {'Base H_diff':>12} {'HSV H_diff':>12} {'Base S_diff':>12} {'HSV S_diff':>12}")
    print("-" * 65)

    baseline_h, baseline_s = [], []
    hsv_h, hsv_s = [], []

    for orig_path in original_list:
        name = os.path.basename(orig_path)
        base_path = os.path.join(BASELINE_DIR, name)
        hsv_path = os.path.join(HSV_DIR, name)

        if not os.path.exists(base_path) or not os.path.exists(hsv_path):
            print(f"{name:<20} SKIP (missing)")
            continue

        orig_crop, base_img = load_and_crop(orig_path, base_path)
        _, hsv_img = load_and_crop(orig_path, hsv_path)

        h, w = orig_crop.shape[:2]
        base_img = base_img[:h, :w, :]
        hsv_img = hsv_img[:h, :w, :]

        bh, bs = hsv_hs_distance(orig_crop, base_img)
        hh, hs = hsv_hs_distance(orig_crop, hsv_img)

        baseline_h.append(bh)
        baseline_s.append(bs)
        hsv_h.append(hh)
        hsv_s.append(hs)

        print(f"{name:<20} {bh:>12.4f} {hh:>12.4f} {bs:>12.4f} {hs:>12.4f}")

    print("-" * 65)
    if baseline_h:
        print(
            f"{'AVERAGE':<20} {np.mean(baseline_h):>12.4f} {np.mean(hsv_h):>12.4f} {np.mean(baseline_s):>12.4f} {np.mean(hsv_s):>12.4f}")
        print(
            f"{'STD':<20} {np.std(baseline_h):>12.4f} {np.std(hsv_h):>12.4f} {np.std(baseline_s):>12.4f} {np.std(hsv_s):>12.4f}")
    else:
        print("No valid images found!")


if __name__ == '__main__':
    main()