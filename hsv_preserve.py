"""
HSVPreserve: Replace enhanced image's H/S channels with original image's H/S.
Usage: python3 hsv_preserve.py
"""

import os
import numpy as np
import cv2
from PIL import Image
import glob

# ============ Config ============
ORIGINAL_DIR = 'data/test_data/real'
ENHANCED_DIR = 'data/result_Zero_DCE++/real'
OUTPUT_DIR = 'data/result_Zero_DCE++/hsv_preserve'
SCALE_FACTOR = 12  # 跟 lowlight_test.py 里一致
# ================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

original_list = sorted(glob.glob(os.path.join(ORIGINAL_DIR, '*')))

for orig_path in original_list:
    name = os.path.basename(orig_path)
    enh_path = os.path.join(ENHANCED_DIR, name)

    if not os.path.exists(enh_path):
        print(f"Skip {name} (no enhanced version)")
        continue

    # 读取原图和增强图
    orig = np.array(Image.open(orig_path)).astype(np.float32) / 255.0
    enh = np.array(Image.open(enh_path)).astype(np.float32) / 255.0

    # 把原图裁到跟增强图一样的尺寸（跟 lowlight_test.py 的裁剪逻辑一致）
    h = (orig.shape[0] // SCALE_FACTOR) * SCALE_FACTOR
    w = (orig.shape[1] // SCALE_FACTOR) * SCALE_FACTOR
    orig = orig[0:h, 0:w, :]

    # 都转到 HSV
    orig_hsv = cv2.cvtColor(orig, cv2.COLOR_RGB2HSV)
    enh_hsv = cv2.cvtColor(enh, cv2.COLOR_RGB2HSV)

    # 替换 H 和 S，保留增强图的 V
    result_hsv = enh_hsv.copy()
    result_hsv[:, :, 0] = orig_hsv[:, :, 0]  # H 用原图的
    result_hsv[:, :, 1] = orig_hsv[:, :, 1]  # S 用原图的
    # V 保持 enh_hsv[:, :, 2]

    # 转回 RGB
    result_rgb = cv2.cvtColor(result_hsv, cv2.COLOR_HSV2RGB)
    result_rgb = np.clip(result_rgb, 0, 1)

    # 保存
    result_uint8 = (result_rgb * 255).astype(np.uint8)
    result_pil = Image.fromarray(result_uint8)
    result_pil.save(os.path.join(OUTPUT_DIR, name))

    print(f"Done: {name}")

print("All images processed. Results saved to", OUTPUT_DIR)