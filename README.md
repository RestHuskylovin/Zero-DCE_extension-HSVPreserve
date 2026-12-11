# Zero-DCE++ Extension: HSV Color Preservation

This project is based on Zero-DCE++ (CVPR 2020) for low-light image enhancement. We propose a training-free HSV color preservation strategy to alleviate the color shift caused by the Gray-World assumption in the L_col loss.

## Environment Setup

    pip install -r requirements.txt

Dependencies: torch, torchvision, opencv-python, numpy, Pillow

## Pre-trained Weights
Download the official `Epoch99.pth` from the Zero-DCE++ repository and place it in the `snapshots/` directory.

- Official repo: https://github.com/Li-Chongyi/Zero-DCE
- Note: The weight file is not included in this repository due to file size limitations.

## Testing
    python lowlight_test.py

- Input images: `test_images/`
- Zero-DCE++ baseline output: `results/`
- HSV-preserved output: `results_hsv/`

## HSV Color Preservation

The core idea of our method is simple: after Zero-DCE++ enhances the image (brightness via V channel), we replace the H/S channels with those from the original low-light input to restore the original color distribution.
    
    python hsv_preserve.py

This introduces **zero additional parameters** and **negligible computational overhead**.
## Evaluation

    python eval_color_std.py

Evaluates color preservation by measuring H/S distance between enhanced outputs and original inputs in HSV space (lower is better).

| Method | H-distance (Mean) | H-distance (Std) | S-distance (Mean) | S-distance (Std) |
|--------|-------------------|------------------|-------------------|------------------|
| Zero-DCE++ (baseline) | **13.4390** | **0.4920** | **23.6122** | **0.9543** |
| Zero-DCE++ + HSVPreserve | 11.3350 | 0.2159 | 9.9275 | 0.3777 |

## Visual Comparison

| Original | Zero-DCE++ Baseline | HSV Preserved |
|----------|---------------------|---------------|
| <img width="512" height="512" alt="1021_3_" src="https://github.com/user-attachments/assets/31d3423a-376d-45e5-8f72-ccd7ab2f434c" />| <img width="504" height="504" alt="1021_3_" src="https://github.com/user-attachments/assets/a9d3580c-bd08-44bc-b03e-0388e4e33a8b" />| <img width="504" height="504" alt="1021_3_" src="https://github.com/user-attachments/assets/267f62a0-42c0-4042-8987-dead510e1841" />|

## Notes

- PreDenoiser (BM3D) was tested but abandoned due to severe blurring. Reported as a negative result in the final report.
- HSVPreserve assumes the original low-light image contains accurate color information. Under extreme lighting conditions where the original color itself is biased, this assumption may not hold.
