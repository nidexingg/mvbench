# -*- coding: utf-8 -*-
"""
main.py
Machine Vision Paper Experimental Code: Comparison of Edge Detection Using
Sobel, Prewitt, and Canny Operators Across Multiple Images
Runtime environment: Any CPU environment, no GPU required
Dependencies: opencv-python, numpy, matplotlib, pandas
"""

import os
import glob
import time
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

SRC_FOLDER = "src"          # Folder containing all input images
OUTPUT_DIR = "output"       # Folder where results are saved
NOISE_SIGMA = 15            # Standard deviation of Gaussian noise added for robustness testing


def load_image_gray(image_path):
    """
    Load an image and convert it to grayscale.
    Edge case handling:
    1) If the image file does not exist, raise a clear error;
    2) If the image is already single-channel grayscale, skip conversion;
    3) If image has an unexpected channel count, raise an explicit error.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file does not exist: {image_path}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to read image file: {image_path}, format may be unsupported.")

    if len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif len(img.shape) == 2:
        gray = img
    else:
        raise ValueError(f"Unsupported image channel format: {img.shape}")

    return gray


def apply_sobel(gray_img):
    """
    Apply the Sobel operator for edge detection.
    Uses 3x3 kernels with center-weighted rows/columns, giving it a mild
    smoothing effect compared to Prewitt.
    """
    grad_x = cv2.Sobel(gray_img, cv2.CV_64F, dx=1, dy=0, ksize=3)
    grad_y = cv2.Sobel(gray_img, cv2.CV_64F, dx=0, dy=1, ksize=3)
    magnitude = cv2.magnitude(grad_x, grad_y)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude.astype(np.uint8)


def apply_prewitt(gray_img):
    """
    Apply the Prewitt operator for edge detection.

    Core principle:
    Unlike Sobel, Prewitt uses uniform weights (no center emphasis) in its
    3x3 kernels, resulting in less noise suppression but slightly faster
    computation due to simpler kernel values. OpenCV has no built-in Prewitt
    function, so the kernels are applied manually via cv2.filter2D.
    """
    kernel_x = np.array([[-1, 0, 1],
                          [-1, 0, 1],
                          [-1, 0, 1]], dtype=np.float32)
    kernel_y = np.array([[-1, -1, -1],
                          [0, 0, 0],
                          [1, 1, 1]], dtype=np.float32)

    grad_x = cv2.filter2D(gray_img.astype(np.float32), -1, kernel_x)
    grad_y = cv2.filter2D(gray_img.astype(np.float32), -1, kernel_y)
    magnitude = cv2.magnitude(grad_x, grad_y)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude.astype(np.uint8)


def apply_canny(gray_img, low_threshold=50, high_threshold=150):
    """
    Apply the Canny operator for edge detection.
    Internally performs Gaussian smoothing, gradient computation,
    non-maximum suppression, double thresholding, and hysteresis edge tracking.
    """
    blurred = cv2.GaussianBlur(gray_img, (5, 5), sigmaX=1.4)
    edges = cv2.Canny(blurred, threshold1=low_threshold, threshold2=high_threshold)
    return edges


def add_gaussian_noise(gray_img, mean=0, sigma=NOISE_SIGMA):
    """Add Gaussian noise to the image to test noise robustness of each operator."""
    noise = np.random.normal(mean, sigma, gray_img.shape).astype(np.float32)
    noisy_img = gray_img.astype(np.float32) + noise
    noisy_img = np.clip(noisy_img, 0, 255).astype(np.uint8)
    return noisy_img


def edge_density(edge_img):
    """
    Compute the proportion of pixels classified as edges.
    Used as a quantitative proxy for how 'noisy' or 'clean' an edge map is —
    an operator producing far more edge pixels under noise than under clean
    conditions is demonstrating poor noise robustness.
    """
    return np.count_nonzero(edge_img) / edge_img.size


def process_single_image(image_path):
    """
    Run all three operators (Sobel, Prewitt, Canny) on a single image,
    under both clean and noisy conditions, and record quantitative metrics.
    Returns a list of dict rows (one row per operator) and the raw images
    needed for the qualitative visual comparison figure.
    """
    gray = load_image_gray(image_path)
    noisy = add_gaussian_noise(gray)

    operators = {
        "Sobel": apply_sobel,
        "Prewitt": apply_prewitt,
        "Canny": apply_canny
    }

    rows = []
    edge_maps = {}

    for op_name, op_func in operators.items():
        t0 = time.time()
        clean_edge = op_func(gray)
        time_clean = time.time() - t0

        t0 = time.time()
        noisy_edge = op_func(noisy)
        time_noisy = time.time() - t0

        rows.append({
            "image": os.path.basename(image_path),
            "operator": op_name,
            "density_clean": edge_density(clean_edge),
            "density_noisy": edge_density(noisy_edge),
            "time_clean_sec": time_clean,
            "time_noisy_sec": time_noisy
        })
        edge_maps[op_name] = (clean_edge, noisy_edge)

    return rows, gray, noisy, edge_maps


def visualize_single_image_grid(image_name, gray, noisy, edge_maps, save_path):
    """
    Produce the qualitative side-by-side comparison figure for one image:
    original, noisy, and Sobel/Prewitt/Canny results under both conditions.
    """
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))

    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title("Original (Clean)")
    axes[1, 0].imshow(noisy, cmap='gray')
    axes[1, 0].set_title("Noisy Input")

    for col, op_name in enumerate(["Sobel", "Prewitt", "Canny"], start=1):
        clean_edge, noisy_edge = edge_maps[op_name]
        axes[0, col].imshow(clean_edge, cmap='gray')
        axes[0, col].set_title(f"{op_name} (Clean)")
        axes[1, col].imshow(noisy_edge, cmap='gray')
        axes[1, col].set_title(f"{op_name} (Noisy)")

    for ax in axes.flat:
        ax.axis('off')

    fig.suptitle(f"Edge Detection Comparison: {image_name}", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved qualitative comparison for {image_name} -> {save_path}")


def visualize_quantitative_comparison(df, save_path):
    """
    Produce the quantitative comparison figure across all images and all
    three operators, covering three factors:
    1) Edge density under clean conditions (how much detail is detected)
    2) Edge density under noisy conditions (how much is falsely detected)
    3) Average processing time (computational cost)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    pivot_clean = df.pivot(index="image", columns="operator", values="density_clean")
    pivot_noisy = df.pivot(index="image", columns="operator", values="density_noisy")
    pivot_time = df.groupby("operator")["time_clean_sec"].mean()

    pivot_clean.plot(kind="bar", ax=axes[0])
    axes[0].set_title("Edge Density per Image (Clean)")
    axes[0].set_ylabel("Fraction of Edge Pixels")
    axes[0].set_xlabel("Image")
    axes[0].tick_params(axis='x', rotation=30)
    axes[0].legend(title="Operator")

    pivot_noisy.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Edge Density per Image (Noisy)")
    axes[1].set_ylabel("Fraction of Edge Pixels")
    axes[1].set_xlabel("Image")
    axes[1].tick_params(axis='x', rotation=30)
    axes[1].legend(title="Operator")

    pivot_time.plot(kind="bar", ax=axes[2], color=["#4C72B0", "#DD8452", "#55A868"])
    axes[2].set_title("Average Processing Time (Clean)")
    axes[2].set_ylabel("Seconds")
    axes[2].set_xlabel("Operator")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Saved quantitative comparison figure -> {save_path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    image_paths = sorted(
        glob.glob(os.path.join(SRC_FOLDER, "*.png")) +
        glob.glob(os.path.join(SRC_FOLDER, "*.jpg")) +
        glob.glob(os.path.join(SRC_FOLDER, "*.jpeg"))
    )

    if not image_paths:
        raise FileNotFoundError(
            f"No images found in '{SRC_FOLDER}' folder. "
            f"Please place .png/.jpg/.jpeg files there before running."
        )

    print("=" * 60)
    print(f"Found {len(image_paths)} image(s) in '{SRC_FOLDER}': "
          f"{[os.path.basename(p) for p in image_paths]}")

    all_rows = []
    for idx, path in enumerate(image_paths, start=1):
        print("=" * 60)
        print(f"Processing image {idx}/{len(image_paths)}: {os.path.basename(path)}")

        rows, gray, noisy, edge_maps = process_single_image(path)
        all_rows.extend(rows)

        grid_save_path = os.path.join(
            OUTPUT_DIR, f"qualitative_{os.path.splitext(os.path.basename(path))[0]}.png"
        )
        visualize_single_image_grid(os.path.basename(path), gray, noisy, edge_maps, grid_save_path)

    df = pd.DataFrame(all_rows)
    csv_path = os.path.join(OUTPUT_DIR, "edge_operator_comparison.csv")
    df.to_csv(csv_path, index=False)
    print("=" * 60)
    print(f"Saved raw metrics table -> {csv_path}")
    print(df.to_string(index=False))

    quant_save_path = os.path.join(OUTPUT_DIR, "operator_comparison_analysis.png")
    visualize_quantitative_comparison(df, quant_save_path)

    print("=" * 60)
    print("All images processed. Insert the qualitative per-image figures and the")
    print("quantitative comparison figure into the experiment chapter of the paper.")


if __name__ == "__main__":
    main()