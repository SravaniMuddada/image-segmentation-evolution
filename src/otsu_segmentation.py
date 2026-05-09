"""
otsu_segmentation.py
--------------------
Image segmentation using Otsu's Global Thresholding.
Converted from MATLAB to Python.

MATLAB -> Python equivalents:
  imread()       -> cv2.imread()
  rgb2gray()     -> cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)
  graythresh()   -> threshold_otsu() / cv2.THRESH_OTSU
  im2bw()        -> cv2.threshold() binary output
  imhist()       -> plt.hist() on flattened pixel array
  regionprops()  -> skimage.measure.regionprops()
  bwlabel()      -> skimage.measure.label()

Usage:
  python src/otsu_segmentation.py                      # runs on demo image
  python src/otsu_segmentation.py --image your.jpg     # runs on your image
"""

import argparse
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import measure
from skimage.filters import threshold_otsu


# ── Demo image generator ─────────────────────────────────────────────────────

def create_demo_image():
    """Synthetic grayscale image with circular and rectangular objects."""
    np.random.seed(42)
    img = np.zeros((300, 400), dtype=np.uint8)
    img += np.random.randint(20, 60, img.shape, dtype=np.uint8)
    cv2.circle(img, (100, 100), 60, 200, -1)
    cv2.circle(img, (280,  80), 40, 220, -1)
    cv2.circle(img, (320, 220), 55, 190, -1)
    cv2.circle(img, ( 80, 230), 35, 210, -1)
    cv2.rectangle(img, (160, 150), (250, 250), 205, -1)
    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


# ── Manual Otsu (from scratch) ───────────────────────────────────────────────

def otsu_manual(gray_image):
    """
    Computes Otsu threshold without any library — shows the algorithm internals.
    Maximises inter-class variance between background and foreground.
    """
    hist, _ = np.histogram(gray_image.flatten(), bins=256, range=(0, 256))
    prob = hist / hist.sum()

    best_thresh, best_variance = 0, 0.0
    for t in range(1, 256):
        w0 = prob[:t].sum()
        w1 = prob[t:].sum()
        if w0 == 0 or w1 == 0:
            continue
        mu0 = np.dot(prob[:t], np.arange(t)) / w0
        mu1 = np.dot(prob[t:], np.arange(t, 256)) / w1
        inter_variance = w0 * w1 * (mu0 - mu1) ** 2
        if inter_variance > best_variance:
            best_variance = inter_variance
            best_thresh = t

    binary = (gray_image > best_thresh).astype(np.uint8) * 255
    return best_thresh, binary


# ── Post-processing ──────────────────────────────────────────────────────────

def clean_binary(binary):
    """Morphological open + close to remove noise and fill small holes."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    return cleaned


# ── Region analysis ──────────────────────────────────────────────────────────

def get_regions(binary):
    """Label connected components and return region properties."""
    labeled = measure.label(binary > 0)
    return measure.regionprops(labeled), labeled


# ── Visualisation ────────────────────────────────────────────────────────────

def visualise(gray, binary_cv2, binary_manual, cleaned, props, otsu_val, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle(
        "Otsu Global Thresholding — Python Implementation\n"
        "(MATLAB graythresh → Python OpenCV / scikit-image)",
        fontsize=13, fontweight='bold'
    )

    axes[0, 0].imshow(gray, cmap='gray')
    axes[0, 0].set_title('Original (grayscale)\nMATLAB: imread + rgb2gray')
    axes[0, 0].axis('off')

    axes[0, 1].hist(gray.flatten(), bins=256, range=(0, 256),
                    color='steelblue', alpha=0.7, edgecolor='none')
    axes[0, 1].axvline(otsu_val, color='red', linewidth=2,
                       label=f'Otsu threshold = {otsu_val:.0f}')
    axes[0, 1].set_title('Pixel histogram\nMATLAB: imhist(gray)')
    axes[0, 1].set_xlabel('Pixel intensity (0–255)')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].legend()

    axes[0, 2].imshow(binary_cv2, cmap='gray')
    axes[0, 2].set_title(f'Otsu binary (OpenCV)\nthreshold = {otsu_val:.0f}')
    axes[0, 2].axis('off')

    axes[1, 0].imshow(binary_manual, cmap='gray')
    axes[1, 0].set_title('Otsu binary (manual implementation)\nShows algorithm internals')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(cleaned, cmap='gray')
    axes[1, 1].set_title('After morphological cleanup\nMATLAB: bwareaopen + imfill')
    axes[1, 1].axis('off')

    colors = [(255,80,80),(80,200,80),(80,120,255),(255,200,50),(200,80,255)]
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for i, region in enumerate(props):
        c = colors[i % len(colors)]
        r1, c1, r2, c2 = region.bbox
        cv2.rectangle(overlay, (c1, r1), (c2, r2), c, 2)
        cy, cx = int(region.centroid[0]), int(region.centroid[1])
        cv2.putText(overlay, str(i+1), (cx-6, cy+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    axes[1, 2].imshow(overlay)
    axes[1, 2].set_title(f'Detected regions: {len(props)}\nMATLAB: regionprops + bwlabel')
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved → {out_path}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Otsu global thresholding")
    parser.add_argument('--image', type=str, default=None,
                        help='Path to input image (default: use demo image)')
    parser.add_argument('--out', type=str, default='results/otsu_result.png',
                        help='Output plot path')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Load image
    if args.image and os.path.exists(args.image):
        bgr  = cv2.imread(args.image)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        print(f"Loaded: {args.image}")
    else:
        gray = create_demo_image()
        print("Using synthetic demo image (pass --image path to use your own).")

    # Otsu thresholding
    otsu_val, binary_cv2   = cv2.threshold(gray, 0, 255,
                                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    manual_thresh, binary_manual = otsu_manual(gray)

    print(f"Otsu threshold (OpenCV):       {otsu_val:.0f} / 255")
    print(f"Otsu threshold (scikit-image): {threshold_otsu(gray):.1f} / 255")
    print(f"Otsu threshold (manual):       {manual_thresh} / 255")
    print(f"MATLAB graythresh equivalent:  {otsu_val/255:.4f}")

    # Post-process and analyse
    cleaned       = clean_binary(binary_cv2)
    props, labeled = get_regions(cleaned)
    props = [p for p in props if p.area > 300]

    print(f"\nDetected {len(props)} regions:")
    for i, r in enumerate(props):
        print(f"  Region {i+1}: area={r.area} px²  "
              f"centroid=({r.centroid[1]:.0f}, {r.centroid[0]:.0f})")

    visualise(gray, binary_cv2, binary_manual, cleaned, props, otsu_val, args.out)


if __name__ == '__main__':
    main()
