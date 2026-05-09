"""
nonuniform_analysis.py
----------------------
Demonstrates WHY Otsu's global thresholding fails on non-uniform illumination
and shows adaptive thresholding as an initial fix.

Run:
  python src/nonuniform_analysis.py
  python src/nonuniform_analysis.py --image your.jpg --out results/nonuniform.png
"""

import argparse
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from skimage import measure


# ── Non-uniform demo image ────────────────────────────────────────────────────

def create_nonuniform_image():
    """
    Synthetic image with:
      - Strong radial vignette (bright centre, dark corners)
      - Hard diagonal illumination gradient (left bright → right dark)
      - 10 identical objects placed across all lighting zones
    All objects have the SAME true intensity — Otsu will miss the dark-zone ones.
    """
    H, W = 400, 600
    img  = np.zeros((H, W), dtype=np.float32)

    cx, cy = W // 2, H // 2
    Y, X   = np.ogrid[:H, :W]
    vignette    = 1 - 0.72 * ((X - cx)**2 / cx**2 + (Y - cy)**2 / cy**2)
    vignette    = np.clip(vignette, 0.28, 1.0)
    gradient    = np.linspace(1.0, 0.35, W)
    illumination = vignette * gradient[np.newaxis, :]

    objects = [
        (80,  60,  45), (200, 80,  38), (420, 55,  42),
        (530, 90,  35), (100, 220, 40), (300, 200, 50),
        (480, 210, 38), (150, 330, 35), (370, 340, 45),
        (540, 320, 40),
    ]

    object_mask = np.zeros((H, W), dtype=np.float32)
    for (ox, oy, r) in objects:
        cv2.circle(object_mask, (ox, oy), r, 1.0, -1)

    img = np.where(object_mask > 0, illumination * 180, illumination * 55)
    np.random.seed(7)
    noise = np.random.normal(0, 6, img.shape)
    img   = np.clip(img + noise, 0, 255).astype(np.uint8)

    return img, objects


# ── Segmentation methods ──────────────────────────────────────────────────────

def apply_otsu(gray):
    thresh, binary = cv2.threshold(gray, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh, binary


def apply_adaptive(gray):
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=51,
        C=-8
    )


def clean_and_count(binary, min_area=500):
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary,  cv2.MORPH_OPEN,  kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    labeled = measure.label(cleaned > 0)
    props   = [p for p in measure.regionprops(labeled) if p.area > min_area]
    return cleaned, props


# ── Visualisation ─────────────────────────────────────────────────────────────

def visualise(gray, objects, otsu_val, otsu_clean, otsu_count,
              adaptive_clean, adaptive_count, out_path):

    H, W = gray.shape
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(
        "Otsu FAILS on non-uniform illumination — Why it happens & what to do next",
        fontsize=13, fontweight='bold'
    )

    # 1. Original with true object outlines
    axes[0,0].imshow(gray, cmap='gray', vmin=0, vmax=255)
    for (ox, oy, r) in objects:
        circ = plt.Circle((ox, oy), r+4, color='lime',
                           fill=False, linewidth=1.5, linestyle='--')
        axes[0,0].add_patch(circ)
    axes[0,0].set_title('Original — dashed circles = true objects\n'
                         '(10 identical objects, uneven lighting)', fontsize=10)
    axes[0,0].axis('off')

    # 2. Histogram — no clear bimodal peak
    axes[0,1].hist(gray.flatten(), bins=256, range=(0,256),
                   color='steelblue', alpha=0.6, edgecolor='none')
    axes[0,1].axvline(otsu_val, color='red', lw=2.5,
                      label=f'Otsu threshold = {otsu_val:.0f}')
    axes[0,1].axvspan(otsu_val-25, otsu_val+25, alpha=0.15,
                      color='red', label='Ambiguous zone')
    axes[0,1].set_title('Pixel histogram\nNo clear bimodal separation — Otsu assumption breaks!',
                         fontsize=10)
    axes[0,1].set_xlabel('Pixel intensity')
    axes[0,1].set_ylabel('Count')
    axes[0,1].legend(fontsize=8)

    # 3. Otsu result — mark missed objects
    axes[0,2].imshow(otsu_clean, cmap='gray')
    axes[0,2].set_title(f'Global Otsu  →  {otsu_count} / 10 detected\n'
                         'Red circles = missed objects', fontsize=10, color='firebrick')
    axes[0,2].axis('off')
    for (ox, oy, r) in objects:
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.circle(mask, (ox, oy), r-5, 255, -1)
        if gray[mask>0].mean() <= otsu_val:
            circ = plt.Circle((ox, oy), r+6, color='red', fill=False, linewidth=2)
            axes[0,2].add_patch(circ)
            axes[0,2].annotate('MISSED', (ox, oy), color='red',
                                fontsize=7, ha='center', va='center', fontweight='bold')

    # 4. 3D intensity surface
    ax3d = fig.add_subplot(2, 3, 4, projection='3d')
    step = 12
    Xs   = np.arange(0, W, step)
    Ys   = np.arange(0, H, step)
    Xg, Yg = np.meshgrid(Xs, Ys)
    Zg   = gray[::step, ::step][:Yg.shape[0], :Xg.shape[1]]
    ax3d.plot_surface(Xg, Yg, Zg, cmap='viridis', alpha=0.85, linewidth=0)
    ax3d.set_title('3D intensity surface\nUneven lighting = varying pixel values', fontsize=10)
    ax3d.set_xlabel('X'); ax3d.set_ylabel('Y'); ax3d.set_zlabel('Intensity')
    ax3d.tick_params(labelsize=7)

    # 5. Adaptive result
    axes[1,1].imshow(adaptive_clean, cmap='gray')
    axes[1,1].set_title(f'Adaptive thresholding  →  {adaptive_count} / 10 detected\n'
                         'Local threshold per neighbourhood', fontsize=10, color='darkgreen')
    axes[1,1].axis('off')

    # 6. Overlay comparison
    comp = np.zeros((H, W, 3), dtype=np.uint8)
    comp[:,:,0] = otsu_clean
    comp[:,:,1] = adaptive_clean
    axes[1,2].imshow(comp)
    axes[1,2].set_title('Overlay comparison\nRed=Otsu  Green=Adaptive  Yellow=Both agree',
                         fontsize=10)
    axes[1,2].axis('off')
    axes[1,2].legend(handles=[
        mpatches.Patch(color='red',    label='Otsu only'),
        mpatches.Patch(color='green',  label='Adaptive only'),
        mpatches.Patch(color='yellow', label='Both agree'),
    ], fontsize=8, loc='lower right')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved → {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Show Otsu failure on non-uniform illumination")
    parser.add_argument('--image', type=str, default=None,
                        help='Path to real image (default: use synthetic demo)')
    parser.add_argument('--out', type=str,
                        default='results/nonuniform_analysis.png')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    if args.image and os.path.exists(args.image):
        bgr  = cv2.imread(args.image)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        # For real images we don't have known object positions
        objects = []
        print(f"Loaded: {args.image}")
    else:
        gray, objects = create_nonuniform_image()
        print("Using synthetic non-uniform demo image.")

    # Apply both methods
    otsu_val,  binary_otsu     = apply_otsu(gray)
    binary_adaptive            = apply_adaptive(gray)
    otsu_clean,     otsu_props = clean_and_count(binary_otsu)
    adaptive_clean, adap_props = clean_and_count(binary_adaptive)

    print(f"\nOtsu threshold : {otsu_val:.0f} / 255")
    print(f"Ground truth   : {len(objects)} objects")
    print(f"Otsu detected  : {len(otsu_props)}")
    print(f"Adaptive detect: {len(adap_props)}")

    if objects:
        print("\nPer-object analysis:")
        for i, (ox, oy, r) in enumerate(objects):
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.circle(mask, (ox, oy), r-5, 255, -1)
            mean_val = gray[mask > 0].mean()
            status   = "✓ detected" if mean_val > otsu_val else "✗ MISSED"
            print(f"  Object {i+1:2d} at ({ox:3d},{oy:3d})  "
                  f"mean={mean_val:5.1f}  threshold={otsu_val:.0f}  → {status}")

    visualise(gray, objects, otsu_val, otsu_clean, len(otsu_props),
              adaptive_clean, len(adap_props), args.out)


if __name__ == '__main__':
    main()
