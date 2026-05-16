# Image Segmentation — From Otsu to Modern Techniques

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green?logo=opencv)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

A progressive image segmentation project starting from **Otsu's global thresholding**
(originally implemented in MATLAB, now ported to Python) and evolving toward
modern deep learning methods.

> This project documents the *why* behind each upgrade — not just the code,
> but the failure modes that motivate moving to the next technique.

---

## Results at a glance

### Otsu on a uniform image — works well
![Otsu result](results/otsu_segmentation_result.png)

### Otsu on a non-uniform image — where it fails
![Non-uniform failure](results/otsu_nonuniform_failure.png)

---

## What this project covers

| Script | Technique | Status |
|---|---|---|
| `src/otsu_segmentation.py` | Global Otsu thresholding | ✅ Done |
| `src/nonuniform_analysis.py` | Otsu failure analysis + Adaptive thresholding | ✅ Done |
| `src/grabcut_watershed.py` | GrabCut + Watershed | 🔜 Coming |
| `src/unet_segmentation.py` | U-Net (PyTorch) | 🔜 Coming |
| `src/sam_demo.py` | Segment Anything Model (Meta) | 🔜 Coming |

---

## MATLAB → Python translation

This project was originally written in MATLAB. Here is the full translation reference:

| MATLAB | Python |
|---|---|
| `imread('img.jpg')` | `cv2.imread('img.jpg')` |
| `rgb2gray(img)` | `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` |
| `graythresh(gray)` | `threshold_otsu(gray)` from `skimage.filters` |
| `im2bw(gray, level)` | `cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)` |
| `imhist(gray)` | `plt.hist(gray.flatten(), bins=256)` |
| `bwlabel(bw)` | `skimage.measure.label(binary)` |
| `regionprops(L)` | `skimage.measure.regionprops(labeled)` |
| `bwareaopen(bw, n)` | `cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)` |
| `imfill(bw, 'holes')` | `cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)` |
| `figure; subplot(m,n,p)` | `plt.subplots(m, n)` |
| `imshow(img); title('...')` | `ax.imshow(img); ax.set_title('...')` |

---

## Why Otsu fails on non-uniform images

Otsu's method assumes the histogram has **two clear peaks** — one for background,
one for foreground. It picks the valley between them as the threshold.

When lighting is uneven (shadows, vignetting, gradients), the same object appears
at very different pixel intensities across the image:

```
Object 4  (top-right corner)  mean pixel = 27   vs Otsu threshold = 56  → MISSED
Object 10 (bottom-right)      mean pixel = 23   vs Otsu threshold = 56  → MISSED
Object 2  (centre)            mean pixel = 91   vs Otsu threshold = 56  → detected ✓
```

**One global threshold cannot handle a scene with varying illumination.**
This is the motivation for adaptive thresholding, and ultimately for deep learning
approaches that learn illumination-invariant features.

---

## How to run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/image-segmentation-evolution.git
cd image-segmentation-evolution

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Otsu on the demo image
python src/otsu_segmentation.py

# 4. Run on your own image
python src/otsu_segmentation.py --image path/to/your/image.jpg

# 5. Run the non-uniform failure analysis
python src/nonuniform_analysis.py

# 6. Run on your own image
python src/nonuniform_analysis.py --image path/to/your/image.jpg
```

Results are saved to the `results/` folder.

---

## Project structure

```
image-segmentation-evolution/
├── src/
│   ├── otsu_segmentation.py      # Global Otsu (ported from MATLAB)
│   └── nonuniform_analysis.py    # Failure analysis + adaptive threshold
├── results/                      # Output images (auto-generated)
├── requirements.txt
└── README.md
```

---

## Upgrade roadmap

```
Otsu (done)
  └─▶ Adaptive thresholding (done — see nonuniform_analysis.py)
        └─▶ GrabCut + Watershed   [coming]
              └─▶ U-Net (PyTorch)  [coming]
                    └─▶ SAM — Segment Anything Model  [coming]
```

Each step fixes a specific failure mode of the previous one. The goal is to
build a complete, documented progression that shows *understanding*, not just
code that works.

---

## Tech stack

- Python 3.8+
- OpenCV 4.8+
- NumPy, Matplotlib
- scikit-image
- PyTorch *(coming in U-Net module)*

---

## License

MIT — free to use, fork, and build on.
