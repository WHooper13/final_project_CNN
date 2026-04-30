# Final Project: Digit Detection and Recognition (CNN)

Two-stage pipeline: **proposals** (MSER, or sliding windows on the image, or a hybrid) then an **11-class CNN** (0–9 + background) trained on SVHN.
Checkpoints are from-scratch training only (no off-the-shelf pretrained detector / classifier as the shipped solution).

## Environment

- Python 3.10+ recommended (3.13 works with the pinned stack below).
- CPU is supported; GPU optional.

Install dependencies from the project root (`final_project/`):

```bash
pip install -r requirements.txt
```

## How to run (single entry point)

From the `final_project/` directory (same folder as this README):

```bash
python run.py
```

This will:

1. Download SVHN into `data/` (first run only).
2. Train models if `weights/*.pt` are missing (CPU: expect ~25–45 minutes total).
3. Download curated test images into `test_images/`.
4. Write `graded_images/1.png` … `graded_images/5.png`.
5. Save evaluation figures under `figures/`.

## Optional flags

```bash
python run.py --skip-train          # use existing weights only
python run.py --quick               # smaller subsets / fewer epochs for smoke tests
```

## Project layout

| Path | Purpose |
|------|---------|
| `run.py` | Grader entry point |
| `src/` | Library code (data, models, train, detect, pipeline, eval) |
| `data/` | Downloaded SVHN (gitignored) |
| `weights/` | Saved checkpoints |
| `test_images/` | Curated CC test images |
| `graded_images/` | Output images `1.png`–`5.png` |
| `figures/` | Evaluation plots and tables |

All code uses **relative paths** only.
