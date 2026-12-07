# Detection of Cataracts from Eye Images Using Machine Learning

An academic Machine Learning project implementing an end-to-end computer vision and **Support Vector Machine (SVM)** classification pipeline to detect cataracts from eye images using handcrafted gradient and texture features (**HOG**, **LBP**, and **GLCM**), accompanied by a compiled IEEE conference research paper.

> **Classifier Constraint:** This project uses **only Support Vector Machine (`sklearn.svm.SVC`)** as its classification algorithm. No other classifiers are implemented or compared.

---

## 1. Project Overview

Cataract is a leading cause of reversible visual impairment and blindness worldwide, characterized by progressive opacification of the eye's crystalline lens. This project builds a reproducible, leakage-free classical Machine Learning pipeline combining OpenCV image preprocessing, handcrafted structural and texture descriptors (HOG, LBP, GLCM), training-only `StandardScaler`, and a tuned RBF-kernel SVM classifier (`SVC`), along with a full IEEE conference paper (`paper/IEEE_Paper.pdf`).

## 2. Dataset Description & Leakage Audit

The dataset resides in `dataset/` (`612` total 8-bit RGB `.png` files):

| Partition | Normal (`0`) | Cataract (`1`) | Total |
|---|---:|---:|---:|
| Raw `dataset/train/` | 246 | 245 | 491 |
| Raw `dataset/test/` | 60 | 61 | 121 |
| **Clean Train (80%)** | **209** | **135** | **344** |
| **Clean Test (20%)** | **53** | **33** | **86** |
| **Total Unique (MD5)** | **262** | **168** | **430** |

**Key Audit Findings:**
- All 612 images are uncorrupted 8-bit RGB `.png` files spanning 391 unique resolutions ($54\times36$ to $6622\times3826$, median $557\times335$) and sizes from $3.9\,\text{KB}$ to $29.0\,\text{MB}$.
- **182 exact MD5 duplicate files** exist across the raw folders, and **64 of 121 raw test images (52.9%)** appear byte-for-byte inside `dataset/train/`.
- `src/data_loader.py` removes exact MD5 duplicates in memory without altering original files, clusters near-duplicates via 64-bit dHash (390 clusters), and constructs a **leakage-free 80/20 split** via `StratifiedGroupKFold(n_splits=5, random_state=42)` with **zero** MD5 or near-duplicate overlap across splits.

## 3. Experimental Pipeline

1. **Preprocessing (`src/preprocessing.py`):** OpenCV load & integrity validation → aspect-aware resize to `128×128` → grayscale conversion → `3×3` Gaussian smoothing → CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`) → normalization to `[0.0, 1.0]`.
2. **Feature Extraction (`src/feature_extraction.py`):**
   - **HOG:** 9 orientations, `16×16` cells, `2×2` blocks, `L2-Hys` (`1,764` features).
   - **LBP:** Multi-scale uniform patterns `(P=8, R=1)` + `(P=16, R=2)` L1-normalized (`28` features).
   - **GLCM:** 64 gray levels, distances `[1, 3, 5]`, angles `[0°, 45°, 90°, 135°]` averaged across angles for `contrast`, `dissimilarity`, `homogeneity`, `energy`, `correlation` (`15` features).
   - **Combined:** Concatenated `1,807`-dimensional vector.
3. **SVM Training (`src/svm_model.py`):** `Pipeline([StandardScaler(), SVC(kernel="rbf", class_weight="balanced", probability=True)])` tuned via 5-fold `StratifiedGroupKFold` `GridSearchCV` over `C ∈ {0.1, 1.0, 10.0, 50.0, 100.0}` and `gamma ∈ {"scale", "auto", 0.01, 0.001, 0.0001}` strictly on training data.

## 4. Actual Experimental Results

### Feature Extraction Comparison (CV on `N=344`; Held-Out Test on `N=86`)

| Feature Set | Dim | Best `(C, gamma)` | CV Acc. | CV ROC-AUC | Test Acc. | Precision | Recall | F1-score | Specificity | Test ROC-AUC |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HOG | 1,764 | `(10.0, scale)` | 0.8460 | 0.9042 | 0.9419 | 0.9667 | 0.8788 | 0.9206 | 0.9811 | 0.9811 |
| LBP | 28 | `(100.0, 0.001)` | 0.7820 | 0.8537 | 0.7791 | 0.6842 | 0.7879 | 0.7324 | 0.7736 | 0.8634 |
| GLCM | 15 | `(50.0, scale)` | 0.7093 | 0.7312 | 0.8140 | 0.7179 | 0.8485 | 0.7778 | 0.7925 | 0.8754 |
| **Combined (Selected)** | **1,807** | **`(10.0, scale)`** | **0.8461** | **0.9109** | **0.9419** | **0.9667** | **0.8788** | **0.9206** | **0.9811** | **0.9800** |

### Final Selected SVM Metrics (`Combined` Features, `N_test = 86`)
- **Confusion Matrix:** `TN = 52`, `FP = 1`, `FN = 4`, `TP = 29`
- **Test Accuracy:** `94.19%` (`81/86`)
- **Precision / Recall / F1-score (Cataract):** `0.9667` / `0.8788` / `0.9206`
- **Specificity (Normal):** `0.9811`
- **Test ROC-AUC / Average Precision:** `0.9800` / `0.9713`
- **Training Time (`GridSearchCV`):** `13.172 s`
- **Test Prediction Time:** `0.0457 s` (`0.53 ms` per feature vector; `~20–34 ms` per raw image end-to-end)

> *Note:* This project is an academic research prototype and is not a clinically validated diagnostic system.

## 5. Project Structure

```text
ml-project-mono/
├── dataset/                         # Original untouched dataset (train/ & test/)
├── models/                          # Saved Joblib pipeline, SVC, scaler, and bundle
├── notebooks/                       # Executed Jupyter notebooks 01 to 05
├── paper/                           # IEEE conference LaTeX source, BibTeX, figures, IEEE_Paper.pdf
├── results/
│   ├── figures/                     # 300 DPI plots
│   ├── metrics/                     # final_metrics.csv, feature_comparison.csv, classification_report.csv, best_hyperparameters.json
│   └── predictions/                 # test_predictions.csv
├── src/                             # Modular Python source code
├── requirements.txt
├── README.md
└── .gitignore
```

## 6. Installation & Execution

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run from the project root:

```bash
# Dataset audit & clean split verification
python -m src.data_loader

# Train and tune RBF-SVM across HOG, LBP, GLCM, and Combined features
python -m src.svm_model

# Evaluate on held-out test set & export metrics, predictions, and 300 DPI plots
python -m src.evaluation

# Single-image or batch prediction
python -m src.prediction --image dataset/test/cataract/image_246.png
python -m src.prediction --input-dir dataset/test/cataract
```

Compile the IEEE LaTeX paper from `paper/`:

```bash
cd paper && tectonic -X compile main.tex
```
