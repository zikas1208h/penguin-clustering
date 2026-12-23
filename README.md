# Clustering Antarctic Penguin Species (Raw Survey Edition)

An end-to-end unsupervised machine learning project on the **real, messy 17-column Palmer Station LTER field survey dataset (`data/penguins_raw.csv`)**, built around **Project Idea #3 (Clustering Antarctic Penguin Species)** with strict **zero label leakage**, **12 clustering models**, an **enhanced interactive web GUI (`app.py`)**, and a **complete 36-page PDF report (`Penguin_Clustering_Project_Report.pdf`)**.

## Folder Structure

```text
penguin-clustering/
├── data/
│   ├── penguins_raw.csv                  # Primary raw, messy Palmer survey dataset (344 × 17)
│   └── penguins.csv                      # Original simplified dataset (344 × 7, kept for reference)
├── figures/                              # 7 saved 200-DPI plots (EDA, k-sweep, dendrogram, 3×3 PCA, silhouette, post-hoc)
├── models/
│   └── penguin_clustering_bundle.joblib  # 40.1 KB bundle: scaler, 2D PCA, 4 aligned models, cat pipeline, sample CSV
├── penguin_clustering.ipynb              # Executed 10-step master Jupyter Notebook (12 models + GridSearchCV)
├── notebooks/                            # 6 standalone, Colab-ready presentation notebooks split by member
├── app.py                                # Bonus B2: Web GUI backend & browser explorer (http://127.0.0.1:8501/)
├── desktop_app.py                        # Bonus B2: Native Windows Desktop App (Tkinter + Matplotlib, no browser)
├── Launch_Penguin_GUI.bat                # Double-click Windows launcher for desktop_app.py
├── Penguin_Clustering_Project_Report.pdf # Full project report, results, Q&A & verbatim annotated code
├── Team_Roles_and_Study_Guide.pdf        # 5-page team roles, exact notebook cell map & Q&A
├── My_Guide_Bonus_Models_and_GUI.pdf     # 16-page personal guide for Bonus B1 models & GUI
├── requirements.txt                      # Minimal Python dependencies
├── .gitignore
└── README.md
```

## Course Requirements Coverage (30 Core + 5 Bonus)

| Requirement | Implementation |
|---|---|
| **Zero-Leakage Unsupervised Design** | `Species` is isolated into `y_species` in Step 1 and unlocked only in Step 8 for post-hoc external validation (`ARI`, `NMI`, Hungarian accuracy). |
| **Messy Raw Dataset & Cleaning (Tasks 2–3)** | Drops IDs (`studyName`, `Sample Number`, `Individual ID`), zero-variance constants (`Region`, `Stage`), and sparse free-text `Comments` (`84.30%` missing); parses `Date Egg`; checks duplicates (`0`), tokens, imbalance (explains why supervised SMOTE is omitted), and outliers (`0` IQR/`|Z|>3`, `10/330` `IsolationForest` boundary points retained); compares drop vs. median/KNN imputation, 4 scalers, blood isotopes (`Delta 15 N`, `Delta 13 C`), and categorical encodings (`B1..B4`, `B_unknown`). |
| **`k` Selection & `GridSearchCV` (Task 5)** | Sweeps `k = 2..8` (Elbow, Silhouette, `GMM` BIC/AIC) + 6-NN k-distance knee; runs `GridSearchCV` across **8 estimators (185 candidates total)**: `KMeans`, `AgglomerativeClustering`, `GaussianMixture`, `DBSCAN`, `MeanShift`, `OPTICS`, `AffinityPropagation`, and Bonus `HDBSCAN`. |
| **12 Clustering Models (Task 4 + Bonus B1)** | **8 Core:** K-Means, Hierarchical Ward, GMM (`full`), DBSCAN, Mean Shift, OPTICS, Affinity Propagation, Spectral Clustering (RBF). **4 Bonus B1:** `BisectingKMeans`, `HDBSCAN`, `BayesianGaussianMixture` (DP, `n_init=10`), and `BIRCH` (CF-Tree). |
| **Evaluation Metrics (Task 6)** | Unsupervised: **Silhouette**, **Davies-Bouldin**, **Calinski-Harabasz**, **BIC/AIC**. Post-hoc: **ARI**, **NMI**, **Hungarian-aligned accuracy**, confusion matrix. |
| **Enhanced Interactive GUI (Bonus B2)** | `app.py` offers a live **Model Switcher** (`GMM`, `BayesianGMM`, `K-Means`, `BisectingKMeans`), **Feature Mode Toggle** (Pure Morphology vs. Morphology + Island & Sex), `Island`/`Sex` dropdowns, 3 presets, interactive 2D PCA map, and **Batch CSV Upload + Download** (supports both clean & raw Palmer column names + 10-row sample CSV loader). |
| **PDF Documentation** | `Penguin_Clustering_Project_Report.pdf` documents the full methodology, verified tables, all 7 embedded figures, 8 defense Q&A cards, and verbatim annotated code. |

## How to Run

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Open / re-run the Jupyter notebook
jupyter notebook penguin_clustering.ipynb

# 3a. Launch the native Windows Desktop App (no browser!) — or double-click Launch_Penguin_GUI.bat
python desktop_app.py

# 3b. Or launch the browser-based web GUI (http://127.0.0.1:8501/)
python app.py
```

## Run on Google Colab

No local setup or dataset upload is required:

1. Open [Google Colab](https://colab.research.google.com/).
2. Go to **File → Upload notebook** and upload `penguin_clustering.ipynb`.
3. Click **Runtime → Run all**.

When `data/penguins_raw.csv` is not found locally, Step 1 automatically downloads the official 344 × 17 Palmer Station LTER CSV from GitHub, prints runtime versions (`Python`, `scikit-learn`, `pandas`), creates `figures/` and `models/`, runs all 10 steps cleanly, and prints a one-line optional snippet in Step 9 if you want to download `models/penguin_clustering_bundle.joblib`.

## Member Presentation Notebooks (`notebooks/`)

Each notebook is **100% standalone & Google Colab–ready** (auto-loads `../data/penguins_raw.csv` locally or downloads from GitHub on Colab):

| Notebook | Presenter | Scope |
|---|---|---|
| `notebooks/01_Mazen_Radwan_Cleaning_EDA_Preprocessing.ipynb` | **Mazen Radwan** | Steps 1–3: Raw loading, zero-leakage isolation, cleaning, duplicates/outliers, Figs `01`–`02`, scaling & imputation ablations |
| `notebooks/02_Tuning_K_Selection_and_GridSearchCV.ipynb` | *Member 2 (To Be Assigned)* | Steps 4–5: `k=2..8` sweep, Elbow, Silhouette vs. GMM BIC, 6-NN knee (Fig `03`), `GridSearchCV` (7 core estimators, 165 candidates) |
| `notebooks/03_Karim_Elgawady_Fixed_K_Models.ipynb` | **Karim Elgawady** | Step 6A: K-Means, Hierarchical Ward + Dendrogram (Fig `04`), GMM (`full`), Spectral (RBF), isotope/categorical ablations, 2×2 PCA |
| `notebooks/04_Abdelrahman_Rizk_Auto_K_Density_Models.ipynb` | **Abdelrahman Rizk** | Step 6B: DBSCAN, OPTICS, Mean Shift (`bw` sweep), Affinity Propagation (`pref` sweep + exemplars), 2×2 PCA w/ noise |
| `notebooks/05_Saied_Ahmed_PCA_Profiling_PostHoc_Validation.ipynb` | **Saied Ahmed** | Steps 7, 8 & 10: PCA loadings, 2×4 PCA grid (Fig `05`), Silhouette diagram (Fig `06`), physical profiles, post-hoc validation & confusion matrix (Fig `07`), winner justification |
| `notebooks/06_Bonus_Models_and_GUI_Bundle_Export.ipynb` | *Bonus B1 & B2 (Your Part)* | `BisectingKMeans`, `HDBSCAN`, `BayesianGMM` (DP pruning chart), `BIRCH`, post-hoc check & GUI bundle export (`.joblib`) |

## Verified Results Summary

### 1. 12-Model Benchmark (`Feature Set A`, 4 Physical Measurements, `n = 342`)

| Tier | Model | Clusters | Noise | Silhouette | Davies-Bouldin | Post-Hoc ARI | Post-Hoc NMI | Aligned Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bonus B1 | **`BIRCH` (`k=3, threshold=0.5`)** | 3 | 0 | 0.4477 | 0.9171 | **0.9839** | **0.9725** | **99.42%** |
| Core | **GMM (`full, k=3`, BIC-tuned)** *(GUI Winner)* | 3 | 0 | 0.4545 | 0.8956 | **0.9603** | **0.9349** | **98.54%** |
| Bonus B1 | **`BayesianGMM` (DP prior, `k_max=5, n_init=10`)** | 3 | 0 | 0.4545 | 0.8956 | **0.9603** | **0.9349** | **98.54%** |
| Core | Affinity Propagation (`d=0.7, p=-120`) | 3 | 0 | 0.4612 | 0.8780 | 0.9224 | 0.8891 | 97.08% |
| Core | Hierarchical Ward (`k=3`) | 3 | 0 | 0.4541 | 0.8465 | 0.9159 | 0.9007 | 96.78% |
| Core | Spectral Clustering (`k=3`, RBF) | 3 | 0 | 0.4632 | 0.7822 | 0.8117 | 0.7996 | 92.11% |
| Core | K-Means (`k=3`, tuned) | 3 | 0 | 0.4472 | 0.9436 | 0.7928 | 0.7855 | 91.52% |
| Bonus B1 | `BisectingKMeans` (`k=3`) | 3 | 0 | 0.4472 | 0.9436 | 0.7928 | 0.7855 | 91.52% |
| Core | OPTICS (`ms=8, xi=0.12`) | 2 | 1 | 0.5336 | 0.7105 | 0.6572 | 0.7627 | 80.12% |
| Core | Mean Shift (`bw=2.25`) | 2 | 0 | 0.5315 | 0.7141 | 0.6551 | 0.7671 | 80.12% |
| Bonus B1 | `HDBSCAN` (`mcs=10, ms=5`) | 2 | 2 | 0.5341 | 0.7076 | 0.6527 | 0.7524 | 79.82% |
| Core | DBSCAN (`eps=0.65, ms=8`) | 2 | 28 | 0.5581 | 0.6693 | 0.6153 | 0.6385 | 75.44% |

### 2. Scaling & Raw Blood-Isotope Highlights
- **Scaling Proof (`406.1×` std gap):** Unscaled K-Means drops to `ARI = 0.3191` (`57.89%` aligned); `StandardScaler` raises it to `ARI = 0.7928` (`91.52%` aligned).
- **Blood Isotopes (`Delta 15 N`, `Delta 13 C` from `penguins_raw.csv`, `n = 342`):** Adding KNN-imputed isotopes lifts **K-Means** from `91.52%` → **`97.66%`** (`ARI = 0.9369`) and lifts **GMM (`full`)** from `98.54%` → **`99.71%`** (`ARI = 0.9919`, only 1 penguin out of 342 misaligned!).
- **Categoricals:** Adding `sex` (`Set B1`) competes with species separation at `k=3` (`GMM ARI = 0.5059`); adding `island` (`Set B2`) lifts K-Means to `ARI = 0.9076` (`96.49%`).

## GitHub Teamwork Setup (Task 1)

```powershell
# Rename folder cleanly (remove trailing Arabic character)
Rename-Item "penguin-clusteringز" "penguin-clustering"
cd penguin-clustering

git config user.name "Your Name"
git config user.email "your.email@example.com"
git commit -m "Complete raw-data penguin clustering project with 12 models, GUI, and PDF report"
git remote add origin https://github.com/<org-or-user>/penguin-clustering.git
git push -u origin main
```

Split teammate contributions across separate branches & Pull Requests into `main` to earn Task 1's 3 points.
