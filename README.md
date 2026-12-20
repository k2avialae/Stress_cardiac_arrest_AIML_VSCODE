# Stress-Induced Cardiac Arrest & Heart Failure: Unbiased Multi-Cohort AI/ML Pipeline

**Author:** Krishna Joshi (Reg. No.: `25PG00049`)  
**Program:** M.Sc. Biotechnology and Bioinformatics  
**Notebook:** `Bulk_rna_seq_hear.ipynb` (Single Unified Jupyter Notebook)

## Project Overview
This repository implements an **unbiased, whole-transcriptome, human-first AI/ML pipeline** investigating transcriptomic remodeling across failing human myocardium, post-cardiac arrest peripheral blood, and chronic-stress mouse cardiac single nuclei. Every analysis uses 100% real public NCBI GEO datasets, deterministic seeds (`random_state=42`), leak-free cross-validation pipelines, and core syllabus algorithms (PCA with Eigenvalues, K-Means, t-SNE, UMAP, Linear Regression, Logistic Regression, Random Forest, Decision Tree, K-NN, and PyTorch ANN).

---

## Verified Datasets (NCBI GEO)

| Cohort | GEO Accession | Tissue & Assay | Clean Sample Size | Features Used | Target / Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Cohort 1** | `GSE116250` | Human Left Ventricle (Bulk RNA-seq RPKM) | `64` hearts (`14 NF`, `37 DCM`, `13 ICM`) | `18,227` expressed genes -> `10` fold-isolated PCs | 3-Class myocardial diagnosis & stress-axis regression |
| **Cohort 2** | `GSE29540` | Human Peripheral Blood (2-Color Microarray, `GPL13218`) | `140` dye-swap slides -> `35` unique patients (`21 Good CPC 1-2`, `14 Poor CPC 3-5`) | `13,538` genes -> `5`/`10` fold-isolated PCs | Continuous CPC (`1-5`) regression, dye-swap leakage audit & binary prognosis |
| **Cohort 3** | `GSE263648` | Mouse Left Ventricle (10x snRNA-seq) | `8` mice (`97,553` QC nuclei -> balanced `12,000` subsample, `1,500`/mouse) | `2,000` HVGs -> `20` fold-isolated PCs | Cardiac lineage clustering, donor-leakage audit & high-n ANN scaling test |

---

## Key Verified Results

### 1. Data-Hygiene & Leakage Audits (`StratifiedGroupKFold`)
* **`GSE116250` Sentinel Cleaning:** Detected and removed `656` corrupted sentinel values (`>= 1e8`) prior to `log2(RPKM + 1)` normalization.
* **`GSE29540` Dye-Swap Audit:** Verified `log2`-ratio scale (`-6.53` to `8.23`) and Cy3-vs-Cy5 replicate alignment (`r = +0.9594`). Splitting `140` slides naively via `StratifiedKFold` inflated L2 Logistic Regression from **`0.798` -> `0.884` Val ROC-AUC** (`+0.086` leakage inflation).
* **`GSE263648` Single-Cell Donor Audit:** Splitting `12,000` nuclei naively via `StratifiedKFold` inflated L2 Logistic Regression from **`0.536` -> `0.583` Val ROC-AUC** (`+0.046` mouse donor leakage) compared to mouse-grouped `StratifiedGroupKFold` (`n_splits=4`, 1 unseen Control + 1 unseen Stress mouse per fold).

### 2. Unsupervised Discovery & Linear Regression
* **`GSE116250`:** PC1 (`16.73%`, eigenvalue `3098.07`) and K-Means (`k=3`) isolate Non-Failing (`NF`) hearts from overlapping `DCM`/`ICM` cohorts. Linear regression of 6 candidate stress-axis genes (`NR3C1`, `FKBP5`, `SGK1`, `ADRB1`, `ADRB2`, `CAMK2D`) -> `NPPB` yields `Test R^2 = -0.064`, confirming hand-picked linear subsets underfit myocardial remodeling.
* **`GSE29540`:** PC1 (`37.77%`, eigenvalue `5263.63`) and K-Means (`k=2`, `Silhouette = 0.311`) reflect systemic resuscitation noise. Leak-free Linear Regression (`5` whole-blood PCs -> continuous CPC `1-5`) beats the mean baseline (`5-Fold OOF RMSE = 1.385` vs. `1.442`, `OOF R^2 = 0.076`, Pearson `r = +0.343`, `p = 0.0436`).
* **`GSE263648`:** K-Means sweep (`k=4..10`) peaks at `k=10` (`Silhouette = 0.543`, `k=8 Silhouette = 0.513`), resolving all 6 canonical cardiac lineages (`Tnnt2`/`Myh6`, `Col1a1`/`Dcn`, `Pecam1`, `Pdgfrb`, `Msln`, `Ptprc`) across t-SNE and UMAP with balanced Control/Stress representation.

### 3. Supervised Scaling Across Sample Sizes (`n = 35` -> `n = 12,000`)

| Cohort | Best Validation Model | Key Verified CV Metrics | PyTorch ANN Behavior |
| :--- | :--- | :--- | :--- |
| **`GSE116250` (`n=64`, 3-Class)** | **Logistic Regression (L2)** | `Val Acc = 0.797` \| `Macro-F1 = 0.770` \| `96.9%` Healthy vs. Failing | `Val Acc = 0.624` (`Overfit Gap = +0.297` on small n) |
| **`GSE29540` (`n=35`, Binary)** | **PyTorch ANN** (AUC) / **LogReg** (Acc) | ANN `Val AUC = 0.757` (`Acc 0.686`) \| LogReg `Val Acc = 0.714` (`AUC 0.690`, `Gap 0.150`) | Nonlinear ranking leads unbiased blood PCs |
| **`GSE263648` (`n=12,000`, Binary)** | **PyTorch ANN** (AUC) / **RF** (Acc) | ANN `Val AUC = 0.647` (`Acc 0.591`) \| RF `Val Acc = 0.606` (`AUC 0.642`) \| LogReg `AUC 0.536` | **#1 ROC-AUC**; Overfit Gap collapses ~5x (`+0.297` -> `+0.061`) |

---

## Conceptual Deep Learning Extensions (CNNs & Transformers)
* **1D-CNNs:** Scan continuous clinical ECG waveforms to detect stress-induced QT prolongation and silent arrhythmias.
* **2D-CNNs:** Quantify myocardial fibrosis spatially from cardiac MRI or histopathology slides.
* **Transformers (`scGPT` / `Geneformer`):** Capture long-range gene-gene attention across large-scale single-nucleus atlases.

---

## Repository Structure

    Bulk_rna_seq_hear.ipynb              # Complete 3-cohort analysis notebook
    requirements.txt                     # Exact Python package versions
    .gitignore                           # Excludes local .venv/ and raw GEO data/
    results/
        gse116250_model_summary.csv
        gse29540_model_summary.csv
        gse263648_model_summary.csv
        master_3cohort_summary.csv
        figures/                         # 300-DPI publication figures (00_ to 17_)

## Reproduction Steps

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Open `Bulk_rna_seq_hear.ipynb` in VS Code or Jupyter and run cells sequentially; all NCBI GEO datasets are fetched automatically over HTTPS into `data/raw/`.
