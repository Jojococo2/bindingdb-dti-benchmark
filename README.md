# BindingDB Kd Cold-Drug DTI Prediction Benchmark

A reproducible machine learning benchmarking pipeline for predicting drug–target binding affinity (pKd) on **BindingDB Kd** under strict **cold-drug** splits—built to evaluate out-of-distribution generalization rather than inflating scores on random splits.

## Key Highlights
- **Dataset:** BindingDB Kd (`bindingdb_kd.tab`, 66,435 raw lines → **42,234** cleaned pairs after filtering `Y > 0` and converting via `pKd = 9.0 - log10(Y)`).
- **Cold-Drug Splits:** Train: **30,190** | Val: **3,933** | Test: **8,111**
- **Models Benchmarked:**
  - Random Forest baseline (tabular/descriptor features)
  - **DeepDTA** (1D CNN on drug SMILES + protein sequence; best validation MSE at Epoch 4: `1.3114`)
  - **ESM-2 Multimodal** (`facebook/esm2_t6_8M_UR50D`, cached in `bindingdb_with_esm2.pkl`)
- **Interpretability:** SHAP summary plots explaining feature contributions on cold-drug test predictions.

## Visual Results

### 1. Exploratory Data Analysis
![EDA Distribution](reports/figures/Figure_2_EDA.png)

### 2. Baseline Prediction Scatter
![Baseline Scatter](reports/figures/Figure_3_Baseline_Scatter.png)

### 3. Model Benchmark Comparison
![Final Benchmark](reports/figures/Figure_4_Benchmark_final.png)

### 4. SHAP Feature Attribution
| Benchmark SHAP Summary | Baseline RF SHAP Summary |
| :---: | :---: |
| ![Figure 5 SHAP](reports/figures/Figure_5_SHAP.png) | ![Figure 2 SHAP](reports/figures/Figure_2_SHAP.png) |

## Reproducibility & Environment
Tested on **WSL2 Ubuntu (CPU-only)** inside Conda environment `dti-ml` (full package export in `reports/dti-ml_packages.txt`). Key pins: `setuptools<81` (`80.10.2`), `numpy==1.26.4`, `pyarrow==25.0.1`.

```bash
conda activate dti-ml
python master_data_split.py
python train_deepdta.py
python train_multimodal_fixed.py
python run_final_benchmark.py
python generate_eda_figures.py
python generate_final_figures.py
python generate_shap.py
