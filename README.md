# BindingDB Kd Drug–Target Interaction (DTI) Benchmark

Cold-drug affinity benchmarking pipeline built on BindingDB $K_d$ (`data/bindingdb_kd.tab`, 66,435 raw lines; 42,234 cleaned rows: 30,190 train / 3,933 val / 8,111 test, $pK_d = 9.0 - \log_{10}(Y)$ on $Y > 0$).

## Environment & Compatibility Notes
- Conda env: `dti-ml` on WSL2 Ubuntu (CPU execution; `cuda: False`).
- Dependency pins: `setuptools<81` (`80.10.2` for `PyTDC` `pkg_resources`), `numpy==1.26.4`, `pyarrow==25.0.1` (full export in `reports/dti-ml_packages.txt`).
- ESM-2: `facebook/esm2_t6_8M_UR50D` (verify mean-pooling over `last_hidden_state` and explicit `max_length` truncation).

## Key Scripts
- Splits: `master_data_split.py`, `prepare_data.py`
- Models & training: `train_baseline.py`, `deepdta_model.py`, `train_deepdta.py`, `extract_esm.py`, `train_esm_model.py`, `train_multimodal_fixed.py`, `evaluate_model.py`
- Benchmarking & figures: `run_full_benchmark.py`, `run_final_benchmark.py`, `generate_eda_figures.py`, `generate_scatter_fig.py`, `generate_benchmark_fig.py`, `generate_final_figures.py`, `generate_shap.py`

## Artifacts & Caveats
- Figures live in `reports/figures/` and are logged in `reports/logs/artifacts_manifest.txt`.
- Note the duplicate figure numbering in the generated plots (`Figure_2_EDA.png` vs. `Figure_2_SHAP.png`, plus `Figure_4_Benchmark_final.png` and `Figure_5_SHAP.png`)—confirm captions before citing in a manuscript or CV.
