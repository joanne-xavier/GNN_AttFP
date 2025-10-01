<h1 align="center">Surfactant Property Prediction & Embedding Visualisation</h1>

<p align="center">
As part of my MSc Thesis titled: Evaluating Shared and Separate Graph Neural Network Architechtures for Surfactant Property Prediction this is a pipeline for training AttentiveFP-style models, generating ensemble predictions/embeddings and visualising chemical space.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.x-red">
  <img alt="Lightning" src="https://img.shields.io/badge/Lightning-2.x-ff69b4">
  <a href="#acknowledgements"><img alt="Based on SurfPro" src="https://img.shields.io/badge/code%20origin-SurfPro-8A2BE2"></a>
</p>

<p align="center">
  <img src="parity_plots_all.png" width="3600" alt="Parity Plot">
</p>

## Features
- Train per-fold and export best weights (`model{fold}.pt`)
- Write test predictions → `test_preds_folds.csv`
- Ensemble aggregation → `df_ensemble_preds.csv`, `filled_table_merged.csv`
- Robust embeddings export → `embeddings.csv`
- PCA → t-SNE / UMAP SVGs + availability/correlation tables
- Evaluation with parity plots and metrics (MAE/RMSE/R²)

## Quickstart

```bash
# 1) Environment (example)
conda create -n gnnattfp python=3.10 -y && conda activate surfpro
conda install -c conda-forge rdkit -y
pip install torch pytorch-lightning torch-geometric umap-learn scikit-learn numpy pandas matplotlib omegaconf

# 2) Configure
# Edit params.yaml (host.workdir, task.name, model, tsne_umap, ...)

# 4) Dataloader + Train 
python src/dataloader.py
python scripts/train_model.py

# 5) Predict + Evaluate Model (+Plot Predictions)
python scripts/predict.py
python scripts/evaluate_model.py
python scripts/plot_predictions.py

# 6) Visualise embeddings
python scripts/tsNE_UMAP.py

# 7) Run SHAP/IG Analysis
python scripts/IG_SHAP_Final.py
```
**Acknowledgements**
This repository adapts components from SurfPro (BigChemistry-RobotLab).
Original project: https://github.com/BigChemistry-RobotLab/SurfPro



