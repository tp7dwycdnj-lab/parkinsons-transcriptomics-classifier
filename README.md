# Blood-Based Transcriptomic Biomarker Discovery in Parkinson's Disease

## Overview
This project builds a reproducible, leakage-free machine learning pipeline to classify Idiopathic Parkinson's Disease (IPD) vs. Healthy Controls using whole-blood microarray gene expression data from the GENEPARK consortium (**NCBI GEO: GSE99039**).

## Objectives
1. **Quality Control & Confounder Analysis:** Evaluate batch effects, age, and sex covariates across 558 whole-blood samples.
2. **Leakage-Free Predictive Modeling:** Benchmark L1-regularized Logistic Regression, Random Forest, and XGBoost using Stratified K-Fold Cross-Validation.
3. **Generalization Testing:** Evaluate model transferability onto an independent Genetic PD cohort ($n=41$).
4. **Biological Interpretability:** Identify top predictive blood biomarkers via **SHAP** and map them to biological pathways using **GSEApy**.

## Repository Structure
- `data/` — Local storage for downloaded GEO Series Matrix files (ignored by Git).
- `notebooks/` — Step-by-step Jupyter notebooks for EDA, modeling, and SHAP interpretation.
- `src/` — Modular Python preprocessing and evaluation utilities.
- `figures/` — Publication-ready ROC curves, PCA plots, and SHAP summary figures.

## Setup
```bash
conda env create -f environment.yml
conda activate pd-biomarker-ml
```
