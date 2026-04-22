# CSE 4705 Final Project — Handoff Document
**Last updated:** 2026-04-19 (session resume)
**Dataset:** [Global Oil Prices & Geopolitical Events (Kaggle)](https://www.kaggle.com/datasets/kavyadhyani/global-oil-prices-and-geopolitical-events/data)

---

## Project Goal
Predict **next-day WTI volatility** (High / Low) using historical price features, technical indicators, and geopolitical event metadata. Compare 4 models from simple → complex to analyze the accuracy-vs-efficiency tradeoff.

> **Note:** Task shifted from 3-class price direction (Up/Stable/Down) to binary volatility classification — direction is near-random (efficient markets); volatility clusters and is more predictable.

---

## Status Overview

| Phase | Status | Notes |
|-------|--------|-------|
| Project structure setup | ✅ Done | All `src/` and `notebooks/` files created |
| Download Kaggle dataset | ✅ Done | Both CSVs in `data/raw/` |
| Preprocessing pipeline | ✅ Done | `data/processed/train/val/test.parquet` |
| Feature engineering | ✅ Done | 56 tabular + 32 TF-IDF/SVD = 88 XGB features |
| EDA figures | ✅ Done | `eda_oil_price_events.png`, `eda_class_distribution.png` |
| Logistic Regression | ✅ Done | 54.04% acc, 0.5519 ROC-AUC |
| Random Forest | ✅ Done | 50.41% acc, 0.5206 ROC-AUC |
| XGBoost | ✅ Done | 51.40% acc, 0.5249 ROC-AUC |
| LSTM (3 seeds) | ✅ Done | 55.81% acc, 0.5719 ROC-AUC |
| DistilBERT | ❌ Dropped | Only 35/4047 rows have real event text — fine-tuning impractical |
| Evaluation figures | ✅ Done | All 7 figures generated in `figures/` |
| Report writing | ⏳ **Pending** | Last remaining task |

---

## Key Design Changes from Original Plan

1. **Binary classification** (|WTI return| > 1.2% = High Volatility) — threshold gives ~52/48 class balance
2. **4 models**: LogReg, Random Forest, XGBoost, LSTM (DistilBERT dropped — insufficient event text)
3. **Event text**: dataset has only 35 rows with real text out of 4047 — TF-IDF/SVD used as auxiliary XGB features only
4. **WTI price used** (not Brent) for target; both included as features

---

## Results Summary

| Model | Accuracy | Bal. Acc | Macro-F1 | ROC-AUC | Train(s) | Infer(ms) |
|-------|----------|----------|----------|---------|---------|-----------|
| LogReg | 0.5404 | 0.5329 | 0.5138 | 0.5519 | 0.0 | 0.001 |
| Random Forest | 0.5041 | 0.5056 | 0.5038 | 0.5206 | 0.3 | 0.062 |
| XGBoost | 0.5140 | 0.5155 | 0.5137 | 0.5249 | 0.1 | 0.002 |
| LSTM | 0.5581 | 0.5584 | 0.5581 | 0.5719 | 18.5 | 0.040 |

Key insight: LSTM best overall (captures temporal autocorrelation in volatility). LogReg surprisingly competitive — strong baseline due to well-engineered lag features. XGBoost underperforms LogReg despite higher complexity (TF-IDF adds noise).

---

## File Map

```
final-project-4705/
├── data/
│   ├── raw/
│   │   ├── oil_geopolitics_dataset_2010_2026.csv
│   │   └── geopolitical_events_timeline.csv
│   ├── processed/
│   │   ├── train.parquet  (2832 rows, 2010–2020)
│   │   ├── val.parquet    (607 rows, 2020–2022)
│   │   └── test.parquet   (608 rows, 2022–2026)
│   └── artifacts/
│       ├── logreg.joblib, random_forest.joblib, xgboost.joblib
│       ├── lstm_seed{42,7,123}.pt + lstm_results.json
│       ├── scaler.joblib, ohe.joblib, tfidf_svd.joblib
│       ├── X_test_tab.npy, X_test_xgb.npy, y_test.npy
│       └── baseline_train_times.joblib
├── figures/
│   ├── eda_oil_price_events.png       ← WTI time series + event markers
│   ├── eda_class_distribution.png     ← binary label balance
│   ├── confusion_matrices.png         ← 2×2 grid all 4 models
│   ├── roc_curves.png                 ← binary ROC, all models
│   ├── pr_curves.png                  ← precision-recall curves
│   ├── complexity_scatter.png         ← accuracy vs training time
│   ├── perclass_f1.png                ← per-class F1 grouped bar
│   ├── training_curves_lstm.png       ← loss + val_acc for 3 seeds
│   ├── xgb_feature_importance.png     ← top 20 features (real names)
│   └── results_table.csv              ← machine-readable results
├── notebooks/
│   ├── 01_eda.ipynb               ← NOTE: column names stale; run generate_eda.py instead
│   ├── 02_baseline_models.ipynb
│   ├── 03_deep_models.ipynb
│   └── 04_results_visualization.ipynb
├── src/
│   ├── data/preprocess.py
│   ├── features/build_features.py
│   ├── models/train_baselines.py
│   ├── models/train_deep.py
│   └── evaluation/evaluate.py
├── requirements.txt
└── HANDOFF.md
```

---

## Report Structure (~9 pages)

1. Abstract
2. Introduction (volatility prediction as proxy for risk; geopolitical event impact)
3. Dataset Overview (schema, EDA, class distribution, event sparsity)
4. Problem Statement (binary volatility classification, no-leakage protocol)
5. Methodology (preprocessing, feature engineering, each of 4 models)
6. Results (quantitative table + case studies: COVID Apr 2020, Russia-Ukraine Feb 2022)
7. Performance Evaluation (complexity-accuracy scatter, feature importance, LSTM training curves)
8. Possible Improvements (ensemble, more event data, DistilBERT with enriched text)
9. Conclusion
10. References

---

## Blockers / Open Questions

- [ ] **Report** — the only remaining deliverable
- [ ] `01_eda.ipynb` uses stale column names (`oil_price`, `event_category`) — notebook is broken; all EDA figures already generated via script

---

## Contact / References

- Example report 1: `CSE_4705_Final_Report_Example1.pdf` (RL pathfinding, A* vs DQN vs PPO)
- Example report 2: `CSE_4705_Final_Project_Example2.pdf` (NLP sentiment, CNN/BiLSTM/LogReg/RF on IMDB)
