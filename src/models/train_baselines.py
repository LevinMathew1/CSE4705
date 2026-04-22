"""
Train and save Logistic Regression, Random Forest, and XGBoost classifiers.
Run after preprocess.py has created the parquet splits.

Models:
  1. Logistic Regression  — linear baseline (tabular)
  2. Random Forest        — ensemble baseline (tabular)
  3. XGBoost              — best tabular (tabular + TF-IDF/SVD text)
"""

import time
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "data" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from features.build_features import build_tabular, build_xgb_features

LABEL_NAMES = ["Low Vol", "High Vol"]


def load_splits():
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val   = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test  = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    return train, val, test


def naive_volatility_baseline(test: pd.DataFrame, threshold: float = 0.012):
    """Predict High Vol tomorrow if today's |return| > threshold."""
    print("\n=== 0. Naive Heuristic Baseline ===")
    pred = (test["wti_return"].abs() > threshold).astype(int).values
    true = test["label"].values
    print(classification_report(true, pred, target_names=LABEL_NAMES))
    acc = (pred == true).mean()
    print(f"Accuracy: {acc:.4f}")
    return pred, acc


def train_logreg(X_train, y_train, X_val, y_val):
    print("\n=== 1. Logistic Regression ===")
    t0 = time.time()
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42, C=1.0)
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    val_preds = model.predict(X_val)
    print(classification_report(y_val, val_preds, target_names=LABEL_NAMES))
    print(f"Training time: {train_time:.2f}s")
    joblib.dump(model, ARTIFACTS_DIR / "logreg.joblib")
    return model, train_time


def train_random_forest(X_train, y_train, X_val, y_val):
    print("\n=== 2. Random Forest ===")
    t0 = time.time()
    model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1, max_depth=12
    )
    model.fit(X_train, y_train)
    train_time = time.time() - t0

    val_preds = model.predict(X_val)
    print(classification_report(y_val, val_preds, target_names=LABEL_NAMES))
    print(f"Training time: {train_time:.2f}s")
    joblib.dump(model, ARTIFACTS_DIR / "random_forest.joblib")
    return model, train_time


def train_xgboost(X_train, y_train, X_val, y_val):
    print("\n=== 3. XGBoost ===")
    t0 = time.time()
    model = XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        objective="binary:logistic", eval_metric="logloss",
        early_stopping_rounds=30, random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)
    train_time = time.time() - t0

    val_preds = model.predict(X_val)
    print(classification_report(y_val, val_preds, target_names=LABEL_NAMES))
    print(f"Training time: {train_time:.2f}s")
    joblib.dump(model, ARTIFACTS_DIR / "xgboost.joblib")
    return model, train_time


def run():
    train, val, test = load_splits()

    naive_volatility_baseline(test)

    X_tr_tab, X_v_tab, X_te_tab, y_train, y_val, y_test = build_tabular(train, val, test)
    X_tr_xgb, X_v_xgb, X_te_xgb, _, _, _ = build_xgb_features(train, val, test)

    _, lr_time  = train_logreg(X_tr_tab, y_train, X_v_tab, y_val)
    _, rf_time  = train_random_forest(X_tr_tab, y_train, X_v_tab, y_val)
    _, xgb_time = train_xgboost(X_tr_xgb, y_train, X_v_xgb, y_val)

    np.save(ARTIFACTS_DIR / "X_test_tab.npy", X_te_tab)
    np.save(ARTIFACTS_DIR / "X_test_xgb.npy", X_te_xgb)
    np.save(ARTIFACTS_DIR / "y_test.npy",     y_test)

    times = {"LogReg": lr_time, "RandomForest": rf_time, "XGBoost": xgb_time}
    joblib.dump(times, ARTIFACTS_DIR / "baseline_train_times.joblib")
    print("\nTrain times:", {k: f"{v:.1f}s" for k, v in times.items()})


if __name__ == "__main__":
    run()
