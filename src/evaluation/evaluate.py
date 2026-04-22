"""
Generate all metrics and visualizations for the final report.
Run after train_baselines.py and train_deep.py have completed.

Models evaluated: Logistic Regression, Random Forest, XGBoost, LSTM
"""

import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    balanced_accuracy_score, accuracy_score,
)
import torch
from torch.utils.data import DataLoader

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "data" / "artifacts"
FIGURES_DIR   = Path(__file__).resolve().parents[2] / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from models.train_deep import LSTMClassifier, OilLSTMDataset, SEQ_LEN
from features.build_features import build_tabular

LABEL_NAMES = ["Low Vol", "High Vol"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COLORS = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


# ── Helpers ───────────────────────────────────────────────────────────────────

def metrics_row(name, y_true, y_pred, y_prob, train_time, infer_ms):
    acc  = accuracy_score(y_true, y_pred)
    bal  = balanced_accuracy_score(y_true, y_pred)
    # Binary: y_prob is shape (N,2); use column 1 (High Vol probability)
    roc  = roc_auc_score(y_true, y_prob[:, 1])
    rep  = classification_report(y_true, y_pred, target_names=LABEL_NAMES, output_dict=True)
    return {
        "Model": name,
        "Accuracy": round(acc, 4),
        "Bal. Acc": round(bal, 4),
        "Macro-F1": round(rep["macro avg"]["f1-score"], 4),
        "ROC-AUC":  round(roc, 4),
        "Train(s)": round(train_time, 1),
        "Infer(ms)": round(infer_ms, 3),
        "_y_true": y_true,
        "_y_pred": y_pred,
        "_y_prob": y_prob,
        "_report": rep,
    }


# ── Figure 1: Confusion matrices (2×2 grid) ──────────────────────────────────

def plot_confusion_matrices(rows):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, row in zip(axes.flat, rows):
        cm = confusion_matrix(row["_y_true"], row["_y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
        ax.set_title(row["Model"], fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png")
    plt.close()
    print("Saved: confusion_matrices.png")


# ── Figure 2: ROC curves ──────────────────────────────────────────────────────

def plot_roc_curves(rows):
    # Binary ROC — single plot, all models overlaid
    min_len = min(len(r["_y_true"]) for r in rows)
    fig, ax = plt.subplots(figsize=(7, 5))
    y_true = rows[0]["_y_true"][-min_len:]
    for row, color in zip(rows, COLORS):
        prob_slice = row["_y_prob"][-min_len:, 1]
        fpr, tpr, _ = roc_curve(y_true, prob_slice)
        auc = roc_auc_score(y_true, prob_slice)
        ax.plot(fpr, tpr, color=color, label=f"{row['Model']} (AUC={auc:.3f})", lw=1.8)
    ax.plot([0,1],[0,1],"k--", lw=0.8)
    ax.set_title("ROC Curves — Next-Day Volatility (High vs Low)", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png")
    plt.close()
    print("Saved: roc_curves.png")


# ── Figure 3: Precision-Recall curves ────────────────────────────────────────

def plot_pr_curves(rows):
    # Binary PR — single plot
    min_len = min(len(r["_y_true"]) for r in rows)
    fig, ax = plt.subplots(figsize=(7, 5))
    y_true = rows[0]["_y_true"][-min_len:]
    for row, color in zip(rows, COLORS):
        prec, rec, _ = precision_recall_curve(y_true, row["_y_prob"][-min_len:, 1])
        ax.plot(rec, prec, color=color, label=row["Model"], lw=1.8)
    ax.axhline(y=y_true.mean(), color="k", linestyle="--", lw=0.8, label="Baseline (random)")
    ax.set_title("Precision-Recall Curve — High Volatility Class", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "pr_curves.png")
    plt.close()
    print("Saved: pr_curves.png")


# ── Figure 4: Accuracy vs. Training Time scatter ──────────────────────────────

def plot_complexity_scatter(rows):
    fig, ax = plt.subplots(figsize=(7, 5))
    for row, color in zip(rows, COLORS):
        ax.scatter(row["Train(s)"], row["Accuracy"] * 100, s=250, color=color,
                   zorder=5, edgecolors="black", lw=0.8, label=row["Model"])
        ax.annotate(row["Model"], (row["Train(s)"], row["Accuracy"] * 100),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("Training Time (seconds)", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title("Accuracy vs. Training Time — Model Complexity Tradeoff",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "complexity_scatter.png")
    plt.close()
    print("Saved: complexity_scatter.png")


# ── Figure 5: Per-class F1 grouped bar ───────────────────────────────────────

def plot_perclass_f1(rows):
    x = np.arange(len(LABEL_NAMES))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (row, color) in enumerate(zip(rows, COLORS)):
        f1s = [row["_report"][cls]["f1-score"] for cls in LABEL_NAMES]
        ax.bar(x + i * width, f1s, width, label=row["Model"], color=color, alpha=0.85)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(LABEL_NAMES)
    ax.set_ylabel("F1 Score"); ax.set_ylim(0, 1)
    ax.set_title("Per-Class F1 Score by Model", fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "perclass_f1.png")
    plt.close()
    print("Saved: perclass_f1.png")


# ── Figure 6: LSTM training curves ───────────────────────────────────────────

def plot_training_curves():
    path = ARTIFACTS_DIR / "lstm_results.json"
    if not path.exists():
        return
    with open(path) as f:
        results = json.load(f)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for r in results:
        ax1.plot(r["history"]["train_loss"], label=f"seed={r['seed']}", alpha=0.85)
        ax2.plot(r["history"]["val_acc"],   label=f"seed={r['seed']}", alpha=0.85)
    ax1.set_title("LSTM — Training Loss"); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(fontsize=8)
    ax2.set_title("LSTM — Val Accuracy");  ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.legend(fontsize=8)
    plt.suptitle("LSTM Training Curves (3 seeds)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "training_curves_lstm.png")
    plt.close()
    print("Saved: training_curves_lstm.png")


# ── Figure 7: XGBoost feature importance ─────────────────────────────────────

def plot_feature_importance():
    path = ARTIFACTS_DIR / "xgboost.joblib"
    if not path.exists():
        return
    xgb = joblib.load(path)
    imp = xgb.feature_importances_
    top = np.argsort(imp)[-20:][::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(20), imp[top][::-1], color="#FF9800", alpha=0.85)
    ax.set_yticks(range(20))
    ax.set_yticklabels([f"feat_{i}" for i in top[::-1]], fontsize=8)
    ax.set_xlabel("Gain"); ax.set_title("XGBoost — Top 20 Feature Importances", fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "xgb_feature_importance.png")
    plt.close()
    print("Saved: xgb_feature_importance.png")


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(rows):
    cols = ["Model", "Accuracy", "Bal. Acc", "Macro-F1", "ROC-AUC", "Train(s)", "Infer(ms)"]
    df = pd.DataFrame([{c: r[c] for c in cols} for r in rows])
    print("\n" + "="*70)
    print("FINAL RESULTS TABLE")
    print("="*70)
    print(df.to_string(index=False))
    df.to_csv(FIGURES_DIR / "results_table.csv", index=False)
    print("\nSaved: results_table.csv")


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val_df   = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test_df  = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    X_te_tab = np.load(ARTIFACTS_DIR / "X_test_tab.npy")
    X_te_xgb = np.load(ARTIFACTS_DIR / "X_test_xgb.npy")
    y_test   = np.load(ARTIFACTS_DIR / "y_test.npy")

    train_times = joblib.load(ARTIFACTS_DIR / "baseline_train_times.joblib")

    rows = []

    # 1. Logistic Regression
    lr = joblib.load(ARTIFACTS_DIR / "logreg.joblib")
    t0 = time.time(); lr_prob = lr.predict_proba(X_te_tab); infer = (time.time()-t0)/len(y_test)*1000
    rows.append(metrics_row("LogReg", y_test, lr_prob.argmax(1), lr_prob, train_times["LogReg"], infer))

    # 2. Random Forest
    rf = joblib.load(ARTIFACTS_DIR / "random_forest.joblib")
    t0 = time.time(); rf_prob = rf.predict_proba(X_te_tab); infer = (time.time()-t0)/len(y_test)*1000
    rows.append(metrics_row("Random Forest", y_test, rf_prob.argmax(1), rf_prob, train_times["RandomForest"], infer))

    # 3. XGBoost
    xgb = joblib.load(ARTIFACTS_DIR / "xgboost.joblib")
    t0 = time.time(); xgb_prob = xgb.predict_proba(X_te_xgb); infer = (time.time()-t0)/len(y_test)*1000
    rows.append(metrics_row("XGBoost", y_test, xgb_prob.argmax(1), xgb_prob, train_times["XGBoost"], infer))

    # 4. LSTM (best seed)
    lstm_path = ARTIFACTS_DIR / "lstm_results.json"
    if lstm_path.exists():
        with open(lstm_path) as f:
            lstm_res = json.load(f)
        best = max(lstm_res, key=lambda r: r["best_val_acc"])
        model = LSTMClassifier(input_size=X_te_tab.shape[1]).to(DEVICE)
        model.load_state_dict(torch.load(
            ARTIFACTS_DIR / f"lstm_seed{best['seed']}.pt", map_location=DEVICE, weights_only=True
        ))
        model.eval()
        ds  = OilLSTMDataset(X_te_tab, y_test)
        dl  = DataLoader(ds, batch_size=128, shuffle=False)
        probs_list = []
        t0 = time.time()
        with torch.no_grad():
            for Xb, _ in dl:
                probs_list.append(torch.softmax(model(Xb.to(DEVICE)), dim=1).cpu().numpy())
        infer = (time.time()-t0) / len(ds) * 1000
        lstm_prob = np.vstack(probs_list)
        y_lstm = np.array([ds[i][1].item() for i in range(len(ds))])
        avg_time = np.mean([r["train_time"] for r in lstm_res])
        rows.append(metrics_row("LSTM", y_lstm, lstm_prob.argmax(1), lstm_prob, avg_time, infer))

    # Generate all figures
    plot_confusion_matrices(rows)
    plot_roc_curves(rows)
    plot_pr_curves(rows)
    plot_complexity_scatter(rows)
    plot_perclass_f1(rows)
    plot_training_curves()
    plot_feature_importance()
    print_summary(rows)
    print(f"\nAll figures saved to: {FIGURES_DIR.resolve()}")


if __name__ == "__main__":
    run()
