"""
Train LSTM classifier (model 4).
DistilBERT was dropped — only 35 real event text rows out of 4047,
making fine-tuning impractical. LSTM captures temporal price dynamics.
"""

import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from sklearn.metrics import classification_report

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "data" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS  = [42, 7, 123]
SEQ_LEN = 30


class OilLSTMDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int = SEQ_LEN):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.y) - self.seq_len

    def __getitem__(self, idx):
        return self.X[idx: idx + self.seq_len], self.y[idx + self.seq_len]


class LSTMClassifier(nn.Module):
    def __init__(self, input_size: int, hidden: int = 128, num_layers: int = 2,
                 num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers,
                            batch_first=True, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


def train_lstm(X_train, y_train, X_val, y_val, epochs: int = 40, lr: float = 1e-3):
    print(f"\n=== 4. LSTM (device={DEVICE}) ===")
    results = []

    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)

        ds_train = OilLSTMDataset(X_train, y_train)
        ds_val   = OilLSTMDataset(X_val,   y_val)
        dl_train = DataLoader(ds_train, batch_size=64, shuffle=False)
        dl_val   = DataLoader(ds_val,   batch_size=128, shuffle=False)

        model = LSTMClassifier(input_size=X_train.shape[1]).to(DEVICE)

        counts = np.bincount(y_train, minlength=2)
        w = torch.tensor(1.0 / (counts + 1), dtype=torch.float32).to(DEVICE)
        criterion  = nn.CrossEntropyLoss(weight=w)
        optimizer  = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        best_val_acc = 0.0
        history = {"train_loss": [], "val_acc": []}
        t0 = time.time()

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for Xb, yb in dl_train:
                Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(Xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            model.eval()
            correct = 0
            with torch.no_grad():
                for Xb, yb in dl_val:
                    preds = model(Xb.to(DEVICE)).argmax(dim=1)
                    correct += (preds == yb.to(DEVICE)).sum().item()
            val_acc = correct / len(ds_val)
            scheduler.step(1 - val_acc)

            history["train_loss"].append(round(total_loss / len(dl_train), 5))
            history["val_acc"].append(round(val_acc, 5))

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), ARTIFACTS_DIR / f"lstm_seed{seed}.pt")

            if epoch % 10 == 0 or epoch == epochs - 1:
                print(f"  Epoch {epoch:3d} | loss={total_loss/len(dl_train):.4f} | val_acc={val_acc:.4f}")

        train_time = time.time() - t0
        print(f"  Seed {seed}: best_val_acc={best_val_acc:.4f} | time={train_time:.1f}s")
        results.append({"seed": seed, "best_val_acc": best_val_acc,
                        "train_time": train_time, "history": history})

    with open(ARTIFACTS_DIR / "lstm_results.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def run():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from features.build_features import build_tabular

    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    val   = pd.read_parquet(PROCESSED_DIR / "val.parquet")
    test  = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    X_train, X_val, X_test, y_train, y_val, y_test = build_tabular(train, val, test)

    results = train_lstm(X_train, y_train, X_val, y_val)

    avg_time = np.mean([r["train_time"] for r in results])
    best_acc = max(r["best_val_acc"] for r in results)
    print(f"\nLSTM done | best_val_acc={best_acc:.4f} | avg_train_time={avg_time:.1f}s")


if __name__ == "__main__":
    run()
