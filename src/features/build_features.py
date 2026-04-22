"""
Feature engineering for the oil price direction classifier.
The dataset already has lag_1/3/7 and volatility pre-computed;
we add lag_14/30, momentum, event-derived features, and one-hot event_type.
All transformers fit on train split only.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline
import joblib
from pathlib import Path

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "data" / "artifacts"

# Columns already in the dataset — use directly as features
BASE_NUMERIC = [
    "wti_price", "brent_price", "dxy_index", "vix", "gpr_index",
    "brent_return", "wti_return",
    "brent_lag_1", "brent_lag_3", "brent_lag_7",
    "wti_lag_1", "wti_lag_3", "wti_lag_7",
    "brent_volatility_7d", "brent_volatility_30d",
    "wti_volatility_7d", "wti_volatility_30d",
    "brent_wti_spread", "event_severity", "event_flag", "has_event",
]

# Columns to exclude from feature matrix
EXCLUDE = {"label", "next_return", "event_type", "event_description"}


def add_extra_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features targeting volatility clustering signal."""
    df = df.copy()
    wti = df["wti_price"]
    abs_ret = df["wti_return"].abs()

    # ── Lagged absolute returns (direct volatility clustering signal) ──────
    for lag in [1, 2, 3, 5, 10]:
        df[f"abs_ret_lag{lag}"] = abs_ret.shift(lag)

    # ── Rolling mean of |returns| (short-window realized vol) ──────────────
    for w in [3, 5, 10]:
        df[f"realized_vol_{w}d"] = abs_ret.shift(1).rolling(w, min_periods=1).mean()

    # ── VIX-derived features (strongest correlator at +0.17) ───────────────
    vix = df["vix"]
    df["vix_change"]    = vix.diff(1)                                 # day-over-day change
    df["vix_momentum5"] = vix - vix.shift(5)                         # 5-day momentum
    df["vix_elevation"] = vix / vix.shift(1).rolling(30).mean()      # elevated vs 30d avg

    # ── DXY-derived features (second strongest at +0.16) ───────────────────
    dxy = df["dxy_index"]
    df["dxy_change"]    = dxy.diff(1)
    df["dxy_momentum5"] = dxy - dxy.shift(5)

    # ── GPR change ─────────────────────────────────────────────────────────
    df["gpr_change"] = df["gpr_index"].diff(1)

    # ── Volatility regime: current vol vs longer-term vol ──────────────────
    df["vol_regime_7_30"]  = df["wti_volatility_7d"] / (df["wti_volatility_30d"] + 1e-8)

    # ── Price lags and momentum ────────────────────────────────────────────
    df["wti_lag_14"] = wti.shift(14)
    df["wti_lag_30"] = wti.shift(30)
    for k in [5, 10, 20]:
        df[f"wti_momentum_{k}"] = (wti - wti.shift(k)) / (wti.shift(k).replace(0, np.nan))

    # ── Calendar ───────────────────────────────────────────────────────────
    df["dow"]   = df.index.dayofweek
    df["month"] = df.index.month

    # ── Event timing ───────────────────────────────────────────────────────
    has = df["has_event"]
    cumsum = has.cumsum()
    last_event_pos = cumsum.where(has == 1).ffill().fillna(0).astype(int)
    days_arr = np.arange(len(df))
    df["days_since_event"] = (days_arr - last_event_pos.values).clip(min=0)
    for w in [7, 30]:
        df[f"event_count_{w}d"] = has.rolling(w, min_periods=1).sum()

    return df


def _numeric_cols(df: pd.DataFrame) -> list:
    base = [c for c in BASE_NUMERIC if c in df.columns]
    extra = [c for c in df.columns if c not in set(base) | EXCLUDE
             and pd.api.types.is_numeric_dtype(df[c])
             and c not in {"event_type", "event_description"}]
    return base + extra


def build_tabular(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train = add_extra_features(train)
    val   = add_extra_features(val)
    test  = add_extra_features(test)

    num_cols = _numeric_cols(train)
    cat_col  = "event_type"

    ohe    = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = StandardScaler()

    def transform(df, fit=False):
        num = df[num_cols].fillna(0).values
        cat = df[[cat_col]] if cat_col in df.columns else pd.DataFrame(index=df.index)
        if fit:
            num_out = scaler.fit_transform(num)
            cat_out = ohe.fit_transform(cat) if len(cat.columns) else np.zeros((len(df), 0))
        else:
            num_out = scaler.transform(num)
            cat_out = ohe.transform(cat) if len(cat.columns) else np.zeros((len(df), 0))
        return np.hstack([num_out, cat_out])

    X_train = transform(train, fit=True)
    X_val   = transform(val)
    X_test  = transform(test)

    joblib.dump(scaler, ARTIFACTS_DIR / "scaler.joblib")
    joblib.dump(ohe,    ARTIFACTS_DIR / "ohe.joblib")

    y_train = train["label"].values
    y_val   = val["label"].values
    y_test  = test["label"].values

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_text_tfidf(train, val, test, n_components: int = 32):
    """TF-IDF + SVD on event descriptions (only 35 rows have real text)."""
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=1000, sublinear_tf=True)),
        ("svd",   TruncatedSVD(n_components=n_components, random_state=42)),
    ])
    col = "event_description"
    X_tr  = pipe.fit_transform(train[col].fillna(""))
    X_val = pipe.transform(val[col].fillna(""))
    X_te  = pipe.transform(test[col].fillna(""))
    joblib.dump(pipe, ARTIFACTS_DIR / "tfidf_svd.joblib")
    return X_tr, X_val, X_te


def build_xgb_features(train, val, test):
    """Tabular + TF-IDF/SVD text features combined for XGBoost."""
    X_tr_tab, X_v_tab, X_te_tab, y_tr, y_v, y_te = build_tabular(train, val, test)
    X_tr_txt, X_v_txt, X_te_txt = build_text_tfidf(train, val, test)
    return (
        np.hstack([X_tr_tab, X_tr_txt]),
        np.hstack([X_v_tab,  X_v_txt]),
        np.hstack([X_te_tab, X_te_txt]),
        y_tr, y_v, y_te,
    )
