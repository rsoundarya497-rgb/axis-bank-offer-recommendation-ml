from __future__ import annotations

import argparse
import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from src.utils.io import read_parquet, write_parquet, ensure_dir

FEATURE_COLS = [
    "months_observed",
    "avg_monthly_debit",
    "avg_monthly_credit",
    "avg_txn_per_month",
    "avg_balance",
    "balance_volatility",
    "debit_credit_ratio",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model_dir", required=True)
    args = ap.parse_args()

    df = read_parquet(args.features).copy()
    X = df[FEATURE_COLS].fillna(0.0)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    model = KMeans(n_clusters=args.k, n_init="auto", random_state=42)
    seg = model.fit_predict(Xs)

    out = df[["customer_id"]].copy()
    out["segment"] = seg

    ensure_dir(args.model_dir)
    joblib.dump(model, os.path.join(args.model_dir, "kmeans.pkl"))
    joblib.dump(scaler, os.path.join(args.model_dir, "scaler.pkl"))

    # save segments next to features
    seg_path = os.path.join(os.path.dirname(args.features), "segments.parquet")
    write_parquet(out, seg_path)

    print(f"Saved model -> {args.model_dir}")
    print(f"Saved segments -> {seg_path}")

if __name__ == "__main__":
    main()
