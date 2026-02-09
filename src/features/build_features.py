
from __future__ import annotations
import os
import argparse
import pandas as pd
import numpy as np
from src.utils.io import write_parquet, read_parquet, ensure_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txns", required=True, help="transactions.parquet")
    ap.add_argument("--out", required=True, help="output features.parquet path")
    args = ap.parse_args()

    tx = read_parquet(args.txns)
    if tx.empty:
        raise SystemExit("No transactions found. Check extraction output.")

    tx["txn_date"] = pd.to_datetime(tx["txn_date"])
    tx["year_month"] = tx["txn_date"].dt.to_period("M").astype(str)

    # aggregate per customer per month
    monthly = (tx
        .groupby(["customer_id", "year_month"], as_index=False)
        .agg(
            monthly_debit=("debit", "sum"),
            monthly_credit=("credit", "sum"),
            txn_count=("narration", "count"),
            avg_balance=("balance", "mean"),
        )
    )

    # customer-level
    cust = (monthly
        .groupby("customer_id", as_index=False)
        .agg(
            months_observed=("year_month", "nunique"),
            avg_monthly_debit=("monthly_debit", "mean"),
            avg_monthly_credit=("monthly_credit", "mean"),
            avg_txn_per_month=("txn_count", "mean"),
            avg_balance=("avg_balance", "mean"),
            balance_volatility=("avg_balance", "std"),
        )
    )

    cust["balance_volatility"] = cust["balance_volatility"].fillna(0.0)

    # ratios (safe)
    cust["debit_credit_ratio"] = cust["avg_monthly_debit"] / (cust["avg_monthly_credit"] + 1e-6)

    ensure_dir(os.path.dirname(args.out))
    write_parquet(cust, args.out)
    cust.to_csv(args.out.replace(".parquet", ".csv"), index=False)

    print(f"Features saved: {args.out} | rows: {len(cust)}")

if __name__ == "__main__":
    main()
