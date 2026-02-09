from __future__ import annotations

import os
import argparse
import pandas as pd
import numpy as np
from src.utils.io import read_parquet, write_parquet, ensure_dir

# Minimal product catalog (edit freely)
CATALOG = [
    {"product": "Credit Card (Platinum)", "type": "card"},
    {"product": "Personal Loan", "type": "loan"},
    {"product": "Savings Max Account", "type": "deposit"},
    {"product": "Investment / Wealth Plan", "type": "invest"},
    {"product": "Overdraft Protection", "type": "risk"},
]

def score_products(row: pd.Series) -> list[dict]:
    """Hybrid scoring: simple, explainable scoring rules from engineered features."""
    debit = float(row.get("avg_monthly_debit", 0) or 0)
    credit = float(row.get("avg_monthly_credit", 0) or 0)
    bal = float(row.get("avg_balance", 0) or 0)
    vol = float(row.get("balance_volatility", 0) or 0)
    ratio = float(row.get("debit_credit_ratio", 0) or 0)

    recos = []

    # Credit Card: high spending, regular credits
    card_score = 0.0
    reasons = []
    if debit > 50000: card_score += 40; reasons.append("High monthly spending")
    if credit > 50000: card_score += 25; reasons.append("Strong monthly inflows")
    if ratio > 0.8 and ratio < 2.5: card_score += 10; reasons.append("Balanced debit/credit pattern")
    recos.append({"product": "Credit Card (Platinum)", "score": card_score, "reasons": reasons[:3]})

    # Personal Loan: high debit + volatile balance (cashflow pressure)
    loan_score = 0.0
    reasons = []
    if debit > 60000: loan_score += 30; reasons.append("High outflows")
    if vol > 15000: loan_score += 25; reasons.append("Balance volatility (cashflow swings)")
    if bal < 20000: loan_score += 15; reasons.append("Low average balance")
    recos.append({"product": "Personal Loan", "score": loan_score, "reasons": reasons[:3]})

    # Savings: strong credit, good balance, low volatility
    sav_score = 0.0
    reasons = []
    if credit > 40000: sav_score += 25; reasons.append("Consistent inflows")
    if bal > 50000: sav_score += 35; reasons.append("Healthy average balance")
    if vol < 10000: sav_score += 15; reasons.append("Stable balance profile")
    recos.append({"product": "Savings Max Account", "score": sav_score, "reasons": reasons[:3]})

    # Investment: high balance + high credit
    inv_score = 0.0
    reasons = []
    if bal > 100000: inv_score += 45; reasons.append("High average balance")
    if credit > 80000: inv_score += 25; reasons.append("Strong inflows")
    recos.append({"product": "Investment / Wealth Plan", "score": inv_score, "reasons": reasons[:3]})

    # Overdraft protection: low balance + volatility
    od_score = 0.0
    reasons = []
    if bal < 15000: od_score += 35; reasons.append("Low average balance")
    if vol > 12000: od_score += 25; reasons.append("Balance volatility")
    recos.append({"product": "Overdraft Protection", "score": od_score, "reasons": reasons[:3]})

    recos.sort(key=lambda x: x["score"], reverse=True)
    return recos[:3]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--segments", required=False, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    feat = read_parquet(args.features)
    if args.segments:
        seg = read_parquet(args.segments)
        df = feat.merge(seg, on="customer_id", how="left")
    else:
        df = feat.copy()
        df["segment"] = -1

    out_rows = []
    for _, r in df.iterrows():
        top = score_products(r)
        for rank, rec in enumerate(top, start=1):
            out_rows.append({
                "customer_id": r["customer_id"],
                "segment": int(r.get("segment", -1)) if pd.notna(r.get("segment", -1)) else -1,
                "rank": rank,
                "product": rec["product"],
                "score": float(rec["score"]),
                "reasons": " | ".join(rec["reasons"]),
            })

    recdf = pd.DataFrame(out_rows)
    ensure_dir(os.path.dirname(args.out))
    write_parquet(recdf, args.out)
    recdf.to_csv(args.out.replace(".parquet", ".csv"), index=False)
    print(f"Saved recommendations -> {args.out} | rows: {len(recdf)}")

if __name__ == "__main__":
    main()
