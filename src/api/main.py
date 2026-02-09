from __future__ import annotations

import os
import pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Axis Offer Recommendation API")

# Simple file-based serving (good for demo)
FEATURES_PATH = os.getenv("FEATURES_PATH", "data/features/features.parquet")
SEGMENTS_PATH = os.getenv("SEGMENTS_PATH", "data/features/segments.parquet")
RECOS_PATH = os.getenv("RECOS_PATH", "data/recommendations/recommendations.parquet")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/recommend/{customer_id}")
def recommend(customer_id: str, top_n: int = 3):
    if not os.path.exists(RECOS_PATH):
        raise HTTPException(status_code=500, detail="Recommendations not found. Run pipeline first.")
    df = pd.read_parquet(RECOS_PATH)
    out = df[df["customer_id"] == customer_id].sort_values("rank").head(top_n)
    if out.empty:
        raise HTTPException(status_code=404, detail="Customer not found in recommendations.")
    return out.to_dict(orient="records")
