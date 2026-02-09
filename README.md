# Axis Bank Intelligent Product & Offer Recommendation (ML) — Starter

This starter repo is designed for **batch processing ~1000 Axis Bank statement PDFs** and generating:
1) structured transactions dataset
2) customer-level engineered features
3) customer segments (KMeans)
4) product/offer recommendations (hybrid scoring)
5) optional API + Streamlit dashboard

## 1) Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# mac/linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## 2) Put PDFs
Place PDFs in:
```
data/raw_pdfs/
  CUST_0001.pdf
  CUST_0002.pdf
  ...
```
**Important:** Customer ID is taken from the filename by default.

## 3) Run the pipeline
### A) Extract PDFs -> transactions parquet
```bash
python -m src.extraction.batch_extract --input data/raw_pdfs --out data/extracted
```

### B) Build customer features
```bash
python -m src.features.build_features --txns data/extracted/transactions.parquet --out data/features/features.parquet
```

### C) Train segmentation model (KMeans)
```bash
python -m src.models.segment_kmeans --features data/features/features.parquet --model_dir models
```

### D) Generate recommendations
```bash
python -m src.models.reco_scoring --features data/features/features.parquet --segments data/features/segments.parquet --out data/recommendations/recommendations.parquet
```

## 4) Optional: run API / Streamlit
```bash
uvicorn src.api.main:app --reload
streamlit run src/app/streamlit_app.py
```

## Notes
- The PDF parser is **best-effort**. If some PDFs fail, they are logged into `data/extracted/failed_pdfs.csv`.
- If your statements have multiple formats, extend `src/extraction/parsers/axis_v1.py` or add new parsers.
