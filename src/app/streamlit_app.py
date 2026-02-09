import os
import pandas as pd
import streamlit as st

FEATURES_PATH = os.getenv("FEATURES_PATH", "data/features/features.parquet")
SEGMENTS_PATH = os.getenv("SEGMENTS_PATH", "data/features/segments.parquet")
RECOS_PATH = os.getenv("RECOS_PATH", "data/recommendations/recommendations.parquet")

st.set_page_config(page_title="Axis Offer Reco", layout="wide")
st.title("Axis Bank — Intelligent Product & Offer Recommendation (Demo)")

if not os.path.exists(FEATURES_PATH):
    st.error("features.parquet not found. Run: build_features")
    st.stop()

feat = pd.read_parquet(FEATURES_PATH)
seg = pd.read_parquet(SEGMENTS_PATH) if os.path.exists(SEGMENTS_PATH) else None
rec = pd.read_parquet(RECOS_PATH) if os.path.exists(RECOS_PATH) else None

st.sidebar.header("Select Customer")
customer_id = st.sidebar.selectbox("customer_id", sorted(feat["customer_id"].unique()))

col1, col2 = st.columns([2, 3])

with col1:
    st.subheader("Customer Features")
    row = feat[feat["customer_id"] == customer_id].iloc[0]
    st.dataframe(row.to_frame("value"))

    if seg is not None and customer_id in set(seg["customer_id"]):
        s = int(seg[seg["customer_id"] == customer_id]["segment"].iloc[0])
        st.metric("Segment", s)

with col2:
    st.subheader("Top Recommendations")
    if rec is None:
        st.info("Run reco_scoring to generate recommendations.")
    else:
        r = rec[rec["customer_id"] == customer_id].sort_values("rank")
        st.dataframe(r[["rank", "product", "score", "reasons"]])

st.divider()
st.subheader("Bank View (Segments)")
if seg is not None:
    st.bar_chart(seg["segment"].value_counts().sort_index())
else:
    st.info("No segments.parquet yet. Run segment_kmeans.")
