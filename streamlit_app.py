import streamlit as st
import pandas as pd
from src.recommend import HybridRecommender
from src.data import load_movielens_meta

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="centered")

st.title("🎬 Movie Recommendation System (MovieLens 100K)")

with st.sidebar:
    st.header("Settings")
    user_id = st.number_input("User ID", min_value=1, max_value=943, value=1, step=1)
    topk = st.slider("Top-K", min_value=5, max_value=30, value=10, step=1)
    st.caption("If first run, training may take a few minutes.")

recsys = HybridRecommender()
recs = recsys.recommend_for_user(int(user_id), topk=topk)

if recs.empty:
    st.warning("No recommendations yet. Try training with `python scripts/train_all.py`.")
else:
    st.subheader(f"Top {topk} recommendations for user {user_id}")
    st.dataframe(recs)

st.markdown("---")
st.caption("Models: SVD (CF) + TF‑IDF Content Fallback. Dataset: MovieLens 100K.")
