from pathlib import Path
import joblib
import pandas as pd
import scipy.sparse as sp

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ARTIFACTS = {
    "svd_model": DATA_DIR / "svd_model.pkl",
    "ratings_trainset": DATA_DIR / "ratings_trainset.pkl",
    "movie_meta": DATA_DIR / "movie_meta.parquet",
    "tfidf": DATA_DIR / "tfidf.pkl",
    "content_sim": DATA_DIR / "content_sim_csr.npz",
    "popular": DATA_DIR / "popular.csv",
}

def save_pickle(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)

def load_pickle(path):
    return joblib.load(path)

def save_sparse_csr(mat, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    sp.save_npz(path, mat)

def load_sparse_csr(path):
    return sp.load_npz(path)

def save_df(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)

def load_df(path):
    return pd.read_parquet(path)
