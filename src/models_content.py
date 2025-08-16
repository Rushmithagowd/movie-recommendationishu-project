import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse
from .utils import ARTIFACTS, save_pickle, save_sparse_csr, load_pickle, load_sparse_csr

def train_content(items: pd.DataFrame, min_df: int = 2):
    # Combine title + genres
    corpus = (items["title"].fillna("") + " " + items["genres"].fillna("")).values
    tfidf = TfidfVectorizer(stop_words="english", min_df=min_df)
    X = tfidf.fit_transform(corpus)
    sim = cosine_similarity(X, dense_output=False)
    # Save artifacts
    save_pickle(tfidf, ARTIFACTS["tfidf"])
    save_sparse_csr(sparse.csr_matrix(sim), ARTIFACTS["content_sim"])
    return tfidf, sim

def load_content():
    tfidf = load_pickle(ARTIFACTS["tfidf"])
    sim = load_sparse_csr(ARTIFACTS["content_sim"])
    return tfidf, sim
