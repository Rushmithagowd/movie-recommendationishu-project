from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
import pandas as pd
from pathlib import Path
from .utils import ARTIFACTS, save_pickle, load_pickle

def train_cf_svd(ratings: pd.DataFrame, n_factors: int = 100, random_state: int = 42):
    reader = Reader(rating_scale=(1,5))
    data = Dataset.load_from_df(ratings[["user_id","item_id","rating"]], reader)
    trainset = data.build_full_trainset()
    algo = SVD(n_factors=n_factors, n_epochs=20, biased=True, random_state=random_state)
    algo.fit(trainset)
    # Save model and trainset mapping; Surprise models need the trainset to map ids
    save_pickle(algo, ARTIFACTS["svd_model"])
    save_pickle(trainset, ARTIFACTS["ratings_trainset"])
    return algo, trainset

def load_cf():
    if not ARTIFACTS["svd_model"].exists():
        raise FileNotFoundError("SVD model not found. Run scripts/train_all.py first.")
    algo = load_pickle(ARTIFACTS["svd_model"])
    trainset = load_pickle(ARTIFACTS["ratings_trainset"])
    return algo, trainset
