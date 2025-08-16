import os
import zipfile
from pathlib import Path
import urllib.request
import pandas as pd

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ML_DIR = DATA_DIR / "ml-100k"

def _download_if_needed():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if ML_DIR.exists() and (ML_DIR / "u.data").exists():
        return
    zip_path = DATA_DIR / "ml-100k.zip"
    if not zip_path.exists():
        print("Downloading MovieLens 100K...")
        urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(DATA_DIR)
    print("Extracted MovieLens 100K.")

def load_movielens():
    _download_if_needed()
    # Ratings
    colnames = ["user_id", "item_id", "rating", "timestamp"]
    ratings = pd.read_csv(ML_DIR / "u.data", sep="\t", names=colnames, engine="python")
    # Items
    # u.item is pipe-separated with title at index 1 and genres as 19 binary columns
    # We'll parse the title and build genres list from the binary columns.
    items = pd.read_csv(ML_DIR / "u.item", sep="\|", header=None, encoding="latin-1", engine="python")
    # Columns per the README of MovieLens 100K
    items = items[[0,1] + list(range(5, 24))]
    items.columns = ["item_id", "title"] + [f"g{i}" for i in range(19)]
    # Build a genres string
    genre_labels = [
        "Action","Adventure","Animation","Children's","Comedy","Crime","Documentary","Drama",
        "Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi","Thriller",
        "War","Western","unknown"
    ]
    items["genres"] = items[[f"g{i}" for i in range(19)]].apply(lambda r: "|".join([g for g,flag in zip(genre_labels, r.values) if flag==1]), axis=1)
    items = items[["item_id","title","genres"]]
    return ratings, items

def load_movielens_meta():
    _, items = load_movielens()
    return items.copy()
