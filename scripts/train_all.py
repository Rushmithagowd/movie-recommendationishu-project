from src.data import load_movielens
from src.models_cf import train_cf_svd
from src.models_content import train_content
from src.utils import ARTIFACTS, save_df
from tqdm import tqdm

def main():
    print("Loading MovieLens 100K...")
    ratings, items = load_movielens()
    print(f"Ratings: {ratings.shape}, Items: {items.shape}")

    print("Saving item metadata...")
    save_df(items, ARTIFACTS["movie_meta"])

    print("Training collaborative filtering (SVD)...")
    algo, trainset = train_cf_svd(ratings)

    print("Training content-based model (TF-IDF)...")
    tfidf, sim = train_content(items)

    print("Done. Artifacts saved to:", ARTIFACTS)

if __name__ == "__main__":
    main()
