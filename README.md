# Movie Recommendation System (ML-based)

End-to-end movie recommendation system using **collaborative filtering (SVD)** with a **content-based TF‑IDF fallback**, trained on the **MovieLens 100K** dataset.

## Features
- SVD (matrix factorization) via `scikit-surprise` for collaborative filtering
- Content-based model using TF‑IDF on titles + genres with cosine similarity
- Cold-start handling: new users get popular + content-based recs
- Clean modular `src/` package and CLI + Streamlit UI
- Reproducible: `requirements.txt` and `scripts/train_all.py`
- Lightweight tests in `tests/`

## Quickstart
```bash
# 1) Create & activate a virtual env (recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Train both models (downloads MovieLens 100K automatically)
python scripts/train_all.py

# 4) Get recommendations for a user (e.g., user_id=1)
python app.py --user 1 --topk 10

# 5) (Optional) Run the Streamlit app
streamlit run streamlit_app.py
```

## Project Structure
```
movie-recsys-ml/
├── app.py                    # CLI to recommend movies
├── streamlit_app.py          # Streamlit UI
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── data.py               # download/load/prepare MovieLens 100K
│   ├── models_cf.py          # Surprise SVD CF model
│   ├── models_content.py     # TF-IDF content model
│   ├── recommend.py          # hybrid logic & utilities
│   └── utils.py              # I/O helpers
├── scripts/
│   └── train_all.py          # orchestrates training and saves artifacts
├── tests/
│   └── test_basic.py         # quick sanity tests
└── data/
    └── (artifacts will be saved here)
```

## Notes
- Dataset: [MovieLens 100K] by GroupLens (automatically fetched by the code).
- Artifacts saved under `data/`: `svd_model.pkl`, `ratings_trainset.pkl`, `movie_meta.parquet`, `tfidf.pkl`, `content_sim_csr.npz`, `popular.csv`.
- If your network blocks downloads, manually place the MovieLens `u.data` and `u.item` files under `data/ml-100k/` (same structure as the original zip).

## License
MIT
