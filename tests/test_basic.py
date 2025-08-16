from src.data import load_movielens
from src.recommend import HybridRecommender

def test_load():
    ratings, items = load_movielens()
    assert len(ratings) > 0
    assert len(items) > 0

def test_recommend():
    rec = HybridRecommender()
    # Even without trained models, popularity fallback should return something
    out = rec.recommend_for_user(1, topk=5)
    assert len(out) > 0
