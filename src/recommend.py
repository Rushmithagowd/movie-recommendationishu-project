from typing import List
import numpy as np
import pandas as pd
from .utils import ARTIFACTS, load_df, save_df
from .models_cf import load_cf
from .models_content import load_content
from .data import load_movielens

POPULAR_TOPK = 200  # cache top popular items as a fallback pool

class HybridRecommender:
    def __init__(self):
        # Lazy-load or create metadata + popularity cache
        items_df_path = ARTIFACTS["movie_meta"]
        popular_path = ARTIFACTS["popular"]
        try:
            items = load_df(items_df_path)
        except Exception:
            _, items = load_movielens()
            save_df(items, items_df_path)
        self.items = load_df(items_df_path)

        # Popular items cache
        try:
            self.popular = pd.read_csv(popular_path)
        except Exception:
            ratings, _ = load_movielens()
            pop = (ratings.groupby("item_id")["rating"]
                         .agg(["count","mean"])
                         .reset_index()
                         .rename(columns={"count":"num_ratings","mean":"avg_rating"}))
            pop["score"] = 0.5*pop["avg_rating"] + 0.5*np.log1p(pop["num_ratings"])
            pop = pop.sort_values("score", ascending=False).head(1000)
            pop.to_csv(popular_path, index=False)
            self.popular = pop

        # Try to load models
        self.cf = None
        self.trainset = None
        self.content = None
        self.sim = None
        try:
            self.cf, self.trainset = load_cf()
        except Exception:
            pass
        try:
            self.content, self.sim = load_content()
        except Exception:
            pass

    def _known_user_inner_id(self, raw_user_id: int):
        if self.trainset is None:
            return None
        try:
            return self.trainset.to_inner_uid(str(raw_user_id))
        except ValueError:
            return None

    def _candidate_pool(self, exclude_item_ids: List[int] = None, pool_size: int = 2000):
        all_item_ids = self.items["item_id"].tolist()
        if exclude_item_ids:
            exclude = set(exclude_item_ids)
            all_item_ids = [iid for iid in all_item_ids if iid not in exclude]
        rng = np.random.default_rng(42)
        if len(all_item_ids) > pool_size:
            all_item_ids = rng.choice(all_item_ids, size=pool_size, replace=False)
        return list(map(int, all_item_ids))

    def _cf_scores(self, user_id: int, item_ids: List[int]):
        if self.cf is None or self.trainset is None:
            return np.zeros(len(item_ids), dtype=float)
        uid_inner = self._known_user_inner_id(user_id)
        if uid_inner is None:
            return np.zeros(len(item_ids), dtype=float)
        preds = [self.cf.predict(str(user_id), str(iid), verbose=False).est for iid in item_ids]
        return np.array(preds)

    def _content_scores_from_likes(self, liked_item_ids: List[int], item_ids: List[int]):
        if self.sim is None:
            return np.zeros(len(item_ids), dtype=float)
        # Average similarity to liked items
        id_to_idx = {iid: idx for idx, iid in enumerate(self.items["item_id"].tolist())}
        liked_idx = [id_to_idx[i] for i in liked_item_ids if i in id_to_idx]
        target_idx = [id_to_idx[i] for i in item_ids if i in id_to_idx]
        if not liked_idx or not target_idx:
            return np.zeros(len(item_ids), dtype=float)
        # Compute mean similarity across liked indices
        # sim is CSR; we will extract rows for liked_idx and average
        import numpy as np
        from scipy.sparse import vstack
        sim_rows = [self.sim[i] for i in liked_idx]
        sim_stack = vstack(sim_rows)
        mean_sim = sim_stack[target_idx].mean(axis=0).A1  # shape (len(target_idx),)
        # Map back to item_ids order
        idx_map = {iid: k for k, iid in enumerate([i for i in item_ids if i in id_to_idx])}
        scores = np.zeros(len(item_ids), dtype=float)
        for iid, k in idx_map.items():
            scores[item_ids.index(iid)] = mean_sim[k]
        return scores

    def recommend_for_user(self, user_id: int, topk: int = 10, liked_items_hint: List[int] = None):
        # Candidate pool: use popular + random mix
        popular_pool = self.popular["item_id"].tolist()[:1000]
        candidates = list(dict.fromkeys(popular_pool + self._candidate_pool(pool_size=3000)))
        # Compute scores
        cf_scores = self._cf_scores(user_id, candidates)
        content_scores = self._content_scores_from_likes(liked_items_hint or [], candidates)
        # Hybrid score
        alpha = 0.7 if self._known_user_inner_id(user_id) is not None else 0.3
        scores = alpha*cf_scores + (1-alpha)*content_scores
        # Fallback: if all zeros (cold start, no models), use popularity
        if not np.any(scores):
            base = self.popular.copy()
            out = (base.merge(self.items, on="item_id", how="left")
                        .loc[:, ["item_id","title","avg_rating","num_ratings"]]
                        .head(topk))
            return out.reset_index(drop=True)
        # Rank
        order = np.argsort(-scores)
        top_ids = [candidates[i] for i in order[:topk]]
        out = self.items[self.items["item_id"].isin(top_ids)].copy()
        # Attach popularity scaffolding if available
        out = out.merge(self.popular, on="item_id", how="left")
        out = out[["item_id","title","genres","avg_rating","num_ratings"]]
        # Keep the recommendation order
        out["rank"] = out["item_id"].apply(lambda x: top_ids.index(x))
        out = out.sort_values("rank").drop(columns=["rank"]).reset_index(drop=True)
        return out
