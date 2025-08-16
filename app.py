import argparse
from src.recommend import HybridRecommender

def main():
    parser = argparse.ArgumentParser(description="Movie Recommender (MovieLens 100K)")
    parser.add_argument("--user", type=int, required=True, help="User ID (1..943 for MovieLens 100K)")
    parser.add_argument("--topk", type=int, default=10, help="Number of recommendations")
    args = parser.parse_args()

    recsys = HybridRecommender()
    recs = recsys.recommend_for_user(args.user, topk=args.topk)
    if recs.empty:
        print("No recommendations found (check training artifacts).")
        return
    print(recs.to_string(index=False))

if __name__ == "__main__":
    main()
