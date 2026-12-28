from pathlib import Path
import json
import pickle

import pandas as pd


def train():
    """Réestimer la baseline du TP1 sur les seuls profils du train temporel."""
    root = Path("data/features")
    movies = pd.read_parquet(root / "movie_features.parquet").set_index("movie_id")
    users = pd.read_parquet(root / "user_features.parquet").set_index("user_id")
    ratings = pd.read_parquet(root / "interaction_features.parquet")
    test = pd.read_csv("data/processed/test.csv")
    if ratings.timestamp.max() >= test.timestamp.min():
        raise ValueError("Chevauchement temporel train/test")

    model = {
        "movie": movies.avg_rating / 5,
        "user": users.avg_rating / 5,
        "global": float(ratings.rating.mean() / 5),
    }
    pred = (test.movie_id.map(model["movie"])
            .fillna(test.user_id.map(model["user"]))
            .fillna(model["global"]))
    metrics = {"rmse": float(((test.rating_normalized - pred) ** 2).mean() ** 0.5)}
    Path("models").mkdir(exist_ok=True)
    Path("models/recommender.pkl").write_bytes(pickle.dumps(model))
    Path("models/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == "__main__":
    train()
