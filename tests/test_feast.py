"""Contrôle des lectures historiques et en ligne avec les valeurs Parquet."""
from pathlib import Path
import numpy as np
import pandas as pd
from feast import FeatureStore

ROOT = Path(__file__).resolve().parents[1]


def test_feast():
    store = FeatureStore(repo_path=str(ROOT / "feature_repo"))
    for kind, time, cols in [
        ("user", "datetime", ["avg_rating", "n_ratings", "activity_span_days"]),
        ("movie", "created_timestamp", ["avg_rating", "n_ratings", "popularity_score"]),
    ]:
        key = kind + "_id"
        view = kind + "_features"
        sample = pd.read_parquet(ROOT / "data/features" / (view + ".parquet")).head(5)
        entity_df = sample[[key, time]].rename(columns={time: "event_timestamp"})
        refs = [view + ":" + col for col in cols]
        history = store.get_historical_features(entity_df=entity_df, features=refs).to_df()
        online = store.get_online_features(
            features=refs, entity_rows=sample[[key]].to_dict("records")
        ).to_df()
        for label, actual in [("historique", history), ("en ligne", online)]:
            print(view, label, actual.to_string(index=False), sep="\n")
            assert len(actual) == 5 and actual[key].is_unique
            np.testing.assert_allclose(
                actual.set_index(key).loc[sample[key], cols].to_numpy(dtype=float),
                sample[cols].to_numpy(dtype=float), rtol=1e-5, atol=1e-6, equal_nan=False
            )


if __name__ == "__main__":
    test_feast()
