import json
from pathlib import Path
import subprocess
import sys
import pandas as pd
import numpy as np


def test_gate_rejects_invalid_data(tmp_path):
    folder = tmp_path / "data/processed"
    folder.mkdir(parents=True)
    train = pd.read_csv("data/processed/train.csv", nrows=1000)
    train.loc[0, ["rating", "rating_normalized"]] = [6, 1.2]
    train.to_csv(folder / "train.csv", index=False)
    result = subprocess.run([sys.executable, str(Path("src/data/validate.py").resolve())],
                            cwd=tmp_path)
    assert result.returncode == 1
    report = json.loads((folder / "validation_report.json").read_text())
    assert report["failed"] == 2 and report["success_rate"] == 5 / 7


def test_outputs():
    train = pd.read_csv("data/processed/train.csv")
    test = pd.read_csv("data/processed/test.csv")
    assert train.timestamp.max() < test.timestamp.min()
    assert len(train) + len(test) == 1000209
    assert json.loads(Path("data/processed/validation_report.json").read_text())["passed"] == 7
    pairs = pd.read_parquet("data/features/interaction_features.parquet")
    pd.testing.assert_frame_equal(pairs[train.columns[:4]], train.iloc[:, :4])
    for kind, diff in [("user", "rating_centered"), ("movie", "rating_vs_movie_avg")]:
        key = kind + "_id"
        table = pd.read_parquet(f"data/features/{kind}_features.parquet").set_index(key)
        groups = train.groupby(key).rating
        assert table.index.is_unique and len(table) == train[key].nunique()
        assert not table.isna().any().any()
        np.testing.assert_array_equal(table.n_ratings, groups.size())
        np.testing.assert_allclose(table.avg_rating, groups.mean())
        np.testing.assert_allclose(pairs[diff], train.rating - groups.transform("mean"))
    assert table.popularity_score.between(0, 1).all()
