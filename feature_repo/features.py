
from pathlib import Path
from datetime import timedelta
from feast import Entity, FeatureView, FileSource, Field
from feast.types import Float32, Int64
# 1. Sources de données (Pointe directement sur les fichiers générés à l'Étape 2)
user_features_source = FileSource(
    path=str(Path(__file__).resolve().parents[1] / "data/features/user_features.parquet"),
    timestamp_field="datetime",  # Doit correspondre à la colonne datetime générée à l'étape 2
)
movie_features_source = FileSource(
    path=str(Path(__file__).resolve().parents[1] / "data/features/movie_features.parquet"),
    timestamp_field="created_timestamp",  # Doit correspondre au Timestamp Pandas de l'étape 2
)
# 2. Entités (Clés de jointure)
user = Entity(
    name="user_id",
    join_keys=["user_id"],
    description="Identifiant unique de l'utilisateur"
)
movie = Entity(
    name="movie_id",
    join_keys=["movie_id"],
    description="Identifiant unique du film"
)
# 3. Feature Views (Déclaration des variables disponibles)
user_feature_view = FeatureView(
    name="user_features",
    entities=[user],
    ttl=timedelta(days=10000),
    schema=[
        Field(name="n_ratings", dtype=Int64),
        Field(name="avg_rating", dtype=Float32),
        Field(name="std_rating", dtype=Float32),
        Field(name="rating_range", dtype=Float32),
        Field(name="activity_span_days", dtype=Float32),
        Field(name="n_unique_movies", dtype=Int64),
    ],
    source=user_features_source,
)
movie_feature_view = FeatureView(
    name="movie_features",
    entities=[movie],
    ttl=timedelta(days=10000),
    schema=[
        Field(name="n_ratings", dtype=Int64),
        Field(name="avg_rating", dtype=Float32),
        Field(name="std_rating", dtype=Float32),
        Field(name="popularity_score", dtype=Float32),
        Field(name="pct_high_rating", dtype=Float32),
        Field(name="pct_low_rating", dtype=Float32),
    ],
    source=movie_features_source,
)
