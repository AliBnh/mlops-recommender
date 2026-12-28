# TP3 · Contrôle qualité et Feature Store MovieLens

Le pipeline exploite les notes MovieLens 1M. Le train précède strictement le test.
Les profils décrivent le train complet. Ils ne doivent pas servir à simuler une
prédiction antérieure à la fin des observations qui les composent.

## Reproduire sous Windows (Python 3.11)

Dans le dossier du dépôt, depuis PowerShell, pour une nouvelle installation :

```powershell
python -m venv ../.venv
$env:PATH = "$(Resolve-Path ../.venv/Scripts);$env:PATH"
python -m pip install -r requirements.txt
```

Dans une nouvelle session, reprendre la ligne PATH. Le stockage DVC local hérité
du TP1 est C:\tmp\dvc-remote. Sur cette machine, restaurer les sources avec
`dvc pull data/raw/ml-1m/ratings.dat.dvc data/raw/ml-1m/movies.dat.dvc data/raw/ml-1m/users.dat.dvc`.
Sur une autre machine sans ce stockage, extraire les trois fichiers .dat de
[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) dans
`data/raw/ml-1m/`, sans modifier les fins de ligne. Les données ne sont pas publiées sur GitHub.

```powershell
dvc repro
dvc dag
dvc metrics show
python sync_feast.py
python tests/test_feast.py
python -m pytest -q
dvc status
```

## Choix de réalisation

1. **preprocess** déduplique les couples, divise la note par cinq, joint les genres et coupe au quantile temporel 80 %. Le test reste isolé.
2. **validate** exécute sept règles GX en mémoire. Quatre contrôlent les valeurs manquantes (utilisateur, film, note, date), deux contrôlent les bornes [1,5] et [0,1], une vérifie que le volume se situe entre 1 000 et 2 000 000. Sous 80 %, le script écrit le rapport et sort en erreur. Le rapport est une dépendance explicite de build_features pour imposer cet ordre.
3. **build_features** génère trois Parquet. Les profils utilisateur résument activité et notation. Les profils film mesurent notamment les proportions de notes ≥ 4 et ≤ 2 et la popularité min-max. Les interactions contiennent les écarts aux moyennes utilisateur et film. Les compteurs du sujet excluent la clé et incluent l'horodatage. La date de création des profils film change lors d'une reconstruction forcée.
4. **train** conserve le principe de la moyenne par film du TP1, avec repli sur la moyenne utilisateur puis globale. Les trois tables proviennent du train. La RMSE porte sur les notes divisées par cinq du test chronologique. Le modèle sérialisé contient les deux séries de moyennes et la moyenne globale. Le score ne se compare pas directement à celui du découpage aléatoire du TP1. Les anciennes instructions MLflow sont archivées dans docs/README-TP1.md.

## Feast

Le dépôt minimal dans feature_repo remplace les exemples de chauffeurs du modèle
Feast. Deux entités et deux vues exposent six champs chacune avec une durée de
validité de 10 000 jours. Le registre et SQLite sont locaux et régénérables.
Lancer sync_feast.py après le pipeline ou après déplacement du dossier. Il applique
les définitions, recharge les observations depuis 1999 pour inclure les anciennes
notes, puis lance la matérialisation incrémentale. Cette étape explicite suit les
quatre étapes DVC du sujet. Les tests comparent les lectures historiques aux
dates exactes des profils et les lectures en ligne aux Parquet sur cinq utilisateurs
et cinq films. Le test négatif GX utilise une copie temporaire.

Les rapports JSON se trouvent dans data/processed, data/features et models.
Les traces de vérification sont dans evidence.

## Résultats vérifiés

| Contrôle | Résultat |
| --- | --- |
| MovieLens 1M | 1 000 209 notes, 6 040 utilisateurs, 3 706 films notés |
| Découpage temporel | 800 168 notes pour le train et 200 041 pour le test |
| GX | 7/7 sur le train, rejet confirmé avec deux règles en échec sur une copie |
| Parquet | 5 400 profils utilisateur, 3 662 profils film, 800 168 interactions |
| Feast | 5 utilisateurs et 5 films conformes aux Parquet en historique et en ligne |
| RMSE normalisée | 0,193843, vérifiée après rechargement du modèle |
| DVC | 4 étapes ignorées à la seconde exécution, cache et stockage local synchronisés |

Les effectifs dépendent des dates réelles de MovieLens et des ex æquo au seuil.
Les chiffres des captures du sujet sont illustratifs. Les profils ne couvrent que
les entités présentes dans le train.
