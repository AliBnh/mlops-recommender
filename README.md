# MLOps Recommender — TP 1

Système de recommandation de films basé sur le dataset **MovieLens 1M**, structuré selon les bonnes pratiques MLOps (Data Lineage, séparation configuration/code, suivi d'expériences MLflow, versionnement Git).

## Objectifs

- Configurer un environnement MLOps complet
- Structurer un projet ML selon les bonnes pratiques
- Versionner le code avec Git
- Exécuter un premier pipeline ML de bout en bout (`load_data.py` → `train.py`)

## Prérequis

- Python 3.9+
- Git
- Docker Desktop
- Compte GitHub

## Structure du projet

```text
mlops-recommender/
├── .github/workflows/   # Pipelines CI/CD GitHub Actions
├── configs/             # Paramètres séparés du code (config.yaml)
├── data/
│   ├── raw/             # Données brutes (ml-1m/ratings.dat)
│   ├── processed/       # Données nettoyées (ratings_clean.csv)
│   └── features/        # Ensembles de features transformés
├── models/              # Modèles entraînés (.pkl) et métriques (metrics.json)
├── notebooks/           # Analyse exploratoire (EDA) et prototypes
├── src/
│   ├── data/            # Ingestion et nettoyage (load_data.py)
│   ├── features/        # Préparation et transformation des features
│   ├── models/          # Entraînement, évaluation et suivi MLflow (train.py)
│   ├── serving/         # API de prédiction
│   └── monitoring/      # Suivi du modèle en production
├── tests/
│   ├── unit/            # Tests unitaires
│   └── integration/     # Tests d'intégration
├── .gitignore
├── requirements.txt
└── setup.py
```

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/AliBnh/mlops-recommender.git
cd mlops-recommender
```

### 2. Créer et activer l'environnement virtuel

**Windows (PowerShell) :**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / Mac :**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

## Exécution du pipeline

### 1. Télécharger le dataset MovieLens 1M

Télécharger `https://files.grouplens.org/datasets/movielens/ml-1m.zip` et extraire dans `data/raw/` :

```bash
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip -P data/raw/
unzip data/raw/ml-1m.zip -d data/raw/
```

Fichier attendu : `data/raw/ml-1m/ratings.dat`.

### 2. Ingestion et nettoyage des données

```bash
python src/data/load_data.py
```

- Lit `data/raw/ml-1m/ratings.dat` (`1 000 209` ratings, `6 040` utilisateurs, `3 706` films)
- Supprime les doublons `(user_id, movie_id)` et normalise les notes sur `[0, 1]`
- Exporte `data/processed/ratings_clean.csv`

### 3. Entraînement et suivi MLflow

```bash
python src/models/train.py
```

- Split train/test (`test_size: 0.2`, `seed: 42` via `configs/config.yaml`)
- Entraîne le modèle baseline (moyenne par film) et calcule la RMSE (`0.1965`)
- Sauvegarde `models/recommender.pkl` et `models/metrics.json`
- Enregistre les paramètres et la métrique `rmse` dans MLflow (expérience `recommender-baseline`, run `baseline-mean`)

### 4. Visualiser les runs MLflow

```bash
mlflow ui --host 127.0.0.1 --port 5000
```

Ouvrir `http://127.0.0.1:5000` dans le navigateur.

![Résultats MLflow — recommender-baseline](docs/mlflow_results.png)
