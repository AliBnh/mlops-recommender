# MLOps Recommender — TP 1

Système de recommandation de films basé sur le dataset **MovieLens 1M**, structuré selon les bonnes pratiques MLOps avec suivi d'expériences **MLflow** et gestion de données **DVC**.

## Structure du projet

```text
mlops-recommender/
├── .github/workflows/   # Pipelines CI/CD GitHub Actions
├── configs/             # Fichiers de configuration (config.yaml)
├── data/
│   ├── raw/             # Données brutes (MovieLens 1M)
│   ├── processed/       # Données nettoyées
│   └── features/        # Features transformées
├── models/              # Modèles entraînés (.pkl) et métriques (.json)
├── notebooks/           # Notebooks d'analyse exploratoire
├── src/
│   ├── data/            # Ingestion et nettoyage (load_data.py)
│   ├── features/        # Feature engineering
│   ├── models/          # Entraînement et évaluation (train.py)
│   ├── serving/         # API de prédiction
│   └── monitoring/      # Suivi en production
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
git clone https://github.com/<Votre_Username>/mlops-recommender.git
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

### 1. Télécharger les données MovieLens 1M

Télécharger `https://files.grouplens.org/datasets/movielens/ml-1m.zip` et extraire dans `data/raw/` afin d'obtenir `data/raw/ml-1m/ratings.dat`.

### 2. Ingestion et nettoyage des données

```bash
python src/data/load_data.py
```

Génère `data/processed/ratings_clean.csv`.

### 3. Entraînement et suivi MLflow

```bash
python src/models/train.py
```

Entraîne le modèle baseline (moyenne par film), calcule la RMSE, sauvegarde `models/recommender.pkl` et `models/metrics.json`, et enregistre le run dans MLflow (`recommender-baseline`).
