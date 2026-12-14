# MLOps Recommender — TP 1 & TP 2

Système de recommandation de films basé sur le dataset **MovieLens 1M**, structuré selon les bonnes pratiques MLOps (Data Lineage, séparation configuration/code, suivi d'expériences **MLflow**, versionnement des données et pipeline reproductible **DVC**, versionnement **Git**).

## Objectifs (TP 1 & TP 2)

- Configurer un environnement MLOps complet
- Structurer un projet ML selon les bonnes pratiques
- Versionner son code avec Git
- Exécuter un premier pipeline ML de bout en bout (`load_data.py` → `train.py`)
- Rédiger un ML Canvas complet et structuré (`ml_canvas.yaml`)
- Initialiser DVC, versionner le dataset MovieLens et créer un pipeline reproductible (`dvc.yaml`)

## Prérequis

- Python 3.9+
- Git
- Docker Desktop
- Compte GitHub

## Structure du projet

```text
mlops-recommender/
├── .dvc/                # Configuration et cache DVC
├── .github/workflows/   # Pipelines CI/CD GitHub Actions
├── configs/             # Paramètres séparés du code (config.yaml)
├── data/
│   ├── raw/             # Données brutes + pointeurs .dvc (ml-1m/)
│   ├── processed/       # Données nettoyées, splits train/test et métriques
│   └── features/        # Ensembles de features transformés
├── docs/                # Captures et documentation (mlflow_results.png)
├── models/              # Modèles entraînés (.pkl) et métriques (metrics.json)
├── notebooks/           # Analyse exploratoire (EDA) et prototypes
├── src/
│   ├── data/            # Ingestion et preprocessing (load_data.py, preprocess.py)
│   ├── features/        # Préparation et transformation des features
│   ├── models/          # Entraînement, évaluation et suivi MLflow (train.py)
│   ├── serving/         # API de prédiction
│   └── monitoring/      # Suivi du modèle en production
├── tests/
│   ├── unit/            # Tests unitaires
│   └── integration/     # Tests d'intégration
├── .gitignore
├── dvc.lock
├── dvc.yaml
├── ml_canvas.yaml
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

## Exécution du pipeline (TP 1)

### 1. Télécharger le dataset MovieLens 1M

```bash
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip -P data/raw/
unzip data/raw/ml-1m.zip -d data/raw/
```

### 2. Ingestion et nettoyage des données

```bash
python src/data/load_data.py
```

### 3. Entraînement et suivi MLflow

```bash
python src/models/train.py
```

### 4. Visualiser les runs MLflow

```bash
mlflow ui --host 127.0.0.1 --port 5000
```

Ouvrir `http://127.0.0.1:5000` dans le navigateur.

![Résultats MLflow — recommender-baseline](docs/mlflow_results.png)

## Pipeline DVC & Reproductibilité (TP 2)

### 1. Récupérer les données versionnées

```bash
dvc pull
```

### 2. Exécuter le pipeline complet (`preprocess` → `train`)

```bash
dvc repro
```

### 3. Vérifier le DAG et les métriques

```bash
dvc dag
dvc metrics show
```

- `data/processed/metrics.json` : `n_ratings: 1000209`, `n_users: 6040`, `n_movies: 3706`, `n_train: 800168`, `n_test: 200041`, `sparsity: 0.95532`
- `models/metrics.json` : `rmse: 0.19647`
