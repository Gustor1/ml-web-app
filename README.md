# Machine Learning Web Apps

Ce dépôt propose une base de travail complète pour deux applications web ML:

- `MNIST Digit Predictor` avec une API FastAPI et une interface Streamlit dessinable.
- `UFO Project` avec une migration Flask -> FastAPI + Uvicorn et une interface Streamlit de consultation.

La structure est pensée pour couvrir le cycle complet demandé dans le guide: entraînement local, exécution locale, déploiement cloud et conteneurisation Docker.

## Structure

- `apps/mnist/backend`: API de prédiction MNIST.
- `apps/mnist/frontend`: interface Streamlit avec canvas.
- `apps/ufo/backend`: API FastAPI pour l'exploration des signalements UFO.
- `apps/ufo/frontend`: tableau de bord Streamlit.
- `scripts/`: scripts utilitaires, dont l'entraînement du modèle MNIST.
- `notebooks/`: notebook d'entraînement MNIST.

## Prérequis

- Python 3.11+
- pip
- Docker et Docker Compose si vous voulez lancer la version conteneurisée.

## Installation locale

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Lancement local

### MNIST

API:

```powershell
uvicorn apps.mnist.backend.main:app --reload --port 8000
```

Frontend:

```powershell
streamlit run apps/mnist/frontend/streamlit_app.py
```

### UFO

API:

```powershell
uvicorn apps.ufo.backend.main:app --reload --port 8001
```

Frontend:

```powershell
streamlit run apps/ufo/frontend/streamlit_app.py
```

## Entraîner le modèle MNIST

Le backend utilise un modèle baseline basé sur le dataset `digits` de scikit-learn si aucun artefact n’est présent dans `models/mnist_digits.joblib`.

Pour générer explicitement le modèle:

```powershell
python scripts/train_mnist_model.py
```

## Docker

Lancer toutes les applications:

```powershell
docker compose up --build
```

Ports exposés:

- MNIST API: `8000`
- MNIST UI: `8501`
- UFO API: `8001`
- UFO UI: `8502`

## Notes de migration UFO

Le projet UFO est livré ici comme une base FastAPI moderne. Si vous migrez un ancien projet Flask, conservez la même logique métier, puis remplacez la couche web par les routes FastAPI dans `apps/ufo/backend`.
