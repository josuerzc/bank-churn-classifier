"""
Carga del dataset de churn bancario.

Si el CSV no existe localmente en data/, lo descarga automáticamente
desde Kaggle usando kagglehub (requiere tener configurado ~/.kaggle/kaggle.json).
Dataset: https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling
"""

import shutil
from pathlib import Path

import kagglehub
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_PATH = DATA_DIR / "Churn_Modelling.csv"


def download_if_missing(path: Path = DATA_PATH) -> Path:
    """Descarga el dataset con kagglehub si no existe localmente."""
    if path.exists():
        return path

    print("No se encontró el CSV local. Descargando desde Kaggle...")
    download_path = Path(kagglehub.dataset_download("shrutimechlearn/churn-modelling"))

    source_csv = download_path / "Churn_Modelling.csv"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(source_csv, path)
    print(f"Dataset descargado y copiado a {path}")
    return path


def load_churn_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Devuelve el dataset de churn bancario como DataFrame de pandas."""
    path = download_if_missing(path)
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    df = load_churn_data()
    print(df.head())
    print(f"\nFilas: {df.shape[0]}, Columnas: {df.shape[1]}")
    print(f"\nValores nulos por columna:\n{df.isnull().sum()}")
    exited_dist = df["Exited"].value_counts(normalize=True)
    print(f"\nDistribución de la variable objetivo (Exited):\n{exited_dist}")
