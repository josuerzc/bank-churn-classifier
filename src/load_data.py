"""
Carga del dataset de churn bancario.

Descarga 'Churn_Modelling.csv' desde Kaggle y colócalo en data/
antes de correr este script.
Dataset: https://www.kaggle.com/datasets/shrutimechlearn/churn-modelling
(o cualquier dataset equivalente de "Bank Customer Churn" en Kaggle)
"""

from pathlib import Path
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "Churn_Modelling.csv"


def load_churn_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Devuelve el dataset de churn bancario como DataFrame de pandas."""
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró {path}. Descarga 'Churn_Modelling.csv' de Kaggle "
            "y colócalo en la carpeta data/."
        )
    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    df = load_churn_data()
    print(df.head())
    print(f"\nFilas: {df.shape[0]}, Columnas: {df.shape[1]}")
    print(f"\nValores nulos por columna:\n{df.isnull().sum()}")
    print(f"\nDistribución de la variable objetivo (Exited):\n{df['Exited'].value_counts(normalize=True)}")
