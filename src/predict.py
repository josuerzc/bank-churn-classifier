"""
Script de inferencia: carga el modelo y el preprocesador ya entrenados
(guardados por train.py en models/) y predice el churn para clientes nuevos.

Uso:
    python src/predict.py ruta/a/clientes_nuevos.csv

El CSV debe tener las mismas columnas crudas del dataset original
(las que trae Churn_Modelling.csv), sin la columna 'Exited'.
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from .preprocess import clean_data

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODELS_DIR / "xgb_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"


def load_artifacts():
    """Carga el modelo y el preprocesador entrenados desde models/."""
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            "No se encontró un modelo entrenado en models/. "
            "Corre 'python src/train.py' primero para generarlo."
        )
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


def predict_churn(df: pd.DataFrame) -> pd.DataFrame:
    """Predice la probabilidad y clase de churn para un DataFrame de clientes crudos.

    Reutiliza clean_data (mismo feature engineering que en entrenamiento) y el
    preprocesador ya ajustado (solo transform, nunca fit, para no filtrar
    información ni desalinear columnas respecto al entrenamiento).
    """
    model, preprocessor = load_artifacts()
    df_clean = clean_data(df)
    X_proc = preprocessor.transform(df_clean)

    result = df.copy()
    result["churn_proba"] = model.predict_proba(X_proc)[:, 1]
    result["churn_pred"] = model.predict(X_proc)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predice el churn de clientes nuevos con el modelo ya entrenado."
    )
    parser.add_argument(
        "csv_path",
        help=(
            "CSV con clientes nuevos (mismas columnas crudas que "
            "Churn_Modelling.csv, sin 'Exited')."
        ),
    )
    args = parser.parse_args()

    df_new = pd.read_csv(args.csv_path)
    resultado = predict_churn(df_new)
    print(resultado.to_string(index=False))
