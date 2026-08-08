"""
Entrenamiento del modelo de churn bancario con XGBoost.

Reutiliza las funciones de limpieza/feature engineering (preprocess.py) y
de carga (load_data.py). El ColumnTransformer se ajusta únicamente con el
set de entrenamiento para evitar fuga de información hacia test.

No se aplica build_selector (SelectFromModel): con las 12 features
disponibles, comparar ROC-AUC con y sin selección mostró que descartar
features (threshold="median"/"mean") baja el AUC de 0.87 a ~0.82,
porque tira columnas relevantes como IsActiveMember y Geography.
XGBoost ya pondera la relevancia de cada feature internamente.

Los hiperparámetros se buscan con Optuna (tune.py) vía CV en train.

Al final, el modelo y el preprocesador se guardan en models/ (con joblib)
y las métricas en results/metrics.json, para poder reusarlos desde
predict.py sin reentrenar.
"""

import json
from pathlib import Path

import joblib
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from .load_data import load_churn_data
from .preprocess import (
    NUMERIC_COLS,
    build_preprocessor,
    clean_data,
    compute_vif,
    split_features_target,
)
from .tune import tune_hyperparameters

RANDOM_STATE = 42
N_TRIALS = 50

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
MODEL_PATH = MODELS_DIR / "xgb_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
METRICS_PATH = RESULTS_DIR / "metrics.json"


def train_model(X_train, y_train, params: dict) -> XGBClassifier:
    """Entrena un XGBClassifier con los hiperparámetros dados."""
    model = XGBClassifier(**params, eval_metric="auc", random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    df_raw = load_churn_data()
    df_clean = clean_data(df_raw)
    X, y = split_features_target(df_clean)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # --- Multicolinealidad (solo en train, features numéricas continuas) ---
    print("=== Multicolinealidad (VIF sobre X_train) ===")
    vif_df = compute_vif(X_train, NUMERIC_COLS)
    print(vif_df.to_string(index=False))
    print("(VIF > 5-10 indicaría colinealidad relevante a revisar)\n")

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    # --- Búsqueda de hiperparámetros con Optuna (CV solo en train) ---
    print(f"=== Búsqueda de hiperparámetros con Optuna ({N_TRIALS} trials) ===")
    best_params, best_cv_auc = tune_hyperparameters(X_train_proc, y_train, n_trials=N_TRIALS)
    print(f"Mejor ROC-AUC en CV (train, 5 folds): {best_cv_auc:.4f}")
    print(f"Mejores hiperparámetros: {best_params}\n")

    model = train_model(X_train_proc, y_train, best_params)

    # --- Overfitting: comparar AUC en train vs CV vs test ---
    train_proba = model.predict_proba(X_train_proc)[:, 1]
    test_proba = model.predict_proba(X_test_proc)[:, 1]
    train_auc = roc_auc_score(y_train, train_proba)
    test_auc = roc_auc_score(y_test, test_proba)

    print("=== Chequeo de overfitting ===")
    print(f"ROC-AUC train:        {train_auc:.4f}")
    print(f"ROC-AUC CV (train):   {best_cv_auc:.4f}")
    print(f"ROC-AUC test:         {test_auc:.4f}")
    print(f"Gap train-test:       {train_auc - test_auc:.4f}")
    print("(gap > ~0.05 sugiere overfitting)\n")

    y_pred = model.predict(X_test_proc)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print(f"Features usadas ({len(feature_names)}):\n{list(feature_names)}\n")
    print("Reporte de clasificación (test):")
    print(classification_report(y_test, y_pred))
    print("Matriz de confusión (test):")
    print(cm)

    # --- Persistir modelo, preprocesador y métricas ---
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    metrics = {
        "random_state": RANDOM_STATE,
        "n_trials": N_TRIALS,
        "best_params": best_params,
        "roc_auc_cv_train": best_cv_auc,
        "roc_auc_train": train_auc,
        "roc_auc_test": test_auc,
        "train_test_auc_gap": train_auc - test_auc,
        "vif_train": vif_df.to_dict(orient="records"),
        "features": list(feature_names),
        "classification_report_test": report,
        "confusion_matrix_test": cm.tolist(),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nModelo guardado en: {MODEL_PATH}")
    print(f"Preprocesador guardado en: {PREPROCESSOR_PATH}")
    print(f"Métricas guardadas en: {METRICS_PATH}")
