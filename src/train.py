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
"""

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from load_data import load_churn_data
from preprocess import NUMERIC_COLS, build_preprocessor, clean_data, compute_vif, split_features_target
from tune import tune_hyperparameters

RANDOM_STATE = 42
N_TRIALS = 50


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

    print(f"Features usadas ({len(feature_names)}):\n{list(feature_names)}\n")
    print("Reporte de clasificación (test):")
    print(classification_report(y_test, y_pred))
    print("Matriz de confusión (test):")
    print(confusion_matrix(y_test, y_pred))
