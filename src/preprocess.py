"""
Limpieza y feature engineering para el dataset de churn bancario.

Basado en las conclusiones del análisis exploratorio (notebooks/01_eda.ipynb):
- RowNumber, CustomerId, Surname no aportan señal predictiva -> se eliminan.
- Se agrega una feature binaria TieneBalance a partir de Balance.
- Geography/Gender (one-hot) y las columnas numéricas (escalado) se
  transforman con un ColumnTransformer que debe ajustarse solo con el
  set de entrenamiento (ver build_preprocessor) para evitar fuga de
  información entre train y test.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname"]
CATEGORICAL_COLS = ["Geography", "Gender"]
NUMERIC_COLS = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
TARGET_COL = "Exited"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega features derivadas al DataFrame."""
    df = df.copy()
    df["TieneBalance"] = (df["Balance"] > 0).astype(int)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina columnas sin valor predictivo y agrega features derivadas.

    No codifica ni escala: eso lo hace build_preprocessor(), que debe
    ajustarse únicamente con datos de entrenamiento.
    """
    df = df.copy()
    df = df.drop(columns=[c for c in COLUMNS_TO_DROP if c in df.columns])
    df = add_features(df)
    return df


def split_features_target(df: pd.DataFrame):
    """Separa el DataFrame limpio en X (features) e y (objetivo)."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Crea el ColumnTransformer de encoding + escalado.

    Debe ajustarse (fit) solo con X_train y luego aplicarse (transform)
    a X_test/datos nuevos, para que las columnas resultantes coincidan
    siempre con las vistas en entrenamiento.
    """
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ],
        remainder="passthrough",  # deja pasar HasCrCard, IsActiveMember, TieneBalance (ya son 0/1)
    )


def compute_vif(X: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Calcula el Variance Inflation Factor (VIF) de columnas numéricas.

    VIF > 5-10 sugiere multicolinealidad relevante entre esa feature y
    el resto. Debe calcularse solo sobre X_train para no filtrar
    información de test hacia decisiones de diseño del modelo.
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X_numeric = X[columns].assign(const=1.0)
    vif_data = pd.DataFrame(
        {
            "feature": columns,
            "VIF": [variance_inflation_factor(X_numeric.values, i) for i in range(len(columns))],
        }
    )
    return vif_data.sort_values("VIF", ascending=False).reset_index(drop=True)


def build_selector(random_state: int = 42) -> SelectFromModel:
    """Crea el selector de features basado en importancias de un RandomForest.

    Igual que el preprocesador, debe ajustarse (fit) solo con X_train ya
    transformado, y aplicarse (transform) a X_test/datos nuevos.
    """
    estimator = RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1)
    return SelectFromModel(estimator, threshold="median")


if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    from .load_data import load_churn_data

    df_raw = load_churn_data()
    df_clean = clean_data(df_raw)
    X, y = split_features_target(df_clean)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()

    selector = build_selector()
    X_train_sel = selector.fit_transform(X_train_proc, y_train)
    X_test_sel = selector.transform(X_test_proc)
    selected_features = feature_names[selector.get_support()]

    print(f"Columnas antes de limpiar: {df_raw.shape[1]}")
    print(f"Columnas después de limpiar (sin encoding): {df_clean.shape[1]}")
    print(f"\nForma de X_train procesado: {X_train_proc.shape}")
    print(f"Forma de X_test procesado: {X_test_proc.shape}")
    print(f"\nColumnas de salida del preprocesador:\n{list(feature_names)}")
    n_selected, n_total = len(selected_features), len(feature_names)
    print(f"\nFeatures seleccionadas ({n_selected}/{n_total}):\n{list(selected_features)}")
    print(f"\nForma de X_train tras feature selection: {X_train_sel.shape}")
    print(f"Forma de X_test tras feature selection: {X_test_sel.shape}")
