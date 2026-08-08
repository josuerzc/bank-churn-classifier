import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

from src.preprocess import (
    COLUMNS_TO_DROP,
    build_preprocessor,
    build_selector,
    clean_data,
    compute_vif,
    split_features_target,
)


def test_clean_data_drops_id_columns(raw_churn_df):
    df_clean = clean_data(raw_churn_df)
    for col in COLUMNS_TO_DROP:
        assert col not in df_clean.columns


def test_clean_data_adds_tiene_balance(raw_churn_df):
    df_clean = clean_data(raw_churn_df)
    assert "TieneBalance" in df_clean.columns
    assert (df_clean["TieneBalance"] == (raw_churn_df["Balance"] > 0).astype(int)).all()


def test_clean_data_does_not_mutate_input(raw_churn_df):
    original = raw_churn_df.copy()
    clean_data(raw_churn_df)
    pd.testing.assert_frame_equal(raw_churn_df, original)


def test_split_features_target(raw_churn_df):
    df_clean = clean_data(raw_churn_df)
    X, y = split_features_target(df_clean)
    assert "Exited" not in X.columns
    assert y.name == "Exited"
    assert len(X) == len(y) == len(raw_churn_df)


def test_build_preprocessor_output_shape(raw_churn_df):
    df_clean = clean_data(raw_churn_df)
    X, _ = split_features_target(df_clean)

    preprocessor = build_preprocessor()
    X_proc = preprocessor.fit_transform(X)

    assert X_proc.shape[0] == len(X)
    assert X_proc.shape[1] == len(preprocessor.get_feature_names_out())


def test_build_preprocessor_handles_unseen_category(raw_churn_df):
    df_clean = clean_data(raw_churn_df)
    X, _ = split_features_target(df_clean)

    # Entrena sin ver "Germany", luego transforma un registro que sí lo tiene.
    X_train = X[X["Geography"] != "Germany"]
    X_with_unseen = X[X["Geography"] == "Germany"]

    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    # No debe lanzar error gracias a handle_unknown="ignore".
    preprocessor.transform(X_with_unseen)


def test_compute_vif_returns_sorted_df(raw_churn_df):
    df_clean = clean_data(raw_churn_df)
    X, _ = split_features_target(df_clean)
    numeric_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]

    vif_df = compute_vif(X, numeric_cols)

    assert list(vif_df.columns) == ["feature", "VIF"]
    assert set(vif_df["feature"]) == set(numeric_cols)
    assert vif_df["VIF"].is_monotonic_decreasing


def test_build_selector_returns_selectfrommodel():
    selector = build_selector()
    assert isinstance(selector, SelectFromModel)
    assert isinstance(selector.estimator, RandomForestClassifier)
