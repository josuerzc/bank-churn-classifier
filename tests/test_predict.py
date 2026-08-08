import joblib
import pytest
from sklearn.linear_model import LogisticRegression

from src import predict
from src.preprocess import build_preprocessor, clean_data, split_features_target


@pytest.fixture
def trained_artifacts(tmp_path, raw_churn_df):
    """Entrena un modelo minúsculo (no XGBoost, para que el test sea rápido)
    y lo guarda como lo haría train.py, para probar predict.py de forma aislada."""
    df_clean = clean_data(raw_churn_df)
    X, y = split_features_target(df_clean)

    preprocessor = build_preprocessor()
    X_proc = preprocessor.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_proc, y)

    model_path = tmp_path / "model.joblib"
    preprocessor_path = tmp_path / "preprocessor.joblib"
    joblib.dump(model, model_path)
    joblib.dump(preprocessor, preprocessor_path)
    return model_path, preprocessor_path


def test_predict_churn_adds_expected_columns(monkeypatch, trained_artifacts, raw_churn_df):
    model_path, preprocessor_path = trained_artifacts
    monkeypatch.setattr(predict, "MODEL_PATH", model_path)
    monkeypatch.setattr(predict, "PREPROCESSOR_PATH", preprocessor_path)

    clientes_nuevos = raw_churn_df.drop(columns=["Exited"])
    resultado = predict.predict_churn(clientes_nuevos)

    assert "churn_proba" in resultado.columns
    assert "churn_pred" in resultado.columns
    assert resultado["churn_proba"].between(0, 1).all()
    assert set(resultado["churn_pred"].unique()) <= {0, 1}
    assert len(resultado) == len(clientes_nuevos)


def test_load_artifacts_raises_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(predict, "MODEL_PATH", tmp_path / "no_existe.joblib")
    monkeypatch.setattr(predict, "PREPROCESSOR_PATH", tmp_path / "tampoco.joblib")

    with pytest.raises(FileNotFoundError):
        predict.load_artifacts()
