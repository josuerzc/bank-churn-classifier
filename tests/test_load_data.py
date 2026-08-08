import pandas as pd

from src.load_data import download_if_missing, load_churn_data


def test_download_if_missing_skips_download_when_file_exists(tmp_path, monkeypatch):
    csv_path = tmp_path / "Churn_Modelling.csv"
    csv_path.write_text("a,b\n1,2\n")

    def fail_if_called(*args, **kwargs):
        raise AssertionError("kagglehub no debería llamarse si el CSV ya existe")

    monkeypatch.setattr("src.load_data.kagglehub.dataset_download", fail_if_called)

    result = download_if_missing(csv_path)

    assert result == csv_path


def test_load_churn_data_reads_existing_csv(tmp_path, monkeypatch, raw_churn_df):
    csv_path = tmp_path / "Churn_Modelling.csv"
    raw_churn_df.to_csv(csv_path, index=False)

    df = load_churn_data(csv_path)

    pd.testing.assert_frame_equal(df, raw_churn_df)
