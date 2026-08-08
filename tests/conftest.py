import pandas as pd
import pytest


@pytest.fixture
def raw_churn_df() -> pd.DataFrame:
    """DataFrame sintético con la misma forma que Churn_Modelling.csv."""
    return pd.DataFrame(
        {
            "RowNumber": range(1, 11),
            "CustomerId": range(15600000, 15600010),
            "Surname": [f"Cliente{i}" for i in range(10)],
            "CreditScore": [619, 608, 502, 699, 850, 645, 822, 376, 501, 684],
            "Geography": [
                "France",
                "Spain",
                "France",
                "France",
                "Spain",
                "Spain",
                "France",
                "Germany",
                "France",
                "France",
            ],
            "Gender": [
                "Female",
                "Female",
                "Female",
                "Female",
                "Female",
                "Male",
                "Male",
                "Female",
                "Male",
                "Male",
            ],
            "Age": [42, 41, 42, 39, 43, 44, 50, 29, 44, 27],
            "Tenure": [2, 1, 8, 1, 2, 8, 7, 4, 4, 2],
            "Balance": [
                0.0,
                83807.86,
                159660.8,
                0.0,
                125510.82,
                113755.78,
                0.0,
                115046.74,
                0.0,
                134603.88,
            ],
            "NumOfProducts": [1, 1, 3, 2, 1, 2, 2, 4, 2, 1],
            "HasCrCard": [1, 0, 1, 0, 1, 1, 1, 1, 0, 1],
            "IsActiveMember": [1, 1, 0, 0, 1, 0, 1, 0, 1, 1],
            "EstimatedSalary": [
                101348.88,
                112542.58,
                113931.57,
                93826.63,
                79084.1,
                149756.71,
                10062.8,
                119346.88,
                74940.5,
                71725.73,
            ],
            "Exited": [1, 0, 1, 0, 0, 1, 0, 1, 0, 0],
        }
    )
