"""
Búsqueda de hiperparámetros de XGBoost con Optuna.

El objective evalúa cada combinación con cross-validation estratificada
sobre el set de entrenamiento (nunca sobre test), optimizando ROC-AUC.
"""

import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

RANDOM_STATE = 42


def _objective(trial: optuna.Trial, X_train, y_train, scale_pos_weight: float) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }
    model = XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    return scores.mean()


def tune_hyperparameters(X_train, y_train, n_trials: int = 50, random_state: int = RANDOM_STATE):
    """Busca los mejores hiperparámetros de XGBoost vía Optuna + CV en train.

    Devuelve (best_params, best_cv_auc). best_params ya incluye
    scale_pos_weight, listo para pasarle a XGBClassifier(**best_params).
    """
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(
        lambda trial: _objective(trial, X_train, y_train, scale_pos_weight),
        n_trials=n_trials,
    )

    best_params = dict(study.best_params)
    best_params["scale_pos_weight"] = scale_pos_weight
    return best_params, study.best_value
