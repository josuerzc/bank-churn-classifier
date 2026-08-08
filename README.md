# Bank Customer Churn Classifier

Proyecto de aprendizaje: un clasificador que predice si un cliente de un banco
va a abandonar el banco (churn) o no, basado en el dataset clásico de Kaggle
"Bank Customer Churn" (`Churn_Modelling.csv`).

Usado como proyecto real para practicar Git y GitHub a fondo (branches,
pull requests, resolución de conflictos, GitHub Actions).

## Dataset

Descarga `Churn_Modelling.csv` desde Kaggle y colócalo en `data/`.
Columnas principales:

- `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`,
  `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`
- `Exited` — variable objetivo (1 = el cliente se fue, 0 = se quedó)

## Estructura

- `data/` — datasets (no se sube a Git, ver `.gitignore`)
- `notebooks/` — exploración y experimentos
- `src/` — código reutilizable (carga de datos, limpieza, entrenamiento)
- `requirements.txt` — dependencias del proyecto

## Cómo correrlo

```bash
python -m venv venv
source venv/bin/activate  # en Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

`src/` es un paquete de Python, así que sus módulos se ejecutan con `-m`
desde la raíz del repo (no `python src/train.py`):

```bash
python -m src.train              # entrena y guarda modelo/preprocesador/métricas
python -m src.predict clientes.csv  # predice churn para clientes nuevos
```

## Desarrollo (tests y lint)

```bash
pip install -r requirements-dev.txt
pytest              # corre la suite de tests
ruff check .        # lint
ruff format .       # formateo
pre-commit install  # corre ruff automáticamente antes de cada commit
```

Un workflow de GitHub Actions (`.github/workflows/ci.yml`) corre `ruff` y
`pytest` automáticamente en cada push/PR a `main`.

## Nota sobre desbalance de clases

El churn suele ser un evento minoritario (pocos clientes se van comparado
con los que se quedan). Este proyecto es buena excusa para aprender técnicas
como class weighting o SMOTE (ver `imbalanced-learn` en requirements.txt).
