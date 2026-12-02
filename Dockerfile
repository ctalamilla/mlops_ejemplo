FROM apache/airflow:2.7.1

USER root

# El repo apt de PostgreSQL para bullseye fue retirado (404): se quita para que apt-get update funcione
RUN rm -f /etc/apt/sources.list.d/pgdg.list \
    && apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

USER airflow

# Dependencias de ML instaladas en la imagen (no en cada arranque) y con versiones
# fijas para que los .pkl sean compatibles con fastapi_app / inference / graphql_app
# (scikit-learn 1.3.2, lightgbm 3.3.5) y el cliente MLflow coincida con el server (2.11.3).
# Se incluye apache-airflow==2.7.1 para que pip no actualice dependencias de Airflow.
RUN pip install --no-cache-dir \
    "apache-airflow==2.7.1" \
    "scikit-learn==1.3.2" \
    "lightgbm==3.3.5" \
    "optuna==3.6.1" \
    "mlflow==2.11.3" \
    seaborn pytest
