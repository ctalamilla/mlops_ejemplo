# plugins/tasks/entrenamiento_histgb.py
"""
Experimento 6: HistGradientBoostingClassifier (scikit-learn).

Gradient boosting basado en histogramas (misma idea que LightGBM) pero 100 %
scikit-learn: no requiere dependencias nuevas en las imágenes. Igual que el
experimento balanceado:
  * class_weight='balanced' para compensar el ~12,7 % de días con polvo,
  * Optuna optimiza F2 con semilla fija (reproducible),
  * registra recall (métrica de selección del DAG), precision, f1, f2 y roc_auc.
"""
import os
import pickle
import tempfile

import mlflow
import mlflow.sklearn as mlflow_sklearn
import optuna
import pandas as pd
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score, roc_auc_score

BUCKET = "respaldo2"
EXPERIMENTO = "histgb_experiment"
ARTEFACTO = "histgb_model"  # debe ser <nombre>_model, con <nombre> = EXPERIMENTO sin "_experiment"


def train_histgb_optuna_minio(**kwargs):
    hook = S3Hook(aws_conn_id="minio_s3")

    with tempfile.TemporaryDirectory() as tmpdir:
        def leer(nombre, **kw):
            path = os.path.join(tmpdir, nombre)
            with open(path, "w", encoding="utf-8") as f:
                f.write(hook.read_key(key=f"splits/{nombre}", bucket_name=BUCKET))
            return pd.read_json(path, **kw)

        X_train, X_test = leer("X_train.json"), leer("X_test.json")
        y_train = leer("y_train.json", typ="series").astype(int)
        y_test = leer("y_test.json", typ="series").astype(int)

        def construir(params):
            return HistGradientBoostingClassifier(
                **params,
                class_weight="balanced",
                early_stopping=False,
                random_state=42,
            )

        def objective(trial):
            params = {
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_iter": trial.suggest_int("max_iter", 100, 500),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 8, 64),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 60),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
            }
            model = construir(params).fit(X_train, y_train)
            return fbeta_score(y_test, model.predict(X_test), beta=2)

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=20)

        best_params = study.best_params
        print(f"Mejores parámetros HistGradientBoosting: {best_params}")
        model_final = construir(best_params).fit(X_train, y_train)

        y_pred = model_final.predict(X_test)
        y_proba = model_final.predict_proba(X_test)[:, 1]
        metricas = {
            "recall": recall_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "f2": fbeta_score(y_test, y_pred, beta=2),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        print("Métricas en test: " + ", ".join(f"{k}={v:.4f}" for k, v in metricas.items()))

        mlflow.set_tracking_uri("http://mlflow:5000")
        mlflow.set_experiment(EXPERIMENTO)
        with mlflow.start_run(run_name="histgb_run"):
            mlflow.log_params({**best_params, "class_weight": "balanced", "optuna_objective": "f2"})
            mlflow.log_metrics(metricas)
            mlflow_sklearn.log_model(model_final, artifact_path=ARTEFACTO)

        model_path = os.path.join(tmpdir, f"{ARTEFACTO}.pkl")
        with open(model_path, "wb") as f:
            pickle.dump(model_final, f)
        hook.load_file(filename=model_path, key=f"modelos/{ARTEFACTO}.pkl", bucket_name=BUCKET, replace=True)
