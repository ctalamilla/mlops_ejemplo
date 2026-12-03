# Predicción de polvo atmosférico en minería — Plataforma MLOps

> Documento de funcionamiento detallado. Cada sección `##` está pensada como **una diapositiva** (o un bloque de 2–3 diapositivas): empieza con un *mensaje clave* y sigue con el detalle para las notas del orador.

**Integrantes:** Cristian Patricio Salinas Talamilla (a1822) · Ezequiel Eduardo Maudet (a1812) · Marcelo Adrián Más Valdecantos (a1811) · Lucas Fajardo (a1806) · Sebastian Carreras (a1826)
**Materia:** Operaciones de Aprendizaje Automático II — UBA

---

## 1. El problema

**Mensaje clave:** anticipar los días con riesgo de polvo (PM10) en una zona minera usando solamente variables meteorológicas.

- El polvo en suspensión (material particulado PM10) es un riesgo ambiental y de salud ocupacional en minería.
- Una estación meteorológica registra a diario temperatura, viento, presión, lluvia, etc.
- El objetivo es un **clasificador binario**: para un día dado, ¿cuál es la **probabilidad** de que ocurra un evento de polvo (`clase = True`)?
- Se optimiza el **Recall**: en este dominio es más costoso *no detectar* un evento real (falso negativo) que dar una falsa alarma.

---

## 2. Los datos

**Mensaje clave:** 15 años de registros diarios, con clases desbalanceadas.

| Dato | Valor |
|---|---|
| Registros | 3.006 días |
| Período | 23-02-2008 → 08-12-2022 |
| Columnas originales | 40 |
| Clase positiva (evento de polvo) | 382 días (12,7 %) |
| Clase negativa | 2.624 días (87,3 %) |
| Split | 70 % train (2.104) / 30 % test (902), estratificado, `random_state=42` |

**Features que usa el modelo (9):**

| Feature | Significado |
|---|---|
| `TempOut` | Temperatura exterior (°C) |
| `DewPt` | Punto de rocío (°C) |
| `WSpeed` | Velocidad media del viento (km/h) |
| `WHSpeed` | Ráfaga máxima de viento (km/h) |
| `Bar` | Presión barométrica (hPa) — ~620 hPa: la estación está en altura |
| `Rain` | Precipitación (mm) |
| `ET` | Evapotranspiración (mm) |
| `WDir_deg` | Dirección del viento (grados) |
| `Date_num` | Fecha como timestamp Unix (captura estacionalidad/tendencia) |

Se excluyen `Polvo_PM10` (es la medición que define el target → evitaría *data leakage*), las direcciones en texto (`WDir`, `HWDir`) y ~27 columnas redundantes o de sensores internos.

---

## 3. Arquitectura general

**Mensaje clave:** 20+ contenedores orquestados con Docker Compose, en tres planos: **entrenamiento**, **servicio (batch/online)** y **streaming**.

```mermaid
flowchart LR
    GD[(Google Drive<br/>dataset.csv)] --> AF

    subgraph ENT[Plano de entrenamiento]
        AF[Airflow<br/>DAG] -->|datos, splits, modelos| MINIO[(MinIO<br/>bucket respaldo2)]
        AF -->|params, métricas, artefactos| MLF[MLflow<br/>Tracking]
    end

    subgraph SRV[Plano de servicio]
        FA[FastAPI REST<br/>:8000]
        GQ[GraphQL API<br/>:8010]
        ST1[Streamlit<br/>:8501] --> FA
        ST3[Streamlit GraphQL<br/>:8503] --> GQ
    end

    subgraph STR[Plano de streaming]
        PR[Producer] -->|features| K[(Kafka)]
        K --> INF[Model Inference]
        INF -->|predictions| K
        K --> ST2[Streamlit en vivo<br/>:8502]
        K --> KUI[Kafka UI<br/>:8085]
    end

    MINIO -->|best_model/*.pkl| FA
    MINIO -->|best_model/*.pkl| GQ
    MINIO -->|best_model/*.pkl| INF
    AF -->|POST /reload| FA
```

**Idea central:** MinIO (`respaldo2/best_model/`) es el **registro de modelos** compartido. Airflow publica ahí el mejor modelo con un timestamp en el nombre, y todos los consumidores (REST, GraphQL, streaming) cargan **siempre el `.pkl` subido más recientemente** (por fecha de subida en MinIO).

---

## 4. Stack tecnológico

**Mensaje clave:** herramientas estándar de la industria, una por responsabilidad.

| Responsabilidad | Herramienta |
|---|---|
| Orquestación de pipelines | Apache Airflow 2.7.1 (CeleryExecutor + Redis + PostgreSQL) |
| Almacenamiento de objetos (data lake + registro de modelos) | MinIO (compatible S3) |
| Tracking de experimentos | MLflow 2.11.3 (backend SQLite) |
| Optimización de hiperparámetros | Optuna 3.6.1 |
| Modelos | LightGBM 3.3.5, scikit-learn 1.3.2 (Random Forest, Regresión Logística, KNN) |
| API REST | FastAPI + Uvicorn |
| API GraphQL | Strawberry + FastAPI |
| Interfaz de usuario | Streamlit (×3) |
| Mensajería / streaming | Apache Kafka 7.6.1 (Confluent) + Zookeeper + Kafka UI |
| Infraestructura | Docker + Docker Compose |

---

## 5. Pipeline de entrenamiento (DAG de Airflow)

**Mensaje clave:** un solo DAG (`flujo_completo_prediccion_polvo`) lleva del dato crudo al modelo en producción en menos de un minuto.

```mermaid
flowchart LR
    A[conectar_minio] --> B[descargar_dataset] --> C[procesar_dataset_minio] --> D[split_dataset_minio] --> E[mlflow_test_run]
    E --> T1[train_lightgbm]
    E --> T2[train_randomforest]
    E --> T3[train_logisticregression]
    E --> T4[train_knn]
    E --> T5[train_lgbm_balanced]
    E --> T6[train_histgb]
    T1 & T2 & T3 & T4 & T5 & T6 --> S[seleccionar_mejor_modelo] --> R[recargar_modelo_api]
```

| # | Tarea | Qué hace | Salida |
|---|---|---|---|
| 1 | `conectar_minio` | Verifica/crea el bucket `respaldo2` | bucket listo |
| 2 | `descargar_dataset` | Descarga el CSV desde Google Drive | `respaldo2/dataset.csv` |
| 3 | `procesar_dataset_minio` | Quita columnas excluidas, imputa nulos numéricos con la media | `dataset_backup.json` |
| 4 | `split_dataset_minio` | Crea `Date_num`, elimina columnas no usadas, split 70/30 estratificado | `splits/X_train.json`, `X_test.json`, `y_train.json`, `y_test.json` |
| 5 | `mlflow_test_run` | *Smoke test* de conectividad con MLflow | run de prueba |
| 6 | `train_*` (×6, **en paralelo**) | Optuna (maximiza Recall, o F2 en los modelos balanceados) → entrena el modelo final → registra en MLflow → sube `.pkl` | `modelos/<modelo>_model.pkl` + run en MLflow |
| 7 | `seleccionar_mejor_modelo` | Busca en MLflow el run con mayor Recall entre los 6 experimentos y publica **ese** modelo | `best_model/<modelo>_<AAAAMMDD_HHMMSS>.pkl` |
| 8 | `recargar_modelo_api` | `POST /reload` a FastAPI para que tome el modelo nuevo | API actualizada |

**Por qué paralelo:** los 6 entrenamientos son independientes; con CeleryExecutor se ejecutan a la vez en el worker.

---

## 6. Entrenamiento y selección de modelos

**Mensaje clave:** 6 experimentos compiten; Optuna ajusta cada uno y MLflow decide el ganador por Recall.

| Modelo | Hiperparámetros buscados por Optuna | Preprocesamiento |
|---|---|---|
| LightGBM | `num_leaves`, `max_depth`, `learning_rate`, `feature_fraction`, `bagging_*`, `min_data_in_leaf` | — |
| Random Forest | `n_estimators`, `max_depth`, `min_samples_*`, `max_features` | — |
| Regresión Logística | `C`, `max_iter`, `solver` | `StandardScaler` dentro de un `Pipeline` |
| KNN | `n_neighbors`, `weights`, `p` | `StandardScaler` dentro de un `Pipeline` |
| **LightGBM balanceado** (exp. 5) | `num_leaves`, `max_depth`, `learning_rate`, `n_estimators`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_lambda` — 20 trials, objetivo **F2**, semilla fija | `class_weight='balanced'` |
| **HistGradientBoosting** (exp. 6, scikit-learn) | `learning_rate`, `max_iter`, `max_leaf_nodes`, `max_depth`, `min_samples_leaf`, `l2_regularization` — 20 trials, objetivo **F2**, semilla fija | `class_weight='balanced'` |

**Resultados de una ejecución real (Recall sobre test):**

| Modelo | Recall | Precisión | F1 | ROC-AUC |
|---|---|---|---|---|
| **HistGradientBoosting** 🏆 | **0,609** | 0,285 | **0,388** | **0,747** |
| LightGBM balanceado | 0,583 | 0,288 | 0,385 | 0,746 |
| LightGBM | 0,270 – 0,304 | 0,456 | 0,339 | 0,741 |
| Random Forest | 0,183 – 0,261 | — | — | — |
| KNN | 0,209 – 0,226 | — | — | 0,672 |
| Regresión Logística | 0,017 – 0,026 | — | — | — |

**Lectura:** con solo 12,7 % de positivos, los modelos originales aprenden a decir casi siempre "sin polvo". Al compensar el desbalance (`class_weight='balanced'`) el modelo detecta **más del doble de eventos reales** (Recall 0,27 → 0,58) y mejora F1 y AUC, a cambio de más falsas alarmas (precisión 0,46 → 0,29): un intercambio deseable cuando no detectar polvo es lo más costoso.

**Experimento 6 — HistGradientBoosting** (`plugins/tasks/entrenamiento_histgb.py`): gradient boosting por histogramas de scikit-learn, la misma idea que LightGBM pero sin dependencias nuevas en las imágenes (no hubo que reconstruir nada). Usa la misma receta que el experimento 5 (`class_weight='balanced'` + F2 + semilla) y lo supera apenas: detecta **70 de 115** eventos frente a 67. Cualquier modelo de scikit-learn se suma igual: un módulo en `plugins/tasks/`, una tarea en el DAG y el nombre del experimento en `seleccionar_mejor_modelo` (artefacto `<nombre>_model`).

**Por qué F2 y no Recall puro en Optuna:** optimizar sólo Recall con clases balanceadas lleva a marcar todos los días como polvo (Recall = 1, modelo inútil). F2 prioriza Recall pero sigue penalizando las falsas alarmas.

**Qué se registra en MLflow por run:** hiperparámetros óptimos, métrica `recall` (KNN además `accuracy` y `roc_auc`) y el modelo serializado como artefacto.

---

## 7. Registro y versionado de modelos

**Mensaje clave:** cada modelo publicado es inmutable y trazable.

- **Nombre con timestamp:** `best_model/lgbm_balanced_20261202_173922.pkl` (tipo de modelo + fecha).
- **"El último" = el de fecha de subida más reciente** en MinIO (`LastModified`), no el último en orden alfabético: con distintos tipos de modelo el orden alfabético falla (`lgbm_balanced_…` < `lightgbm_…` aunque sea más nuevo).
- **Trazabilidad:** el `.pkl` publicado se descarga **del artefacto MLflow del run ganador** (`runs:/<run_id>/<modelo>_model`), por lo que el modelo en producción es exactamente el que tiene la métrica reportada.
- **Rollback:** basta borrar el `.pkl` más reciente de `best_model/` y recargar los servicios (o volver a subir uno anterior: pasa a ser el más reciente).
- **Los modelos incluyen su preprocesamiento** (Pipeline con scaler cuando corresponde): los servicios reciben los datos crudos.

---

## 8. Servicio online: API REST (FastAPI)

**Mensaje clave:** predicción individual o por lote vía HTTP, con recarga del modelo en caliente.

| Método | Endpoint | Uso |
|---|---|---|
| POST | `/predict` | Un registro → `{"probability": 0.2579}` |
| POST | `/predict_batch` | Lista de registros → `{"predictions": [{"date": "01-04-2025", "probability": 0.2579}, ...]}` |
| POST | `/reload` | Recarga el `.pkl` más reciente de MinIO |
| GET | `/model_info` | Qué modelo está sirviendo la API ahora (archivo, tipo, features) |
| GET | `/docs` | Swagger UI interactivo |

**Ejemplo de request:**

```json
{
  "TempOut": 10.5, "DewPt": -3.2, "WSpeed": 5.7, "WHSpeed": 30.0,
  "Bar": 622.1, "Rain": 0.0, "ET": 4.2, "WDir_deg": 154.5, "Date_num": 1743465600.0
}
```

**Detalles de implementación:**
- Validación de entrada con **Pydantic** (tipos y campos obligatorios → error 422 si falta algo).
- *Lazy loading*: si no hay modelo cargado, lo busca en MinIO en la primera request.
- Alinea y ordena las columnas según las features con las que se entrenó el modelo.
- En `/predict_batch` convierte `Date_num` a fecha legible `dd-mm-aaaa`.

---

## 9. Servicio online: API GraphQL

**Mensaje clave:** la misma lógica expuesta como GraphQL, con *self-test* automático al arrancar.

| Operación | Tipo | Descripción |
|---|---|---|
| `modelInfo` | Query | Timestamp del modelo, features, si está cargado |
| `predict(weatherData)` | Mutation | Predicción individual |
| `predictBatch(weatherDataList)` | Mutation | Predicción por lote |
| `reloadModel` | Mutation | Recarga desde MinIO |

```graphql
mutation {
  predict(weatherData: {
    TempOut: 10.5, DewPt: -3.2, WSpeed: 5.7, WHSpeed: 30,
    Bar: 622.1, Rain: 0, ET: 4.2, WDirDeg: 154.5, DateNum: 1743465600
  }) { probability }
}
```

- Endpoint: `http://localhost:8010/graphql` (incluye el playground GraphiQL) · salud: `/health`.
- Al iniciar, `entrypoint.sh` ejecuta `test_graphql.sh` (reload, modelInfo, predict, predictBatch). Si falla, el contenedor se reinicia → **el servicio solo queda arriba si funciona de punta a punta**.

**¿Por qué GraphQL además de REST?** el cliente pide exactamente los campos que necesita y obtiene metadatos del modelo y predicciones con un solo endpoint tipado.

---

## 10. Interfaces de usuario (Streamlit)

**Mensaje clave:** tres aplicaciones web para usuarios no técnicos.

| App | Puerto | Backend | Funcionalidad |
|---|---|---|---|
| Streamlit | 8501 | FastAPI | Modo **manual** (formulario) y modo **batch** (subir CSV → probabilidad por fecha) |
| Streamlit GraphQL | 8503 | GraphQL | Lo mismo vía GraphQL + panel con información del modelo cargado |
| Streamlit en vivo | 8502 | Kafka (`predictions`) | Tabla y gráfico de predicciones actualizados en tiempo real |

Archivo de prueba para el modo batch: `streamlit_app/data.csv` (27 días de abril 2025).

---

## 11. Streaming en tiempo real (Kafka)

**Mensaje clave:** las predicciones también se generan evento a evento, sin esperar un batch.

```mermaid
sequenceDiagram
    participant P as data-producer
    participant F as tópico features
    participant I as model-inference
    participant M as MinIO
    participant O as tópico predictions
    participant S as Streamlit en vivo

    I->>M: carga best_model más reciente (re-chequea cada 30 s)
    loop 2 eventos por segundo
        P->>F: {TempOut, DewPt, ..., Date_num, ts}
        F->>I: consume (group model-inference)
        I->>I: predict_proba
        I->>O: {ts, features, prediction}
        O->>S: consume y grafica
    end
```

| Servicio | Rol |
|---|---|
| `data-producer` | Simula una estación meteorológica: genera ~2 eventos/s con valores aleatorios realistas y los publica en `features` |
| `model-inference` | Consume `features`, predice con el modelo de MinIO y publica en `predictions`. **Detecta modelos nuevos automáticamente** cada 30 s (sin reiniciar) |
| `streamlit-kafka` | Consume `predictions` y muestra tabla, gráfico y estadísticas en vivo |
| `consumer-smoke` | Prueba de conectividad: publica predicciones *dummy* en un tópico aparte (`predictions_smoke`) |
| `model-test` | Job de única ejecución: lee las últimas 10 muestras de `features`, las predice y valida la integración Kafka + MinIO |
| `kafka-ui` | Consola web para inspeccionar brokers, tópicos, mensajes y consumer groups |

| Tópico | Contenido |
|---|---|
| `features` | Datos meteorológicos listos para el modelo |
| `predictions` | Features + probabilidad predicha por el modelo real |
| `predictions_smoke` | Salida dummy del smoke test (aislada de las predicciones reales) |

---

## 12. Ciclo de vida completo de un modelo

**Mensaje clave:** un solo disparo del DAG actualiza todos los canales de servicio.

1. Se dispara el DAG (manual desde la UI de Airflow o por CLI).
2. Se entrenan y evalúan 5 modelos → MLflow registra todo.
3. Se publica el ganador en `best_model/` con timestamp nuevo.
4. **FastAPI** lo recarga de inmediato (`POST /reload` desde el DAG).
5. **model-inference** (Kafka) lo detecta solo en ≤ 30 s.
6. **GraphQL** lo toma con la mutation `reloadModel` o al reiniciar.
7. Las tres UIs muestran predicciones del modelo nuevo.

Verificado: tras re-ejecutar el DAG, los tres servicios pasaron a `lgbm_balanced_20261202_173922.pkl` sin reiniciar ningún contenedor (ver sección 13).

---

## 13. Demo: cambio de modelo en caliente

**Mensaje clave:** se agregó un experimento nuevo al DAG y el modelo ganador reemplazó al anterior en REST, GraphQL y streaming **sin reiniciar ni reconstruir ningún contenedor**.

**Qué se cambió (sólo código del pipeline, montado como volumen en Airflow):**
1. Nuevo módulo `plugins/tasks/entrenamiento_balanceado.py` → experimento `lgbm_balanced_experiment`.
2. Nueva tarea `train_lgbm_balanced` en el DAG, en paralelo con las otras cuatro.
3. `seleccionar_mejor_modelo` incluye el nuevo experimento en la competencia.

**Secuencia del demo:**

```mermaid
sequenceDiagram
    participant Dev as Equipo
    participant AF as Airflow
    participant MF as MLflow
    participant MI as MinIO best_model/
    participant API as FastAPI / GraphQL
    participant INF as Kafka inference

    Dev->>AF: guarda el DAG con el experimento 5
    AF->>AF: el scheduler re-parsea el DAG (~5-30 s)
    Dev->>AF: dispara el DAG
    AF->>MF: 5 runs con métricas
    AF->>MF: elige el mayor Recall (lgbm_balanced)
    AF->>MI: publica lgbm_balanced_<timestamp>.pkl
    AF->>API: POST /reload
    INF->>MI: detecta el modelo nuevo (≤ 30 s)
```

**Resultado medido** (`scripts/demo_cambio_en_caliente.py`, envía los 902 días del set de test a `/predict_batch`):

| | ANTES (`lightgbm`) | DESPUÉS (`lgbm_balanced`) |
|---|---|---|
| Eventos de polvo detectados | 31 de 115 | **67 de 115** |
| Recall | 0,270 | **0,583** |
| Precisión | 0,456 | 0,288 |
| F1 | 0,339 | **0,385** |
| Prob. media en días con polvo real | 0,292 | **0,533** |
| Streaming: prob. media de los últimos 60 eventos | 0,054 | 0,342 |

**Prueba de que fue en caliente:** el DAG arrancó a las 17:38:52 UTC; FastAPI, GraphQL, inference, scheduler y worker estaban levantados desde antes y con `RestartCount = 0`.

**Cómo reproducirlo en vivo:**

```bash
# 1. Estado ANTES
curl -s localhost:8000/model_info
docker compose exec -T fastapi_app python - < scripts/demo_cambio_en_caliente.py

# 2. Disparar el DAG (o botón "Trigger" en la UI de Airflow)
docker compose exec airflow-scheduler airflow dags trigger flujo_completo_prediccion_polvo

# 3. Estado DESPUÉS (FastAPI se recarga desde el DAG; inference en ≤ 30 s)
curl -s localhost:8000/model_info
docker compose exec -T fastapi_app python - < scripts/demo_cambio_en_caliente.py
docker compose logs model-inference | grep "Modelo cargado" | tail -1
```

En pantalla: MLflow (5001) muestra el nuevo experimento ganando; Streamlit en vivo (8502) muestra cómo suben las probabilidades en el gráfico.

---

## 14. Accesos a los microservicios

| Servicio | URL | Credenciales |
|---|---|---|
| Airflow | http://localhost:8080 | `airflow` / `airflow` |
| MinIO Console | http://localhost:9001 | `minio_admin` / `minio_admin` |
| MinIO API (S3) | http://localhost:9000 | `minio_admin` / `minio_admin` |
| MLflow | http://localhost:5001 | — |
| FastAPI (Swagger) | http://localhost:8000/docs | — |
| GraphQL (GraphiQL) | http://localhost:8010/graphql | — |
| GraphQL health | http://localhost:8010/health | — |
| Streamlit (REST) | http://localhost:8501 | — |
| Streamlit en vivo (Kafka) | http://localhost:8502 | — |
| Streamlit (GraphQL) | http://localhost:8503 | — |
| Kafka UI | http://localhost:8085 | — |
| Kafka (desde el host) | `localhost:29092` | — |
| PostgreSQL (Airflow) | `localhost:5432` | `airflow` / `airflow` |

---

## 15. Cómo levantarlo

```bash
# 1. Archivo de entorno (requerido por docker-compose)
echo "AIRFLOW_UID=50000" > .env

# 2. Construir y levantar (~8 GB de RAM asignados a Docker)
docker compose up --build -d

# 3. Disparar el pipeline
docker compose exec airflow-scheduler airflow dags unpause flujo_completo_prediccion_polvo
docker compose exec airflow-scheduler airflow dags trigger flujo_completo_prediccion_polvo

# 4. Ver el streaming
docker compose logs -f model-inference
```

Al primer arranque `graphql_api` y `model-test` fallan hasta que existe un modelo (comportamiento esperado): `graphql_api` se recupera solo; `model-test` se re-ejecuta con `docker compose up model-test`.

---

## 16. Cómo testear las APIs y las predicciones

**Mensaje clave:** cada canal de servicio se puede probar de forma independiente, desde el navegador o desde la terminal, y hay un script que mide la calidad del modelo servido contra datos reales.

> Las probabilidades de los ejemplos corresponden al modelo `lgbm_balanced`; con otro modelo los valores cambian, pero el formato es el mismo.

### 16.1 Checklist rápido (todo el sistema en 1 minuto)

| # | Qué se prueba | Comando | Resultado esperado |
|---|---|---|---|
| 1 | FastAPI arriba y modelo cargado | `curl -s localhost:8000/model_info` | `"model": "best_model/....pkl"` |
| 2 | Predicción REST | ver 16.2 | `{"probability": ...}` entre 0 y 1 |
| 3 | GraphQL arriba y modelo cargado | `curl -s localhost:8010/health` | `"model_loaded": true` |
| 4 | Suite de tests GraphQL | `docker compose exec -T graphql_api /app/test_graphql.sh` | `✅ todas las pruebas pasaron` |
| 5 | Calidad del modelo servido | `docker compose exec -T fastapi_app python - < scripts/demo_cambio_en_caliente.py` | Recall / Precisión / F1 sobre 902 días |
| 6 | Streaming Kafka | `docker compose logs --tail 3 model-inference` | líneas `-> predictions ... y=0.xx` |
| 7 | Integración Kafka + MinIO | `docker compose up model-test && docker compose logs model-test` | `✅ Test Kafka+MinIO OK.` |

### 16.2 API REST (FastAPI)

**Desde el navegador (Swagger):**
1. Abrir http://localhost:8000/docs.
2. Desplegar `POST /predict` → **Try it out**.
3. Pegar el JSON de ejemplo y presionar **Execute**.
4. Ver el código `200` y la probabilidad en **Response body**.

**Desde la terminal:**

```bash
# ¿Qué modelo está sirviendo?
curl -s localhost:8000/model_info
# {"model":"best_model/lgbm_balanced_20261202_195711.pkl","type":"LGBMClassifier","features":["TempOut",...]}

# Predicción de un día
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "TempOut": 10.5, "DewPt": -3.2, "WSpeed": 5.7, "WHSpeed": 30.0, "Bar": 622.1,
  "Rain": 0.0, "ET": 4.2, "WDir_deg": 154.5, "Date_num": 1743465600.0}'
# {"probability":0.5286}

# Predicción de varios días
curl -s -X POST localhost:8000/predict_batch -H 'Content-Type: application/json' -d '[
  {"TempOut":10.5,"DewPt":-3.2,"WSpeed":5.7,"WHSpeed":30.0,"Bar":622.1,"Rain":0.0,"ET":4.2,"WDir_deg":154.5,"Date_num":1743465600.0},
  {"TempOut":9.8,"DewPt":-2.1,"WSpeed":6.0,"WHSpeed":35.0,"Bar":621.5,"Rain":0.0,"ET":4.5,"WDir_deg":120.5,"Date_num":1743552000.0}]'
# {"predictions":[{"date":"01-04-2025","probability":0.5286},{"date":"02-04-2025","probability":0.5172}]}

# Forzar la recarga del último modelo de MinIO
curl -s -X POST localhost:8000/reload
# {"status":"🔁 Modelo recargado manualmente"}
```

**Prueba negativa (validación de entrada):** si falta un campo, Pydantic responde `422` indicando cuál:

```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"TempOut": 10.5}'
# {"detail":[{"type":"missing","loc":["body","DewPt"],"msg":"Field required",...}, ...]}
```

**Tip para generar `Date_num`** (timestamp Unix de una fecha): `date -j -u -f "%Y-%m-%d %H:%M:%S" "2025-04-01 00:00:00" +%s` en macOS, o `date -u -d 2025-04-01 +%s` en Linux → `1743465600`.

**Cómo interpretar la salida:** `probability` es la probabilidad de evento de polvo para ese día. El modelo se evaluó con umbral 0,5: `≥ 0,5` → se predice polvo.

### 16.3 API GraphQL

**Desde el navegador (GraphiQL):** abrir http://localhost:8010/graphql, pegar la operación en el panel izquierdo y ejecutar con ▶.

```graphql
# Información del modelo
{ modelInfo { timestamp isLoaded features } }

# Predicción individual
mutation {
  predict(weatherData: {
    TempOut: 10.5, DewPt: -3.2, WSpeed: 5.7, WHSpeed: 30, Bar: 622.1,
    Rain: 0, ET: 4.2, WDirDeg: 154.5, DateNum: 1743465600
  }) { probability }
}

# Predicción por lote
mutation {
  predictBatch(weatherDataList: [
    {TempOut: 10.5, DewPt: -3.2, WSpeed: 5.7, WHSpeed: 30, Bar: 622.1, Rain: 0, ET: 4.2, WDirDeg: 154.5, DateNum: 1743465600},
    {TempOut: 9.8,  DewPt: -2.1, WSpeed: 6.0, WHSpeed: 35, Bar: 621.5, Rain: 0, ET: 4.5, WDirDeg: 120.5, DateNum: 1743552000}
  ]) { predictions { date probability } }
}

# Recargar el último modelo
mutation { reloadModel { status } }
```

> En GraphQL los campos `WDir_deg` y `Date_num` se escriben en *camelCase*: `WDirDeg` y `DateNum`.

**Desde la terminal:**

```bash
curl -s -X POST localhost:8010/graphql -H 'Content-Type: application/json' \
  -d '{"query":"mutation { predict(weatherData: {TempOut: 10.5, DewPt: -3.2, WSpeed: 5.7, WHSpeed: 30, Bar: 622.1, Rain: 0, ET: 4.2, WDirDeg: 154.5, DateNum: 1743465600}) { probability } }"}'
# {"data": {"predict": {"probability": 0.5286}}}

# Suite automática (reloadModel, modelInfo, predict, predictBatch)
docker compose exec -T graphql_api /app/test_graphql.sh
# [test] reloadModel...
# [test] modelInfo...
# [test] predict (1 registro)...
# [test] predictBatch (2 registros)...
# [test] ✅ todas las pruebas pasaron
```

> GraphQL **no** recibe el aviso de recarga del DAG (sólo FastAPI lo recibe): después de entrenar, ejecutar `reloadModel` (o la suite de tests, que lo incluye) para que tome el modelo nuevo. **Consistencia REST ↔ GraphQL:** con el mismo modelo, ambas APIs deben devolver exactamente la misma probabilidad para la misma entrada (0,5286 en el ejemplo).

### 16.4 Evaluar la calidad del modelo servido (con etiquetas reales)

Las pruebas anteriores verifican que la API *responde*; este script verifica que *predice bien*. Toma el set de test desde MinIO (902 días con su etiqueta real), lo envía a `/predict_batch` y compara:

```bash
docker compose exec -T fastapi_app python - < scripts/demo_cambio_en_caliente.py
```

```
==============================================================
 Modelo servido por FastAPI : best_model/lgbm_balanced_20261202_173922.pkl
 Set de test                : 902 días, 115 con evento de polvo
--------------------------------------------------------------
 Eventos de polvo detectados: 67 de 115   (Recall    = 0.583)
 Falsas alarmas             : 166              (Precisión = 0.288)
 F1                         : 0.385
 Prob. media en días con polvo reales: 0.533
==============================================================
```

El Recall que reporta debe coincidir con el que muestra MLflow para el run ganador: así se comprueba que el modelo en producción es el que se seleccionó.

### 16.5 Interfaces Streamlit

| App | Prueba manual | Prueba batch |
|---|---|---|
| http://localhost:8501 (REST) | Modo **Manual** → completar el formulario → **🔮 Predecir** | Modo **Batch (CSV)** → subir `streamlit_app/data.csv` → **🔮 Predecir en batch** → 27 predicciones (1 a 27 de abril de 2025) |
| http://localhost:8503 (GraphQL) | Igual, vía GraphQL; el panel lateral muestra el modelo cargado | Subir `streamlit_app_ql/data.csv` |

### 16.6 Predicciones en streaming (Kafka)

```bash
# Predicciones que genera el servicio de inferencia (en vivo)
docker compose logs -f model-inference
# [inference] Modelo cargado: best_model/lgbm_balanced_....pkl
# [inference] -> predictions  ts=1796233120.17 y=0.361887

# Leer 5 mensajes del tópico de salida
docker compose exec kafka kafka-console-consumer --bootstrap-server kafka:9092 \
  --topic predictions --max-messages 5
# {"ts": ..., "features": {"TempOut": 19.47, ...}, "prediction": 0.0397}

# ¿El consumidor está al día? (LAG cercano a 0)
docker compose exec kafka kafka-consumer-groups --bootstrap-server kafka:9092 \
  --describe --group model-inference

# Test de integración Kafka + MinIO: predice las últimas 10 muestras de "features"
docker compose up model-test && docker compose logs model-test
# 📦 Último modelo encontrado: best_model/lgbm_balanced_....pkl
#   #00 ts=...  proba_pos=0.3618
#   ...
# ✅ Test Kafka+MinIO OK.
```

Visualmente: **Kafka UI** (http://localhost:8085) → *Topics* → `predictions` → *Messages*; y **Streamlit en vivo** (http://localhost:8502), donde el gráfico se actualiza solo.

### 16.7 Errores frecuentes

| Síntoma | Causa | Solución |
|---|---|---|
| `422 Field required` | Falta un campo o tiene otro nombre (p. ej. `DewPt_` en vez de `DewPt`) | Enviar los 9 campos con los nombres exactos |
| `Internal Server Error` en `/predict` y `model_info` con `"model": null` | Todavía no hay modelo en `best_model/` | Ejecutar el DAG en Airflow |
| GraphQL devuelve un modelo viejo | GraphQL no recibe el aviso de recarga | `mutation { reloadModel { status } }` |
| `graphql_api` se reinicia en loop al primer arranque | Su test de inicio exige un modelo cargado | Normal antes del primer DAG; se recupera solo |
| `model-test` termina con `NoSuchBucket` | Se ejecutó antes del primer DAG | Ejecutar el DAG y luego `docker compose up model-test` |
| El streaming no muestra predicciones tras reiniciar `model-inference` | Rebalanceo del consumer group de Kafka (~45 s) | Esperar un minuto |

---

## 17. Buenas prácticas MLOps aplicadas

**Mensaje clave:** el proyecto cubre el ciclo completo datos → modelo → servicio → monitoreo.

- **Orquestación reproducible:** todo el pipeline es código (DAG versionado en git).
- **Tracking de experimentos:** cada entrenamiento queda registrado con parámetros, métricas y artefacto.
- **Optimización automática de hiperparámetros** con Optuna.
- **Selección automática del modelo** por una métrica de negocio (Recall).
- **Registro de modelos versionado** por timestamp en almacenamiento de objetos.
- **Despliegue sin downtime:** recarga del modelo en caliente en todos los servicios.
- **Múltiples patrones de servicio:** REST, GraphQL, batch y streaming.
- **Contenerización total** y versiones de librerías fijadas → el mismo `.pkl` funciona en todos los servicios.
- **Pruebas automáticas de integración:** `mlflow_test_run`, *self-test* de GraphQL, `model-test`, `consumer-smoke`.

---

## 18. Limitaciones y trabajo futuro

**Mensaje clave:** la plataforma está completa; el siguiente salto de valor está en el modelo y en el monitoreo.

- **Mejorar el modelo:** el desbalance ya se atacó (Recall 0,58); siguientes pasos: ajustar el umbral de decisión, agregar features temporales (lags, promedios móviles, estación del año), validación cruzada temporal y un set de validación separado del de test (hoy Optuna y la selección usan el mismo test).
- **Reproducibilidad de Optuna:** sólo los experimentos 5 y 6 fijan la semilla; en los otros cuatro cada ejecución produce modelos distintos y puede haber empates de Recall.
- **Datos del producer:** simula presión a nivel del mar (~1013 hPa) mientras la estación real está en altura (~620 hPa) → conviene reproducir datos históricos reales.
- **Datos actuales reales:** las tareas `predict_datos_actuales` y `test_fastapi_endpoints` (API de la estación tca-ssrm.com) están desactivadas; requieren credenciales `TCA_SSRM_USER` / `TCA_SSRM_PSWD`.
- **Monitoreo:** agregar detección de *data drift* y alertas, y usar el MLflow Model Registry (stages Staging/Production) en lugar de la convención por timestamp.
- **Seguridad:** las credenciales están en texto plano en `docker-compose.yaml`; pasarlas a secretos/variables de entorno.
- **Programación:** el DAG es de ejecución manual (`schedule_interval=None`); podría re-entrenarse periódicamente.
