"""
Demo de cambio en caliente: evalúa el modelo que está sirviendo FastAPI AHORA,
enviando el set de test (desde MinIO) a /predict_batch y comparando con las etiquetas reales.

Uso (no requiere Python en el host; corre dentro del contenedor de FastAPI):
    docker compose exec -T fastapi_app python - < scripts/demo_cambio_en_caliente.py
"""
import io, json, os, urllib.request
import boto3
import pandas as pd

API = "http://localhost:8000"
s3 = boto3.client(
    "s3",
    endpoint_url=f"http://{os.getenv('MINIO_ENDPOINT', 'minio:9000')}",
    aws_access_key_id=os.getenv("MINIO_ACCESS_KEY", "minio_admin"),
    aws_secret_access_key=os.getenv("MINIO_SECRET_KEY", "minio_admin"),
)

def leer(key, **kw):
    return pd.read_json(io.BytesIO(s3.get_object(Bucket="respaldo2", Key=key)["Body"].read()), **kw)

def http(path, body=None):
    req = urllib.request.Request(
        API + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)

info = http("/model_info")
X = leer("splits/X_test.json")
y = leer("splits/y_test.json", typ="series").astype(int).values
proba = [p["probability"] for p in http("/predict_batch", X.to_dict(orient="records"))["predictions"]]
pred = [int(p >= 0.5) for p in proba]

tp = sum(1 for a, b in zip(y, pred) if a == 1 and b == 1)
fp = sum(1 for a, b in zip(y, pred) if a == 0 and b == 1)
fn = sum(1 for a, b in zip(y, pred) if a == 1 and b == 0)
recall = tp / (tp + fn) if tp + fn else 0.0
precision = tp / (tp + fp) if tp + fp else 0.0
f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
prob_pos = sum(p for p, t in zip(proba, y) if t == 1) / max(1, sum(y))

print("=" * 62)
print(f" Modelo servido por FastAPI : {info['model']}")
print(f" Set de test                : {len(y)} días, {int(sum(y))} con evento de polvo")
print("-" * 62)
print(f" Eventos de polvo detectados: {tp} de {tp + fn}   (Recall    = {recall:.3f})")
print(f" Falsas alarmas             : {fp}              (Precisión = {precision:.3f})")
print(f" F1                         : {f1:.3f}")
print(f" Prob. media en días con polvo reales: {prob_pos:.3f}")
print("=" * 62)
