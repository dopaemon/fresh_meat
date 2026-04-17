from __future__ import annotations

import os
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from app.infer import FreshnessPredictor
from app.trace_store import get_trace, init_db, insert_trace

MODEL_PATH = os.getenv("MODEL_PATH", "weights/freshness_resnet18.pt")
LABELS_PATH = os.getenv("LABELS_PATH", "labels_description.json")

app = FastAPI(title="Freshness Scan API", version="0.1.0")
predictor: FreshnessPredictor | None = None


@app.on_event("startup")
def on_startup() -> None:
    global predictor
    init_db()
    if not os.path.exists(MODEL_PATH):
        print(f"[WARN] model not found: {MODEL_PATH}. Train first.")
        return
    predictor = FreshnessPredictor(MODEL_PATH, LABELS_PATH)


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "model_loaded": predictor is not None,
        "model_path": MODEL_PATH,
    }


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    product_id: str | None = Form(default=None),
    batch_id: str | None = Form(default=None),
) -> dict:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Please train and set MODEL_PATH.")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty image")

    result = predictor.predict(image_bytes)
    trace_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    record = {
        "trace_id": trace_id,
        "created_at": created_at,
        "product_id": product_id,
        "batch_id": batch_id,
        **result,
    }
    insert_trace(record)
    return record


@app.get("/trace/{trace_id}")
def read_trace(trace_id: str) -> dict:
    record = get_trace(trace_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return record
