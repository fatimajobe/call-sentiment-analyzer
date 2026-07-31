"""
API REST exposant le pipeline (endpoint principal : POST /predict).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from app.core import CallSentimentPipeline
from app.config import ALLOWED_EXTENSIONS

api = FastAPI(
    title="Call Sentiment Analyzer API",
    description="Transcrit un appel vocal (Wav2Vec 2.0) puis en analyse le sentiment (DistilCamemBERT).",
    version="1.0.0",
)

print("Chargement des modèles (première fois : peut prendre 1-2 minutes)...")
pipeline = CallSentimentPipeline()
print("Modèles prêts, API disponible.")


@api.get("/")
def index():
    return {"message": "Call Sentiment Analyzer API — documentation interactive sur /docs"}


@api.get("/health")
def health():
    return {"status": "ok"}


@api.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Reçoit un fichier .wav/.mp3 et retourne {transcription, sentiment, confidence}."""
    name = file.filename or ""
    if not name.lower().endswith(ALLOWED_EXTENSIONS):
        return JSONResponse(
            status_code=400,
            content={"error": f"Extension non supportée. Attendu : {ALLOWED_EXTENSIONS}"},
        )

    suffix = Path(name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        shutil.copyfileobj(file.file, tmp_file)
        tmp_path = tmp_file.name

    try:
        outcome = pipeline.run(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    if "error" in outcome:
        return JSONResponse(status_code=422, content=outcome)

    return outcome


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(api, host="0.0.0.0", port=8000)
