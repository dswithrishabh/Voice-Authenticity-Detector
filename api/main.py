"""
FastAPI backend for Voice Authenticity Detection.
Scalable REST API for production deployments.
"""

import io
import tempfile
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

# Initialize pipeline at startup
pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        from src.pipeline import VoiceAuthenticityPipeline
        pipeline = VoiceAuthenticityPipeline()
    return pipeline


app = FastAPI(
    title="Voice Authenticity Detection API",
    description="REST API for detecting human vs AI-generated voice",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    human_probability: float
    ai_probability: float
    explanations: List[dict]


class BatchItem(BaseModel):
    filename: str
    label: str
    confidence: float
    human_probability: float
    ai_probability: float


class BatchResponse(BaseModel):
    results: List[BatchItem]
    total: int


@app.get("/")
def root():
    return {"status": "ok", "service": "Voice Authenticity Detection API"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/analyze", response_model=PredictionResponse)
async def analyze_audio(file: UploadFile = File(...)):
    """Analyze single audio file."""
    if not file.filename.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
        raise HTTPException(400, "Unsupported format. Use WAV, MP3, FLAC, or OGG.")

    data = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename).suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        pipe = get_pipeline()
        result = pipe.analyze(audio_path=tmp_path)
        return PredictionResponse(
            label=result.label,
            confidence=result.confidence,
            human_probability=result.probabilities.get("human", 0),
            ai_probability=result.probabilities.get("ai", 0),
            explanations=[
                {
                    "feature": e.feature_name,
                    "value": e.value,
                    "interpretation": e.interpretation,
                    "contribution": e.contribution,
                }
                for e in result.explanations
            ],
        )
    except Exception as e:
        raise HTTPException(500, str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/analyze/batch", response_model=BatchResponse)
async def analyze_batch(files: List[UploadFile] = File(...)):
    """Batch analyze multiple audio files."""
    pipe = get_pipeline()
    results = []
    for f in files:
        if not f.filename.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
            results.append(BatchItem(filename=f.filename, label="ERROR", confidence=0, human_probability=0, ai_probability=0))
            continue
        data = await f.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.filename).suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            result = pipe.analyze(audio_path=tmp_path)
            results.append(BatchItem(
                filename=f.filename,
                label=result.label,
                confidence=result.confidence,
                human_probability=result.probabilities.get("human", 0),
                ai_probability=result.probabilities.get("ai", 0),
            ))
        except Exception:
            results.append(BatchItem(filename=f.filename, label="ERROR", confidence=0, human_probability=0, ai_probability=0))
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    return BatchResponse(results=results, total=len(results))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
