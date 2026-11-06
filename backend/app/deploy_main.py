"""Deployment staging version of the FastAPI app.

This file preserves the exact endpoint contract of ``main.py`` while allowing the
service to be switched to a CNN-backed deployment path without touching the live
API file. It is intentionally a drop-in alternative for rollout testing.

Use it in a temporary deployment command such as:
    uvicorn app.deploy_main:app --host 0.0.0.0 --port ${PORT:-8080}

When the CNN path is validated, this file can become the production entrypoint.
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import features as F
from .model_deploy import CLASSES, MODEL_VERSION, classify, in_distribution
from .parsing import ParseError, parse_episode
from .schemas import (
    CycleResult,
    EpisodeInfo,
    ExplainRequest,
    ExplainResponse,
    ModelCard,
    Passage,
    PredictResponse,
    RagStatus,
    Verdict,
)

app = FastAPI(title="ConverterIQ API", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_MB = 60


@app.get("/api/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.get("/api/model", response_model=ModelCard)
def model_card():
    return ModelCard(
        version=MODEL_VERSION,
        kind="deployment-stage model adapter",
        input_shape=[20, 3],
        classes=CLASSES,
        note="The API contract is unchanged. The backend loads a CNN model if configured; otherwise it falls back to the current rule-based stand-in.",
    )


@app.post("/api/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    try:
        episode = parse_episode(file.filename or "upload.json", raw)
    except ParseError as e:
        raise HTTPException(422, str(e)) from e

    t0 = time.perf_counter()
    cycles: list[CycleResult] = []
    preds = []
    for i, cyc in enumerate(episode):
        p = classify(cyc)
        preds.append(p)
        r = F.rms(cyc)
        cycles.append(
            CycleResult(
                index=i,
                rms=[round(float(x), 1) for x in r],
                unbalance=round(F.unbalance(r), 4),
                distortion=round(F.distortion(cyc), 4),
                label=p.label,
                confidence=p.confidence,
            )
        )
    ms = (time.perf_counter() - t0) * 1000

    return PredictResponse(
        episode=EpisodeInfo(filename=file.filename or "upload", n_cycles=len(episode)),
        verdict=_aggregate(preds),
        cycles=cycles,
        waveform=np.round(episode, 2).tolist(),
        in_distribution=in_distribution(episode),
        inference_ms=round(ms, 2),
        model_version=MODEL_VERSION,
    )


@app.get("/api/rag/status", response_model=RagStatus)
def rag_status():
    from .rag import vectordb

    return RagStatus(**vectordb.status())


@app.post("/api/rag/explain", response_model=ExplainResponse)
def rag_explain(req: ExplainRequest):
    from .rag import vectordb
    from .rag.config import GENERATIVE_MODEL
    from .rag.rag_chat import answer

    if not vectordb.status()["available"]:
        raise HTTPException(503, "The knowledge base is not loaded. Run the RAG indexing pipeline first.")

    context = {
        "label": req.verdict.label,
        "healthy": req.verdict.healthy,
        "confidence": req.verdict.confidence,
        "alternatives": [a.model_dump() for a in req.verdict.alternatives],
        "first_fault_cycle": req.verdict.first_fault_cycle,
        "n_cycles": req.episode.n_cycles,
        "mean_unbalance": req.mean_unbalance,
        "mean_distortion": req.mean_distortion,
        "in_distribution": req.in_distribution,
    }
    t0 = time.perf_counter()
    try:
        text, hits = answer(req.question, k=req.k, context=context)
    except Exception as e:  # Vertex quota, auth, network
        raise HTTPException(502, f"The assistant could not answer: {type(e).__name__}: {e}") from e
    return ExplainResponse(
        answer=text,
        passages=[Passage(**h) for h in hits],
        model=GENERATIVE_MODEL,
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


@app.post("/api/predict/image")
async def predict_image(file: UploadFile = File(...)):
    raise HTTPException(
        501,
        "Reading waveforms from a scope photo ships in milestone 4. "
        "For now, upload the logger's .json or .csv export.",
    )


def _aggregate(preds) -> Verdict:
    """Episode verdict = the fault that dominates the faulty cycles."""
    faulty = [p for p in preds if not p.healthy]
    if len(faulty) >= max(1, 0.10 * len(preds)):
        label, _ = Counter(p.label for p in faulty).most_common(1)[0]
        chosen = [p for p in faulty if p.label == label]
        first = next(i for i, p in enumerate(preds) if p.label == label)
    else:
        label = "Nominal operation"
        chosen = [p for p in preds if p.healthy] or preds
        first = None

    conf = float(np.mean([p.confidence for p in chosen]))
    alt_counter: Counter[str] = Counter()
    for p in chosen:
        for a in p.alternatives:
            alt_counter[a.label] += a.probability
    alts = [{"label": k, "probability": round(v / len(chosen), 4)} for k, v in alt_counter.most_common(2)]
    return Verdict(
        label=label,
        healthy=(label == "Nominal operation"),
        confidence=round(conf, 4),
        alternatives=alts,
        first_fault_cycle=first,
    )


__all__ = ["app"]
