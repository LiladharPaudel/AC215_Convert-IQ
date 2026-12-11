from __future__ import annotations

import time
from collections import Counter

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import features as F
from .model import in_distribution
from .observability import install_observability, log_event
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
from .serving import load_backend

app = FastAPI(title="ConverterIQ API", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_UPLOAD_MB = 60
install_observability(app)

# Loaded once at startup: MODEL_BACKEND=cnn|rules, rules when unset or when the CNN cannot load.
BACKEND = load_backend()


@app.get("/api/health")
def health():
    return {"status": "ok", "model_version": BACKEND.version, "model_backend": BACKEND.name}


@app.get("/api/model", response_model=ModelCard)
def model_card():
    return ModelCard(
        version=BACKEND.version,
        kind=BACKEND.kind,
        input_shape=[20, 3],
        classes=BACKEND.classes,
        note=BACKEND.note,
        backend=BACKEND.name,
        taxonomy=BACKEND.taxonomy,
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
    outputs, ood = BACKEND.predict_with_ood(episode)  # CNN: one batched forward pass for all cycles
    for i, (cyc, (p, fault_id)) in enumerate(zip(episode, outputs)):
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
                healthy=p.healthy,
                fault_id=fault_id,
            )
        )
    ms = (time.perf_counter() - t0) * 1000
    verdict = _aggregate(preds, BACKEND.healthy_label)
    amplitude_ok = in_distribution(episode)
    in_dist = amplitude_ok and not (ood is not None and ood.flagged)
    log_event("predict", label=verdict.label, confidence=verdict.confidence, healthy=verdict.healthy,
              first_fault_cycle=verdict.first_fault_cycle, n_cycles=len(episode),
              in_distribution=in_dist, amplitude_ok=amplitude_ok,
              ood_flagged=None if ood is None else ood.flagged,
              ood_fraction=None if ood is None else ood.flagged_fraction,
              inference_ms=round(ms, 2),
              model_version=BACKEND.version, model_backend=BACKEND.name,
              filename=file.filename or "upload")

    return PredictResponse(
        episode=EpisodeInfo(filename=file.filename or "upload", n_cycles=len(episode)),
        verdict=verdict,
        cycles=cycles,
        waveform=np.round(episode, 2).tolist(),
        in_distribution=in_dist,
        inference_ms=round(ms, 2),
        model_version=BACKEND.version,
        model_backend=BACKEND.name,
        taxonomy=BACKEND.taxonomy,
        ood=ood,
    )


# ---------------------------------------------------------------- RAG (MS2)
# The RAG layer explains a verdict using passages retrieved from converter
# papers and datasheets (see app/rag/). It is optional at runtime: if ChromaDB
# or Vertex AI are not reachable the status endpoint says so and the UI hides
# the assistant, while /api/predict keeps working.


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
        log_event("explain_error", level=40, label=req.verdict.label, error=f"{type(e).__name__}: {e}")
        raise HTTPException(502, f"The assistant could not answer: {type(e).__name__}: {e}") from e
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    log_event("explain", label=req.verdict.label, confidence=req.verdict.confidence, k=req.k,
              n_passages=len(hits), best_distance=min((h["distance"] for h in hits), default=None),
              generation_model=GENERATIVE_MODEL, latency_ms=latency_ms, answer_chars=len(text))
    return ExplainResponse(
        answer=text,
        passages=[Passage(**h) for h in hits],
        model=GENERATIVE_MODEL,
        latency_ms=latency_ms,
    )


@app.post("/api/predict/image")
async def predict_image(file: UploadFile = File(...)):
    raise HTTPException(
        501,
        "Reading waveforms from a scope photo ships in milestone 4. "
        "For now, upload the logger's .json or .csv export.",
    )


def _aggregate(preds, healthy_label: str = "Nominal operation") -> Verdict:
    """Episode verdict = the fault that dominates the faulty cycles.

    A handful of early cycles can carry noisy labels (see data-quality notes),
    so a fault has to appear in at least 10% of cycles to name the episode.
    healthy_label is the backend's name for a healthy episode (rules: "Nominal operation").
    """
    faulty = [p for p in preds if not p.healthy]
    if len(faulty) >= max(1, 0.10 * len(preds)):
        label, _ = Counter(p.label for p in faulty).most_common(1)[0]
        chosen = [p for p in faulty if p.label == label]
        first = next(i for i, p in enumerate(preds) if p.label == label)
    else:
        label = healthy_label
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
        healthy=(label == healthy_label),
        confidence=round(conf, 4),
        alternatives=alts,
        first_fault_cycle=first,
    )
