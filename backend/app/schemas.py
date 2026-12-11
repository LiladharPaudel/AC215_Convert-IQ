"""Request/response models shared by the API and the frontend."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Alternative(BaseModel):
    label: str
    probability: float = Field(ge=0, le=1)


class Prediction(BaseModel):
    """What the classifier says about a single 20 x 3 cycle."""

    label: str
    healthy: bool
    confidence: float = Field(ge=0, le=1)
    alternatives: list[Alternative] = []


class CycleResult(BaseModel):
    index: int
    rms: list[float]            # [A, B, C] in amperes
    unbalance: float            # 0..1, max deviation from mean RMS
    distortion: float           # 0..1, non-fundamental energy fraction
    label: str
    confidence: float
    healthy: bool | None = None         # added in MS3; the UI can use it instead of comparing labels
    fault_id: int | None = None         # CNN only: most probable of the 48 original fault codes


class EpisodeInfo(BaseModel):
    filename: str
    n_cycles: int
    samples_per_phase: int = 20
    phases: int = 3
    sample_rate_hz: int = 1000
    source: str = "file"        # "file" | "image"


class OodInfo(BaseModel):
    """CNN only: is this episode unlike the data the model was trained on?

    Energy score per cycle, compared with a threshold fit on validation cycles
    (models/cnn/ood_threshold.json). A screening hint, not a safety alarm.
    """

    method: str = "energy"
    threshold: float
    flagged_fraction: float = Field(ge=0, le=1)  # share of cycles above the threshold
    flagged: bool                                # more than episode_min_fraction of cycles above it
    episode_min_fraction: float = 0.5


class Verdict(Prediction):
    """Episode-level verdict, aggregated across cycles."""

    first_fault_cycle: int | None = None


class PredictResponse(BaseModel):
    episode: EpisodeInfo
    verdict: Verdict
    cycles: list[CycleResult]
    waveform: list[list[float]]  # n_cycles x 60, phase-major like the dataset
    in_distribution: bool               # amplitude check passes and, for the CNN, ood.flagged is false
    inference_ms: float
    model_version: str
    model_backend: str = "rules"        # "cnn" | "rules" (MS3)
    taxonomy: str = "rules-v0"          # label set of `label` fields (cnn: converteriq_product_8_including_healthy)
    ood: OodInfo | None = None          # CNN energy-score check; None for rules or when no threshold is loaded


class ModelCard(BaseModel):
    version: str
    kind: str
    input_shape: list[int]
    classes: list[str]
    note: str
    backend: str = "rules"
    taxonomy: str = "rules-v0"


# ---- RAG (milestone 2) ----

class RagStatus(BaseModel):
    available: bool
    collection: str
    chunks: int
    embedding_model: str | None = None
    reason: str | None = None


class ExplainRequest(BaseModel):
    """The frontend sends back the verdict it already has, plus a question."""

    verdict: Verdict
    episode: EpisodeInfo
    question: str = "Explain this verdict to a field technician and list what to inspect first."
    mean_unbalance: float | None = None
    mean_distortion: float | None = None
    in_distribution: bool | None = None
    k: int = Field(default=5, ge=1, le=10)


class Passage(BaseModel):
    source: str
    chunk_index: int
    distance: float
    text: str


class ExplainResponse(BaseModel):
    answer: str
    passages: list[Passage]
    model: str
    latency_ms: float
