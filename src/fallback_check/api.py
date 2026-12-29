"""Web API for the saved version. Start with: uvicorn fallback_check.api:app"""
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import pipeline

app = FastAPI(title="fallback-check")


class Circuit(BaseModel):
    shots: int = Field(gt=0, le=10**7)
    qubits: int = Field(gt=0, le=1000)
    cx: int = Field(ge=0, le=10**6)
    outcomes: int = Field(1, gt=0)


class Control(Circuit):
    sim: int = Field(ge=0)
    device: int = Field(ge=0)


class Question(Circuit):
    machine: str
    hits: int = Field(ge=0)
    threshold: float = Field(0.60, gt=0, lt=1)
    controls: list[Control] = Field([], max_length=1000)


@app.post("/assess")
def assess(q: Question):
    if any(max(c.sim, c.device) > c.shots for c in q.controls):
        raise HTTPException(422, "control counts must not exceed shots")
    controls = {k: [getattr(c, k) for c in q.controls] for k in pipeline.NUMBERS} if q.controls else None
    try:
        saved = pipeline.latest(os.environ.get("FALLBACK_MODELS", "models"))
        return pipeline.assess_saved(saved, q.machine, q.hits, q.shots, q.qubits, q.cx, q.outcomes, q.threshold, controls)
    except ValueError as error:
        raise HTTPException(422, str(error))
