"""Request/response models for the API surface."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    source: str = Field(..., description="Local path or public Git URL")
    mode: Literal["local", "git"] = "git"


class IngestJob(BaseModel):
    id: str
    status: str
    source: str
    stats: dict = {}


class AskRequest(BaseModel):
    question: str
    session_id: str | None = None


class OnboardRequest(BaseModel):
    role_or_goal: str


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    vector_backend: str
    vector_store_reachable: bool
