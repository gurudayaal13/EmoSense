"""Prediction endpoint response models."""

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x: int
    y: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class FacePrediction(BaseModel):
    bbox: BoundingBox
    label: str
    confidence: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    face_count: int = Field(ge=0)
    processing_ms: float = Field(ge=0)
    faces: list[FacePrediction]
