from typing import Literal

from pydantic import BaseModel, Field


class StudentFeatures(BaseModel):
    hours_studied: float = Field(..., ge=0.0, le=24.0)
    attendance_pct: float = Field(..., ge=0.0, le=100.0)
    previous_scores: float = Field(..., ge=0.0, le=100.0)
    sleep_hours: float = Field(..., ge=0.0, le=24.0)
    extracurricular: Literal["Yes", "No"] = "Yes"
    tutoring_sessions: int = Field(..., ge=0, le=20)


class PredictionResponse(BaseModel):
    predicted_performance_index: float
    performance_band: Literal["Needs Support", "Average", "Good", "Excellent"]
    model_name: str
    model_version: str
