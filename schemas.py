from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    database: str
    model_loaded: bool
    knowledge_docs: int
    llm_mode: str


class SourceItem(BaseModel):
    id: str
    title: str
    category: str
    score: float
    snippet: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, description="User question for the student help bot")
    top_k: int = Field(default=3, ge=1, le=5, description="Number of knowledge base sources to retrieve")


class ChatResponse(BaseModel):
    id: int
    message: str
    answer: str
    sources: List[SourceItem]
    mode: str
    created_at: str


class PredictRequest(BaseModel):
    study_hours: float = Field(..., ge=0.0, le=16.0, description="Average daily study hours (0-16)")
    attendance_pct: float = Field(..., ge=0.0, le=100.0, description="Class attendance percentage (0-100)")
    previous_score: float = Field(..., ge=0.0, le=100.0, description="Previous exam score (0-100)")
    assignments_completed: float = Field(..., ge=0.0, le=100.0, description="Assignments completion percentage (0-100)")
    sleep_hours: float = Field(default=7.0, ge=3.0, le=12.0, description="Average nightly sleep hours (3-12)")


class PredictResponse(BaseModel):
    id: int
    predicted_score: float
    grade: str
    status: Literal["Pass", "Needs Support"]
    recommendation: str
    inputs: PredictRequest
    created_at: str


class HistoryItem(BaseModel):
    id: int
    kind: Literal["chat", "predict"]
    created_at: str
    # Chat fields
    message: Optional[str] = None
    answer: Optional[str] = None
    sources: Optional[List[SourceItem]] = None
    mode: Optional[str] = None
    # Predict fields
    inputs: Optional[dict] = None
    predicted_score: Optional[float] = None
    grade: Optional[str] = None
    status: Optional[str] = None
    recommendation: Optional[str] = None


class HistoryResponse(BaseModel):
    total: int
    items: List[HistoryItem]
