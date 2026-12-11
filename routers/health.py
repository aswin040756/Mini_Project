import os
from fastapi import APIRouter

from db import check_db_health
from schemas import HealthResponse
from services.llm import get_llm_mode
from services.ml import get_predictor
from services.retriever import get_retriever

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse, summary="Service health check")
def health_check() -> HealthResponse:
    db_ok = check_db_health()
    retriever = get_retriever()
    predictor = get_predictor()

    return HealthResponse(
        status="ok" if db_ok and predictor.is_loaded() else "degraded",
        app_name=os.getenv("APP_NAME", "StudyBuddy AI"),
        database="connected" if db_ok else "error",
        model_loaded=predictor.is_loaded(),
        knowledge_docs=retriever.count(),
        llm_mode=get_llm_mode(),
    )
