from fastapi import APIRouter

from db import save_prediction_entry
from schemas import PredictRequest, PredictResponse
from services.ml import get_predictor

router = APIRouter(tags=["Predict"])


@router.post("/predict", response_model=PredictResponse, summary="Predict student final exam score")
def predict_endpoint(payload: PredictRequest) -> PredictResponse:
    predictor = get_predictor()
    result = predictor.predict(payload)

    saved = save_prediction_entry(
        inputs=payload.model_dump(),
        predicted_score=result["predicted_score"],
        grade=result["grade"],
        status=result["status"],
        recommendation=result["recommendation"],
    )

    return PredictResponse(
        id=saved["id"],
        predicted_score=result["predicted_score"],
        grade=result["grade"],
        status=result["status"],
        recommendation=result["recommendation"],
        inputs=payload,
        created_at=saved["created_at"],
    )
