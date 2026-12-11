from typing import Literal
from fastapi import APIRouter, Query

from db import clear_history, fetch_history
from schemas import HistoryItem, HistoryResponse

router = APIRouter(tags=["History"])


@router.get("/history", response_model=HistoryResponse, summary="Get persisted chat & prediction history")
def get_history_endpoint(
    kind: Literal["all", "chat", "predict"] = Query(default="all", description="Filter by record type"),
    limit: int = Query(default=30, ge=1, le=200, description="Maximum number of records to return"),
) -> HistoryResponse:
    rows = fetch_history(kind=kind, limit=limit)
    items = [HistoryItem(**row) for row in rows]
    return HistoryResponse(total=len(items), items=items)


@router.delete("/history", summary="Clear persisted chat and prediction history")
def delete_history_endpoint() -> dict:
    clear_history()
    return {"status": "cleared"}
