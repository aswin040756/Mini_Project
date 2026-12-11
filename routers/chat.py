from fastapi import APIRouter, HTTPException

from db import save_chat_entry
from schemas import ChatRequest, ChatResponse, SourceItem
from services.llm import generate_rag_answer
from services.retriever import get_retriever

router = APIRouter(tags=["Chat"])


@router.post("/chat", response_model=ChatResponse, summary="Ask the RAG student-help chatbot")
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    question = payload.message.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Message cannot be empty or whitespace.")

    retriever = get_retriever()
    retrieved = retriever.retrieve(question, top_k=payload.top_k)

    answer, mode = generate_rag_answer(question, retrieved)
    sources = [
        SourceItem(
            id=doc["id"],
            title=doc["title"],
            category=doc["category"],
            score=doc["score"],
            snippet=doc["snippet"],
        )
        for doc in retrieved
    ]

    saved = save_chat_entry(
        message=question,
        answer=answer,
        sources=[s.model_dump() for s in sources],
        mode=mode,
    )

    return ChatResponse(
        id=saved["id"],
        message=saved["message"],
        answer=saved["answer"],
        sources=sources,
        mode=saved["mode"],
        created_at=saved["created_at"],
    )
