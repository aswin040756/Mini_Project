from contextlib import asynccontextmanager
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from db import init_db
from routers import chat, health, history, predict
from services.ml import get_predictor
from services.retriever import get_retriever

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    get_retriever()
    get_predictor()
    yield


app = FastAPI(
    title=os.getenv("APP_NAME", "StudyBuddy AI"),
    description="Student-Help RAG Chatbot & Exam Score Predictor API powered by FastAPI, scikit-learn, and SQLite.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(chat.router)
app.include_router(predict.router)
app.include_router(history.router)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_ui():
    index_file = STATIC_DIR / "index.html"
    return FileResponse(str(index_file))
