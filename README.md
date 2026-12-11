# StudyBuddy AI — Student-Help RAG Chatbot & Exam Score Predictor

A lightweight, production-structured AI/ML full-stack web application built with **FastAPI**, **scikit-learn**, **SQLite**, and a responsive vanilla **HTML/CSS/JS** Chat & Prediction UI.

It combines two capabilities in one smooth experience:
1. **Academic Help Chatbot (RAG)**: Retrieves relevant articles from a curated student knowledge base using TF-IDF + cosine similarity (`services/retriever.py`) and synthesizes grounded answers with citations (`services/llm.py`, supporting OpenAI, Gemini, or zero-key `local-rag` fallback).
2. **Exam Score Predictor (ML)**: Uses a trained scikit-learn Ridge regression pipeline (`models/student_model.joblib`, `services/ml.py`) to predict final exam scores, letter grades, pass/support status, and personalized study recommendations.
3. **SQLite Persistence**: Saves every chat interaction and prediction so history remains intact across server restarts.

---

## Architecture Diagram

```mermaid
flowchart LR
    U[Browser Chat & Predictor UI<br/>static/index.html + app.js] -->|HTTP /chat, /predict, /history, /health| F[FastAPI App<br/>main.py + routers/]
    F -->|Query| R[TF-IDF Retriever<br/>services/retriever.py]
    R -->|Top-K Docs| KB[(Knowledge Base<br/>data/knowledge_base.json)]
    R -->|Context + Question| L[LLM Service<br/>services/llm.py]
    F -->|Features| M[ML Score Predictor<br/>services/ml.py + models/student_model.joblib]
    L -->|Answer + Sources| DB[(SQLite DB<br/>studybuddy.db)]
    M -->|Score + Grade + Tip| DB
    DB -->|Persisted History| U
```

---

## Project Structure

```text
.
├── main.py                     # FastAPI application entrypoint & static UI route
├── schemas.py                  # Pydantic request/response models
├── db.py                       # SQLite initialization, inserts, and history queries
├── routers/
│   ├── health.py               # GET /health
│   ├── chat.py                 # POST /chat (RAG)
│   ├── predict.py              # POST /predict (ML)
│   └── history.py              # GET & DELETE /history
├── services/
│   ├── retriever.py            # TF-IDF cosine-similarity document retriever
│   ├── llm.py                  # OpenAI / Gemini / local-rag response synthesizer
│   └── ml.py                   # scikit-learn pipeline loader, trainer, and predictor
├── models/
│   ├── train.py                # Standalone script to (re)train the ML model
│   └── student_model.joblib    # Saved scikit-learn regression pipeline
├── data/
│   └── knowledge_base.json     # Curated student-help RAG documents
├── static/
│   ├── index.html              # Chat UI + Score Predictor + History panel
│   ├── styles.css              # Responsive modern styling
│   └── app.js                  # Fetch logic, message bubbles, loading & error states
├── tests/
│   ├── conftest.py             # Isolated test DB/model fixtures
│   ├── test_api.py             # FastAPI endpoint & persistence tests
│   └── test_services.py        # Unit tests for retriever, LLM fallback, and ML model
├── Dockerfile                  # Container build configuration
├── .env.example                # Environment variables template
├── requirements.txt            # Python dependencies
└── README.md
```

---

## Setup & Run Locally

### 1. Create a virtual environment & install dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment (optional)
```bash
cp .env.example .env
```
> **Note:** You do **not** need an API key to run the project. When `OPENAI_API_KEY` and `GEMINI_API_KEY` are empty, StudyBuddy AI automatically runs in `local-rag` mode using grounded retrieval synthesis.

### 3. Start the server
```bash
uvicorn main:app --reload
```
Open:
- **Web App UI**: http://127.0.0.1:8000/
- **Swagger / OpenAPI Docs**: http://127.0.0.1:8000/docs

---

## Run Tests (`pytest`)

```bash
pytest -v
```

---

## Docker Basics

Build and run the container:
```bash
docker build -t studybuddy-ai .
docker run -p 8000:8000 --name studybuddy studybuddy-ai
```
Then visit http://localhost:8000/ and http://localhost:8000/docs.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns API, SQLite, ML model, knowledge base, and LLM mode status |
| `POST` | `/chat` | Runs RAG retrieval + LLM synthesis, saves to SQLite, returns answer & sources |
| `POST` | `/predict` | Runs ML score prediction, saves to SQLite, returns score, grade, status & tip |
| `GET` | `/history` | Returns saved chat and prediction entries from SQLite (`?kind=all\|chat\|predict`) |
| `DELETE` | `/history` | Clears saved history |

---

## Screenshots

> Add screenshots of your running UI and `/docs` before pushing to GitHub:
- `docs/ui-chat-and-predictor.png` — Main Chat UI with retrieved source citations & ML predictor
- `docs/swagger-docs.png` — FastAPI `/docs` OpenAPI interface

---

## 10-Minute Mentor Demo Guide

1. **Architecture & Folder Structure (2 min)**: Briefly walk through `main.py`, `routers/`, `services/`, `db.py`, `models/`, and `static/`.
2. **OpenAPI `/docs` (2 min)**: Open `/docs`, run `GET /health` to show DB connected, ML model loaded, and KB docs indexed.
3. **Live RAG Chat with Sources (2 min)**: In the UI (`/`), click *"Attendance policy"* or type a question; highlight the typing indicator, assistant bubble, and retrieved source cards with similarity scores.
4. **Live ML Prediction (2 min)**: Enter study hours, attendance, previous score, assignments, and sleep hours; click **Predict Final Score** to show predicted score, grade, Pass/Needs Support status, and tailored recommendation.
5. **History After Server Restart (1 min)**: Stop `uvicorn` (`Ctrl+C`), restart `uvicorn main:app --reload`, refresh the browser, and show that the **Saved History (SQLite)** panel still displays the chat and prediction.
6. **Tests & GitHub Repo (1 min)**: Run `pytest -v` in the terminal to show all tests passing, and share the GitHub repository link.

---

## Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: StudyBuddy AI RAG + ML FastAPI app"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```
