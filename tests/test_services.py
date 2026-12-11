from schemas import PredictRequest
from services.llm import generate_rag_answer, get_llm_mode
from services.ml import StudentScorePredictor
from services.retriever import KnowledgeRetriever


def test_retriever_returns_relevant_docs():
    retriever = KnowledgeRetriever()
    assert retriever.count() >= 5
    results = retriever.retrieve("active recall exam preparation", top_k=2)
    assert len(results) >= 1
    assert results[0]["score"] > 0
    assert "Exam Preparation" in results[0]["title"]


def test_llm_local_fallback_works_without_keys(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert get_llm_mode() == "local-rag"

    answer, mode = generate_rag_answer(
        "What is the pass score?",
        [
            {
                "id": "doc-01",
                "title": "Grading Scale and Pass Criteria",
                "category": "Academics",
                "content": "A minimum final score of 50 out of 100 is required to pass a course.",
                "snippet": "A minimum final score of 50 out of 100 is required to pass a course.",
            }
        ],
    )
    assert mode == "local-rag"
    assert "50" in answer


def test_ml_predictor_trains_and_predicts(tmp_path):
    model_path = tmp_path / "model.joblib"
    predictor = StudentScorePredictor(model_path=str(model_path))
    assert predictor.is_loaded()
    assert model_path.exists()

    req = PredictRequest(
        study_hours=4.0,
        attendance_pct=90.0,
        previous_score=80.0,
        assignments_completed=90.0,
        sleep_hours=7.5,
    )
    out = predictor.predict(req)
    assert 60.0 <= out["predicted_score"] <= 100.0
    assert out["status"] == "Pass"
