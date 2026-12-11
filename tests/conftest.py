import os
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    db_file = tmp_path / "test_studybuddy.db"
    model_file = tmp_path / "test_model.joblib"

    monkeypatch.setenv("DATABASE_PATH", str(db_file))
    monkeypatch.setenv("MODEL_PATH", str(model_file))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # Reset singleton instances so each test gets clean isolated state
    import services.ml as ml_mod
    import services.retriever as ret_mod

    ml_mod._predictor_instance = None
    ret_mod._retriever_instance = None

    from main import app

    with TestClient(app) as test_client:
        yield test_client
