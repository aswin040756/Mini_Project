def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["database"] == "connected"
    assert data["model_loaded"] is True
    assert data["knowledge_docs"] >= 5
    assert data["llm_mode"] == "local-rag"


def test_ui_root_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "StudyBuddy AI" in res.text


def test_chat_with_sources_and_history(client):
    res = client.post("/chat", json={"message": "What is the minimum attendance policy?", "top_k": 3})
    assert res.status_code == 200
    data = res.json()
    assert data["id"] >= 1
    assert "75%" in data["answer"]
    assert data["mode"] == "local-rag"
    assert len(data["sources"]) >= 1
    assert any("Attendance" in s["title"] for s in data["sources"])

    # Verify it was saved in /history
    hist = client.get("/history?kind=chat")
    assert hist.status_code == 200
    items = hist.json()["items"]
    assert len(items) == 1
    assert items[0]["kind"] == "chat"
    assert items[0]["message"] == "What is the minimum attendance policy?"


def test_chat_empty_message_rejected(client):
    res = client.post("/chat", json={"message": "   "})
    assert res.status_code == 422


def test_predict_and_history_persistence(client):
    payload = {
        "study_hours": 5.0,
        "attendance_pct": 92.0,
        "previous_score": 84.0,
        "assignments_completed": 95.0,
        "sleep_hours": 7.5,
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert 0.0 <= data["predicted_score"] <= 100.0
    assert data["status"] == "Pass"
    assert data["grade"] in {"A+", "A", "B", "C", "D"}
    assert len(data["recommendation"]) > 5

    # Low-effort input should yield a lower score than high-effort input
    low_payload = {
        "study_hours": 0.5,
        "attendance_pct": 40.0,
        "previous_score": 35.0,
        "assignments_completed": 25.0,
        "sleep_hours": 4.5,
    }
    low_res = client.post("/predict", json=low_payload)
    assert low_res.status_code == 200
    assert low_res.json()["predicted_score"] < data["predicted_score"]

    hist = client.get("/history?kind=predict")
    assert hist.status_code == 200
    assert hist.json()["total"] == 2


def test_predict_validation_error(client):
    res = client.post(
        "/predict",
        json={
            "study_hours": 30.0,  # exceeds max 16
            "attendance_pct": 90.0,
            "previous_score": 80.0,
            "assignments_completed": 85.0,
            "sleep_hours": 7.0,
        },
    )
    assert res.status_code == 422


def test_clear_history(client):
    client.post("/chat", json={"message": "How does grading work?"})
    assert client.get("/history").json()["total"] == 1

    del_res = client.delete("/history")
    assert del_res.status_code == 200
    assert client.get("/history").json()["total"] == 0
