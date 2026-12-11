import os
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from schemas import PredictRequest


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "student_model.joblib"
FEATURE_ORDER = [
    "study_hours",
    "attendance_pct",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
]


def _get_model_path(model_path: Optional[str] = None) -> Path:
    return Path(model_path or os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH)))


def train_and_save_model(model_path: Optional[str] = None) -> Pipeline:
    """Train a clean Ridge regression pipeline on synthetic student data and save it."""
    rng = np.random.default_rng(42)
    n_samples = 600

    study_hours = rng.uniform(0.5, 10.0, n_samples)
    attendance_pct = rng.uniform(45.0, 100.0, n_samples)
    previous_score = rng.uniform(35.0, 98.0, n_samples)
    assignments_completed = rng.uniform(30.0, 100.0, n_samples)
    sleep_hours = rng.uniform(4.5, 9.5, n_samples)

    # Realistic score relationship with small Gaussian noise
    sleep_bonus = 2.0 * np.clip(sleep_hours - 5.0, 0.0, 3.0)
    raw_score = (
        8.0
        + 2.4 * study_hours
        + 0.22 * attendance_pct
        + 0.42 * previous_score
        + 0.20 * assignments_completed
        + sleep_bonus
        + rng.normal(0.0, 2.5, n_samples)
    )
    y = np.clip(raw_score, 0.0, 100.0)

    X = np.column_stack(
        [study_hours, attendance_pct, previous_score, assignments_completed, sleep_hours]
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )
    pipeline.fit(X, y)

    target = _get_model_path(model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, target)
    return pipeline


class StudentScorePredictor:
    """Loads (or auto-trains) the student exam score prediction model."""

    def __init__(self, model_path: Optional[str] = None) -> None:
        self.model_path = _get_model_path(model_path)
        self.pipeline: Optional[Pipeline] = None
        self._load_or_train()

    def _load_or_train(self) -> None:
        if self.model_path.exists():
            self.pipeline = joblib.load(self.model_path)
        else:
            self.pipeline = train_and_save_model(str(self.model_path))

    def is_loaded(self) -> bool:
        return self.pipeline is not None

    @staticmethod
    def _score_to_grade(score: float) -> str:
        if score >= 90:
            return "A+"
        if score >= 80:
            return "A"
        if score >= 70:
            return "B"
        if score >= 60:
            return "C"
        if score >= 50:
            return "D"
        return "F"

    @staticmethod
    def _build_recommendation(req: PredictRequest, score: float) -> str:
        tips = []
        if req.attendance_pct < 75:
            tips.append("raise attendance above 75% to catch key in-class walkthroughs")
        if req.assignments_completed < 80:
            tips.append("complete at least 85% of assignments for steady practice")
        if req.study_hours < 2.5:
            tips.append("aim for 2.5-4 focused study hours/day using active recall")
        if req.sleep_hours < 6.5:
            tips.append("prioritize 7-8 hours of sleep for better memory retention")

        if not tips:
            if score >= 80:
                return "Great habits! Keep your steady routine and do timed practice tests before finals."
            return "Solid baseline! Focus on active recall for weaker topics to push into the A band."
        return "Actionable next step: " + "; ".join(tips[:2]).capitalize() + "."

    def predict(self, req: PredictRequest) -> Dict[str, Any]:
        if self.pipeline is None:
            self._load_or_train()

        features = np.array(
            [
                [
                    req.study_hours,
                    req.attendance_pct,
                    req.previous_score,
                    req.assignments_completed,
                    req.sleep_hours,
                ]
            ],
            dtype=float,
        )
        raw_pred = float(self.pipeline.predict(features)[0])
        predicted_score = round(max(0.0, min(100.0, raw_pred)), 1)
        grade = self._score_to_grade(predicted_score)
        status = "Pass" if predicted_score >= 50.0 else "Needs Support"
        recommendation = self._build_recommendation(req, predicted_score)

        return {
            "predicted_score": predicted_score,
            "grade": grade,
            "status": status,
            "recommendation": recommendation,
        }


_predictor_instance: Optional[StudentScorePredictor] = None


def get_predictor() -> StudentScorePredictor:
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = StudentScorePredictor()
    return _predictor_instance
