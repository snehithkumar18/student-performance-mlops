from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app
from src.train import train_and_track


def test_training_mlflow_and_api_prediction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, metrics = train_and_track(
        data_path=tmp_path / "data" / "student_performance.csv",
        artifact_dir=tmp_path / "artifacts",
    )
    assert metrics["r2"] > 0.85
    assert (tmp_path / "artifacts" / "model.joblib").exists()
    assert (tmp_path / "artifacts" / "metrics.json").exists()

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        info = client.get("/api/v1/model/info")
        assert info.status_code == 200
        assert info.json()["model_name"] == metrics["model_name"]

        pred = client.post(
            "/api/v1/predict",
            json={
                "hours_studied": 7.5,
                "attendance_pct": 92.0,
                "previous_scores": 84.0,
                "sleep_hours": 7.5,
                "extracurricular": "Yes",
                "tutoring_sessions": 2,
            },
        )
        assert pred.status_code == 200
        data = pred.json()
        assert 50.0 <= data["predicted_performance_index"] <= 100.0
        assert data["performance_band"] in {"Average", "Good", "Excellent"}
