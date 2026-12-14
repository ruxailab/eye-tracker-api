import json
from unittest.mock import patch

import pytest
import requests


def test_health_endpoint(client):
    resp = client.get("/api/session/health")
    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok"}
    assert resp.content_type == "application/json"


def test_calib_validation(client, sample_iris_points, sample_calib_iris_points, tmp_path):
    with patch("app.routes.session.Path") as mock_path:
        mock_path.return_value.absolute.return_value = tmp_path

        form_data = {
            "from_ruxailab": json.dumps(False),
            "file_name": json.dumps("test_session_123"),
            "fixed_circle_iris_points": json.dumps(sample_iris_points),
            "calib_circle_iris_points": json.dumps(sample_calib_iris_points),
            "screen_height": json.dumps(600),
            "screen_width": json.dumps(1000),
            "model": json.dumps("Linear Regression"),
            "k": json.dumps(2),
        }
        resp = client.post("/api/session/calib_validation", data=form_data)
        assert resp.status_code == 200

        data = json.loads(resp.data)
        assert "centroids" in data


def test_calib_validation_fails_without_data(client):
    resp = client.post("/api/session/calib_validation", data={})
    assert resp.status_code in (400, 500)


def test_calib_validation_rejects_get(client):
    assert client.get("/api/session/calib_validation").status_code == 405


@pytest.mark.parametrize("authorization", [None, "Bearer invalid"])
def test_integrated_calibration_requires_authorization(client, authorization):
    headers = {"Authorization": authorization} if authorization else {}
    response = client.post(
        "/api/session/calib_validation",
        data={"from_ruxailab": json.dumps(True)},
        headers=headers,
    )
    assert response.status_code == 401


def test_standalone_calibration_does_not_require_authorization(
    client, sample_iris_points, sample_calib_iris_points, tmp_path,
):
    form_data = {
        "from_ruxailab": json.dumps(False),
        "file_name": json.dumps("standalone"),
        "fixed_circle_iris_points": json.dumps(sample_iris_points),
        "calib_circle_iris_points": json.dumps(sample_calib_iris_points),
        "screen_height": json.dumps(600),
        "screen_width": json.dumps(1000),
        "model": json.dumps("Linear Regression"),
        "k": json.dumps(2),
    }
    with patch("app.routes.session.Path") as mock_path, \
         patch("app.routes.session.requests.post") as post, \
         patch("app.routes.session.gaze_tracker.predict", return_value={}), \
         patch("app.routes.session.evaluate_all_models", return_value=None):
        mock_path.return_value.absolute.return_value = tmp_path
        response = client.post("/api/session/calib_validation", data=form_data)
    assert response.status_code == 200
    post.assert_not_called()


@pytest.mark.parametrize("upstream_failure", [False, True])
def test_integrated_calibration_forwards_authorization(
    client, sample_iris_points, sample_calib_iris_points, tmp_path, monkeypatch,
    upstream_failure,
):
    monkeypatch.setenv("FUNCTIONS_ENDPOINT_URL", "https://functions.example")
    form_data = {
        "from_ruxailab": json.dumps(True),
        "file_name": json.dumps("test_session"),
        "user_id": json.dumps("user-1"),
        "study_id": json.dumps("study-1"),
        "fixed_circle_iris_points": json.dumps(sample_iris_points),
        "calib_circle_iris_points": json.dumps(sample_calib_iris_points),
        "screen_height": json.dumps(600),
        "screen_width": json.dumps(1000),
        "model": json.dumps("Linear Regression"),
        "k": json.dumps(2),
    }
    with patch("app.routes.session.Path") as mock_path, \
         patch("app.routes.session.requests.post") as post, \
         patch("app.routes.session.gaze_tracker.predict", return_value={}), \
         patch("app.routes.session.evaluate_all_models", return_value=None):
        mock_path.return_value.absolute.return_value = tmp_path
        if upstream_failure:
            post.return_value.raise_for_status.side_effect = requests.HTTPError("denied")
        response = client.post(
            "/api/session/calib_validation",
            data=form_data,
            headers={"Authorization": "Bearer " + "a" * 64},
        )
    assert response.status_code == (502 if upstream_failure else 200)
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer " + "a" * 64}
    assert post.call_args.args[0] == "https://functions.example/receiveCalibration"


@pytest.mark.parametrize("empty_field", ["calib_points", "fixed_points"])
def test_batch_predict_requires_calibration_points(
    client, sample_iris_points, sample_calib_iris_points, empty_field,
):
    payload = {
        "iris_tracking_data": [
            {"left_iris_x": 0.3, "left_iris_y": 0.4,
             "right_iris_x": 0.6, "right_iris_y": 0.4, "timestamp": 100}
        ],
        "fixed_points": sample_iris_points,
        "calib_points": sample_calib_iris_points,
        "screen_width": 1920,
        "screen_height": 1080,
    }
    payload[empty_field] = []
    resp = client.post("/api/session/batch_predict",
                       data=json.dumps(payload),
                       content_type="application/json")
    assert resp.status_code == 400
    assert resp.get_data(as_text=True) == f"Missing {empty_field}"


def test_batch_predict_full_flow(client, sample_iris_points):
    payload = {
        "iris_tracking_data": [
            {"left_iris_x": 0.35, "left_iris_y": 0.45,
             "right_iris_x": 0.65, "right_iris_y": 0.45, "timestamp": 100},
            {"left_iris_x": 0.55, "left_iris_y": 0.55,
             "right_iris_x": 0.85, "right_iris_y": 0.55, "timestamp": 200},
        ],
        "fixed_points": sample_iris_points,
        "calib_points": [
            {key: value for key, value in point.items() if key not in ("point_x", "point_y")}
            for point in sample_iris_points
        ],
        "screen_width": 1000,
        "screen_height": 600,
    }

    resp = client.post("/api/session/batch_predict",
                       data=json.dumps(payload),
                       content_type="application/json")
    assert resp.status_code == 200

    data = resp.get_json()
    assert set(data) == {"predictions", "metrics"}
    assert len(data["predictions"]) == len(payload["iris_tracking_data"])
    assert data["metrics"]["session"]["prediction_count"] == len(payload["iris_tracking_data"])
    assert data["metrics"]["calibration"]["samples"] == len(payload["calib_points"])
    assert data["metrics"]["calibration"]["points"] == 5
    assert isinstance(data["metrics"]["calibration"]["mean_error_px"], (int, float))
    for p, sample in zip(data["predictions"], payload["iris_tracking_data"]):
        assert "predicted_x" in p
        assert "predicted_y" in p
        assert p["timestamp"] == sample["timestamp"]


def test_batch_predict_rejects_get(client):
    assert client.get("/api/session/batch_predict").status_code == 405


def test_batch_predict_handles_bad_json(client):
    resp = client.post("/api/session/batch_predict",
                       data="not json",
                       content_type="application/json")
    assert resp.status_code == 500
