"""API behaviour: prediction, feedback rules, reads and route precedence.

A stub registry stands in for the four real models so the suite needs neither
the checkpoints nor torch inference time.
"""

from __future__ import annotations

import pytest

from app.api.deps import get_registry
from app.ml.registry import EnsembleResult, LoadedModel, ModelPrediction

MODEL_NAMES = ["model_a", "model_b"]

pytestmark = pytest.mark.anyio


class StubRegistry:
    """Returns a fixed ranking, so assertions can be exact."""

    def __init__(self, failing: set[str] | None = None) -> None:
        self.failing = failing or set()
        self.is_ready = True
        self.num_classes = 226

    @property
    def reference(self):
        return LoadedModel(
            name=MODEL_NAMES[0],
            path=__import__("pathlib").Path("stub.pt"),
            model=None,
            input_dim=300,
            num_classes=226,
            target_len=50,
            include_mask=True,
        )

    def predict(self, features, miss_ratio, top_k):
        assert features.shape == (50, 300)
        ranking = [(0, 0.7), (1, 0.2), (2, 0.05), (3, 0.03), (4, 0.02)][:top_k]
        per_model = []
        for name in MODEL_NAMES:
            if name in self.failing:
                per_model.append(ModelPrediction(name=name, error="stub failure"))
            else:
                per_model.append(ModelPrediction(name=name, top_k=ranking))
        used = len(MODEL_NAMES) - len(self.failing)
        return EnsembleResult(
            top_k=ranking, per_model=per_model, miss_ratio=miss_ratio, num_models_used=used
        )


def use_stub(client, registry=None):
    client.app.dependency_overrides[get_registry] = lambda: registry or StubRegistry()


async def predict(client, landmark_sequence, **kwargs):
    use_stub(client, kwargs.pop("registry", None))
    body = {"landmarks": landmark_sequence(**kwargs)}
    return await client.post("/api/predict", json=body)


# --- predict --------------------------------------------------------------


async def test_predict_returns_ranked_labels_with_names(client, landmark_sequence):
    response = await predict(client, landmark_sequence)
    assert response.status_code == 200
    body = response.json()

    assert body["top1"] == {
        "label": 0,
        "prob": 0.7,
        "label_tr": "abla",
        "label_en": "sister",
    }
    assert len(body["top5"]) == 5
    assert set(body["models"]) == set(MODEL_NAMES)
    assert body["num_models_used"] == 2
    assert isinstance(body["prediction_id"], int)


async def test_predict_reports_the_landmark_miss_rate(client, landmark_sequence):
    response = await predict(client, landmark_sequence, frames=50, miss_rate=0.2, seed=5)
    assert 10 < response.json()["miss_percent"] < 30


async def test_predict_surfaces_a_failing_member_without_failing_the_request(
    client, landmark_sequence
):
    response = await predict(client, landmark_sequence, registry=StubRegistry(failing={"model_b"}))
    assert response.status_code == 200
    body = response.json()
    assert body["models"]["model_b"]["error"] == "stub failure"
    assert body["models"]["model_a"]["top1"]["label"] == 0
    assert body["num_models_used"] == 1


async def test_predict_rejects_a_malformed_sequence(client):
    use_stub(client)
    response = await client.post("/api/predict", json={"landmarks": [[[0.1, 0.2]] * 75]})
    assert response.status_code == 400
    assert "expected landmarks shaped" in response.json()["detail"]


async def test_predict_rejects_an_empty_sequence(client):
    use_stub(client)
    response = await client.post("/api/predict", json={"landmarks": []})
    assert response.status_code == 422


async def test_predict_without_models_is_unavailable(client, landmark_sequence):
    # No dependency override: the real registry is absent from app.state.
    response = await client.post("/api/predict", json={"landmarks": landmark_sequence()})
    assert response.status_code == 503


# --- feedback -------------------------------------------------------------


async def test_feedback_round_trip(client, landmark_sequence):
    prediction_id = (await predict(client, landmark_sequence)).json()["prediction_id"]

    created = await client.post(
        "/api/feedback",
        json={
            "prediction_id": prediction_id,
            "is_correct": False,
            "correct_label": 42,
            "correct_label_text": "cocuk",
            "confidence": "sure",
        },
    )
    assert created.status_code == 201
    assert created.json()["correct_label"] == 42

    read = await client.get(f"/api/feedback/{prediction_id}")
    assert read.status_code == 200
    assert read.json()["is_correct"] is False


async def test_a_prediction_can_only_be_rated_once(client, landmark_sequence):
    prediction_id = (await predict(client, landmark_sequence)).json()["prediction_id"]
    body = {"prediction_id": prediction_id, "is_correct": True}

    assert (await client.post("/api/feedback", json=body)).status_code == 201
    assert (await client.post("/api/feedback", json=body)).status_code == 409


async def test_feedback_on_an_unknown_prediction_is_not_found(client):
    response = await client.post(
        "/api/feedback", json={"prediction_id": 999999, "is_correct": True}
    )
    assert response.status_code == 404


async def test_unrated_prediction_has_no_feedback(client, landmark_sequence):
    prediction_id = (await predict(client, landmark_sequence)).json()["prediction_id"]
    assert (await client.get(f"/api/feedback/{prediction_id}")).status_code == 404


async def test_invalid_confidence_value_is_rejected(client, landmark_sequence):
    prediction_id = (await predict(client, landmark_sequence)).json()["prediction_id"]
    response = await client.post(
        "/api/feedback",
        json={"prediction_id": prediction_id, "is_correct": True, "confidence": "maybe"},
    )
    assert response.status_code == 422


# --- detailed feedback ----------------------------------------------------


async def test_detailed_feedback_writes_one_row_per_model(client, landmark_sequence):
    prediction_id = (await predict(client, landmark_sequence)).json()["prediction_id"]

    response = await client.post(
        "/api/feedback/detailed",
        json={
            "prediction_id": prediction_id,
            "ensemble_feedback": {"prediction_id": prediction_id, "is_correct": True},
            "model_feedbacks": [
                {"model_name": name, "is_correct": True, "predicted_label": 0}
                for name in MODEL_NAMES
            ],
        },
    )
    assert response.status_code == 201
    assert response.json()["model_feedbacks_count"] == 2


async def test_detailed_feedback_naming_an_absent_model_writes_nothing(client, landmark_sequence):
    prediction_id = (await predict(client, landmark_sequence)).json()["prediction_id"]

    response = await client.post(
        "/api/feedback/detailed",
        json={
            "prediction_id": prediction_id,
            "ensemble_feedback": {"prediction_id": prediction_id, "is_correct": True},
            "model_feedbacks": [{"model_name": "ghost", "is_correct": True}],
        },
    )
    assert response.status_code == 400
    assert "ghost" in response.json()["detail"]
    # The rejected call must not have left a partial record behind.
    assert (await client.get(f"/api/feedback/{prediction_id}")).status_code == 404


# --- reads ----------------------------------------------------------------


async def test_prediction_detail_lists_every_member(client, landmark_sequence):
    prediction_id = (await predict(client, landmark_sequence)).json()["prediction_id"]

    response = await client.get(f"/api/predictions/{prediction_id}")
    assert response.status_code == 200
    body = response.json()
    assert set(body["models"]) == set(MODEL_NAMES)
    assert body["ensemble_top1_tr"] == "abla"
    assert body["has_feedback"] is False


async def test_recent_is_not_parsed_as_a_prediction_id(client, landmark_sequence):
    """``/predictions/recent`` must be matched before ``/predictions/{id}``."""
    await predict(client, landmark_sequence)
    response = await client.get("/api/predictions/recent?limit=5")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


async def test_recent_returns_newest_first(client, landmark_sequence):
    first = (await predict(client, landmark_sequence, seed=1)).json()["prediction_id"]
    second = (await predict(client, landmark_sequence, seed=2)).json()["prediction_id"]

    ids = [row["id"] for row in (await client.get("/api/predictions/recent")).json()]
    assert ids.index(second) < ids.index(first)


async def test_recent_rejects_an_out_of_range_limit(client):
    assert (await client.get("/api/predictions/recent?limit=0")).status_code == 422
    assert (await client.get("/api/predictions/recent?limit=999")).status_code == 422


async def test_unknown_prediction_is_not_found(client):
    assert (await client.get("/api/predictions/999999")).status_code == 404


# --- metadata -------------------------------------------------------------


async def test_health_reports_a_degraded_service_when_no_model_is_loaded(client):
    response = await client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "degraded"


async def test_labels_endpoint_serves_the_whole_vocabulary(client):
    body = (await client.get("/api/labels")).json()
    assert body["count"] == 226
    assert body["labels"][0] == {"label": 0, "tr": "abla", "en": "sister"}


async def test_every_route_is_reachable_without_the_api_prefix(client):
    assert (await client.get("/health")).status_code == 200
    assert (await client.get("/labels")).status_code == 200


async def test_openapi_documents_the_api_prefix_only(client):
    paths = (await client.get("/api/openapi.json")).json()["paths"]
    assert paths
    assert all(path.startswith("/api") for path in paths)
