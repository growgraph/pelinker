"""HTTP routes of :func:`pelinker.cli.server.create_app` over a dumped stub linker.

The artifact is a real ``Linker`` dumped and loaded through the server's lifespan;
only ``Linker.predict`` is replaced, so no encoder or spaCy pipeline is needed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import pelinker
from pelinker.cli.server import ServerCliConfig, create_app
from pelinker.core.config import EmbeddingModelMetadata, KBConfig
from pelinker.linker.direction_head import ConstantDirection, DirectionHead
from pelinker.model import LINKER_FORMAT_VERSION, Linker, LinkerPredictResult

_ENTITY_ROW: dict[str, object] = {
    "mention": "suppress",
    "a": 3,
    "b": 11,
    "a_abs": 103,
    "b_abs": 111,
    "itext": 0,
    "ichunk": 0,
    "word_grouping": None,
    "lemma": "suppress",
    "entity_id_predicted": "kb::C0001",
    "score": 0.9,
    "pca_residual": 0.1,
    "pca_mahalanobis": 0.2,
    "pca_spectral_entropy": 0.3,
    "anomaly_score_max_z": 0.4,
    "projection_score": 0.5,
    "direction_predicted": "inverse",
    "direction_score": 0.85,
    "mention_source_index": 0,
}
_LOW_SCORE_ROW: dict[str, object] = {
    **_ENTITY_ROW,
    "mention": "secrete",
    "score": 0.05,
}
_DEBUG_ROW: dict[str, object] = {"mention": "suppress", "screener_pass": True}


@pytest.fixture()
def artifact_base(tmp_path: Path) -> Path:
    """Dump the smallest linker the server can describe; return the path without ``.gz``."""
    linker = Linker(
        embedding_metadata=EmbeddingModelMetadata.from_single("scibert", "-1"),
        kb_config=KBConfig(name="kb", version="1.0.0", created_at=date(2026, 1, 1)),
    )
    linker.vocabulary = ["suppress", "secrete"]
    linker.cluster_id_to_entity_id = {0: "kb::C0001", 1: "kb::C0002"}
    base = tmp_path / "linker"
    linker.dump(base)
    return base


@pytest.fixture()
def predict_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_predict(
        self: Linker, texts: list[str], **kwargs: Any
    ) -> LinkerPredictResult:
        calls.append({"texts": texts, **kwargs})
        debug = [dict(_DEBUG_ROW)] if kwargs.get("include_mention_anomaly") else None
        return LinkerPredictResult(
            entities=[dict(_ENTITY_ROW), dict(_LOW_SCORE_ROW)],
            debug_mentions=debug,
        )

    monkeypatch.setattr(Linker, "predict", fake_predict)
    return calls


@pytest.fixture()
def client(
    artifact_base: Path, predict_calls: list[dict[str, Any]]
) -> Iterator[TestClient]:
    cfg = ServerCliConfig(model_file_spec=str(artifact_base), thr_score=0.3)
    with TestClient(create_app(cfg)) as c:
        yield c


def test_openapi_reports_package_version(client: TestClient) -> None:
    assert client.app.version == pelinker.__version__  # type: ignore[attr-defined]
    assert client.get("/openapi.json").json()["info"]["version"] == (
        pelinker.__version__
    )


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_info_reports_versions_and_artifact_identity(
    client: TestClient, artifact_base: Path
) -> None:
    r = client.get("/info")
    assert r.status_code == 200
    info = r.json()
    gz = artifact_base.with_name(artifact_base.name + ".gz")
    assert info["package_version"] == pelinker.__version__
    assert info["artifact"] == {
        "path": str(gz),
        "sha256": hashlib.sha256(gz.read_bytes()).hexdigest(),
        "size_bytes": gz.stat().st_size,
        "format_version": LINKER_FORMAT_VERSION,
    }
    assert info["resolved_model_path"] == str(artifact_base)
    assert info["embedding_metadata"] == {
        "sources": [{"model_type": "scibert", "layers_spec": "-1"}]
    }
    assert info["kb"]["name"] == "kb"
    assert info["kb"]["created_at"] == "2026-01-01"
    assert info["vocabulary_size"] == 2
    assert info["cluster_count"] == 2
    assert info["transform_config"] is None
    assert info["emits_direction"] is False
    assert info["nlp_model_name"] == "en_core_web_lg"


def test_model(client: TestClient) -> None:
    r = client.get("/model")
    assert r.status_code == 200
    assert r.json() == {
        "embedding_metadata": {
            "sources": [{"model_type": "scibert", "layers_spec": "-1"}]
        },
        "nlp_model_name": "en_core_web_lg",
    }


def test_link_filters_by_threshold_and_uses_public_fields(
    client: TestClient, predict_calls: list[dict[str, Any]]
) -> None:
    r = client.post("/link", json={"text": "TAMs suppress T cells."})
    assert r.status_code == 200
    entities = r.json()["entities"]
    assert [e["mention"] for e in entities] == ["suppress"]
    row = entities[0]
    assert (row["a"], row["b"]) == (103, 111)
    assert (row["direction_predicted"], row["direction_score"]) == ("inverse", 0.85)
    for hidden in ("pca_residual", "projection_score", "word_grouping", "a_abs"):
        assert hidden not in row
    (call,) = predict_calls
    assert call["texts"] == ["TAMs suppress T cells."]
    assert call["threshold"] == 0.3
    assert call["use_gpu"] is False


def test_link_request_overrides_server_defaults(
    client: TestClient, predict_calls: list[dict[str, Any]]
) -> None:
    r = client.post(
        "/link", json={"texts": ["a", "b"], "thr_score": 0.01, "max_length": 64}
    )
    assert r.status_code == 200
    assert len(r.json()["entities"]) == 2
    (call,) = predict_calls
    assert call["texts"] == ["a", "b"]
    assert call["threshold"] == 0.01
    assert call["max_length"] == 64


def test_link_debug_adds_mention_diagnostics(
    client: TestClient, predict_calls: list[dict[str, Any]]
) -> None:
    r = client.post(
        "/link/debug",
        json={
            "text": "TAMs suppress T cells.",
            "include_entity_anomaly_metrics": True,
            "kb_validation": True,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["mention_anomaly"] == [_DEBUG_ROW]
    (row,) = body["entities"]
    assert row["pca_residual"] == 0.1
    assert (row["a"], row["b"]) == (3, 11)
    (call,) = predict_calls
    assert call["include_mention_anomaly"] is True
    assert call["include_prediction_kb_validation"] is True


@pytest.mark.parametrize(
    ("route", "payload"),
    [
        ("/link", {}),
        ("/link", {"texts": []}),
        ("/link", {"texts": ["ok", "  "]}),
        ("/link", {"text": "ok", "max_length": 0}),
        ("/link/debug", {"thr_score": 0.5}),
    ],
)
def test_malformed_payload_is_rejected(
    client: TestClient,
    predict_calls: list[dict[str, Any]],
    route: str,
    payload: dict[str, Any],
) -> None:
    r = client.post(route, json=payload)
    assert r.status_code == 422
    assert predict_calls == []


def test_info_says_a_linker_with_a_direction_head_emits_direction(
    tmp_path: Path, predict_calls: list[dict[str, Any]]
) -> None:
    linker = Linker()
    linker.direction_head = DirectionHead(
        models={}, constants={0: ConstantDirection("forward", 1.0)}
    )
    base = tmp_path / "directed"
    linker.dump(base)

    with TestClient(create_app(ServerCliConfig(model_file_spec=str(base)))) as c:
        assert c.get("/info").json()["emits_direction"] is True
