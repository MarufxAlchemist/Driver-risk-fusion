"""Mock API: every endpoint in docs/05_api_contract.md, the error envelope, the scripted
WebSocket sequence, and the OpenAPI snapshot."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

from driverisk.data import schema as S
from driverisk.serving import schemas as M
from driverisk.serving.mock_app import create_app
from driverisk.serving.scripted import example_alert, scripted_messages
from driverisk.utils.paths import repo_root

KEY = "test-key"
H = {"X-API-Key": KEY}
TRIP_BODY = {
    "driver_id": "drv_demo",
    "device": {"type": "laptop_webcam", "model": "dev", "mount": "windshield_center"},
    "contract_version": S.CONTRACT_VERSION,
    "sensors": {"camera": True, "imu": True, "gps": True},
}


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(api_key=KEY, stream_delay_s=0.0))


@pytest.fixture
def trip_id(client: TestClient) -> str:
    return client.post("/v1/trips", json=TRIP_BODY, headers=H).json()["trip_id"]


def _err(resp, status: int, code: str) -> None:
    assert resp.status_code == status, resp.text
    assert resp.json()["error"]["code"] == code


def test_openapi_matches_snapshot() -> None:
    snapshot = (repo_root() / "docs" / "openapi_snapshot.json").read_text(encoding="utf-8")
    current = json.dumps(create_app().openapi(), indent=2, sort_keys=True) + "\n"
    assert current == snapshot, "API schema changed: run scripts/update_openapi_snapshot.py"


def test_health_needs_no_key(client: TestClient) -> None:
    body = client.get("/v1/health").json()
    assert body["status"] == "ok" and body["contract_version"] == S.CONTRACT_VERSION


@pytest.mark.parametrize(
    ("method", "path"),
    [("get", "/v1/trips"), ("post", "/v1/drivers"), ("get", "/v1/drivers/drv_demo")],
)
def test_bad_key_is_401(client: TestClient, method: str, path: str) -> None:
    _err(getattr(client, method)(path), 401, "BAD_API_KEY")
    _err(getattr(client, method)(path, headers={"X-API-Key": "nope"}), 401, "BAD_API_KEY")


def test_driver_lifecycle(client: TestClient) -> None:
    created = client.post("/v1/drivers", headers=H)
    assert created.status_code == 201
    driver = M.Driver.model_validate(created.json())
    assert driver.calibration.status == "calibrating" and not driver.calibration.personalized
    assert client.get(f"/v1/drivers/{driver.driver_id}", headers=H).status_code == 200
    base = M.BaselineSummary.model_validate(
        client.get(f"/v1/drivers/{driver.driver_id}/baseline", headers=H).json()
    )
    assert base.stats
    again = client.post(f"/v1/drivers/{driver.driver_id}/calibrate", headers=H).json()
    assert again["calibration"]["windows_collected"] == 0
    _err(client.get("/v1/drivers/drv_nope", headers=H), 404, "DRIVER_NOT_FOUND")


def test_trip_lifecycle(client: TestClient) -> None:
    started = client.post("/v1/trips", json=TRIP_BODY, headers=H)
    assert started.status_code == 201
    out = M.TripStartResponse.model_validate(started.json())
    assert out.stream_url == f"/v1/trips/{out.trip_id}/stream"
    assert client.get(f"/v1/trips/{out.trip_id}", headers=H).json()["ended_at"] is None
    assert [t["trip_id"] for t in client.get("/v1/trips?driver_id=drv_demo", headers=H).json()] == [
        out.trip_id
    ]
    assert client.get("/v1/trips?driver_id=drv_other", headers=H).json() == []
    M.TripSummary.model_validate(client.get(f"/v1/trips/{out.trip_id}/summary", headers=H).json())
    ended = client.post(f"/v1/trips/{out.trip_id}/end", headers=H)
    M.TripSummary.model_validate(ended.json())
    _err(client.post(f"/v1/trips/{out.trip_id}/end", headers=H), 409, "TRIP_ALREADY_ENDED")
    _err(client.get("/v1/trips/trp_nope", headers=H), 404, "TRIP_NOT_FOUND")


def test_trip_start_validation(client: TestClient) -> None:
    _err(
        client.post("/v1/trips", json={**TRIP_BODY, "contract_version": "9.9"}, headers=H),
        400,
        "CONTRACT_VERSION_MISMATCH",
    )
    _err(
        client.post("/v1/trips", json={**TRIP_BODY, "driver_id": "drv_nope"}, headers=H),
        404,
        "DRIVER_NOT_FOUND",
    )
    resp = client.post("/v1/trips", json={"driver_id": "drv_demo"}, headers=H)
    _err(resp, 422, "VALIDATION_ERROR")


def _step(n_v: int = S.DV, n_m: int = S.DM) -> dict:
    return {"x_v": [0.1] * n_v, "x_m": [None] * n_m, "mask_v": True, "mask_m": False}


def test_steps_batch(client: TestClient, trip_id: str) -> None:
    ok = client.post(
        f"/v1/trips/{trip_id}/steps",
        json={"contract_version": S.CONTRACT_VERSION, "t0": 120.0, "steps": [_step()] * 5},
        headers=H,
    )
    assert ok.json() == {"accepted": 5, "t_next": pytest.approx(120.5)}


def test_steps_wrong_lengths_are_422(client: TestClient, trip_id: str) -> None:
    for step in (_step(n_v=15), _step(n_m=13)):
        resp = client.post(
            f"/v1/trips/{trip_id}/steps",
            json={"contract_version": S.CONTRACT_VERSION, "t0": 0, "steps": [step]},
            headers=H,
        )
        _err(resp, 422, "VALIDATION_ERROR")


def test_steps_too_many_is_invalid_window(client: TestClient, trip_id: str) -> None:
    body = {
        "contract_version": S.CONTRACT_VERSION,
        "t0": 0,
        "steps": [_step()] * (M.MAX_STEPS_PER_BATCH + 1),
    }
    _err(client.post(f"/v1/trips/{trip_id}/steps", json=body, headers=H), 400, "INVALID_WINDOW")


def test_alert_report_and_list(client: TestClient, trip_id: str) -> None:
    alert = example_alert(trip_id, "drv_demo", "alt_0001")
    posted = client.post(
        f"/v1/trips/{trip_id}/alerts", json={"alert": alert.model_dump(mode="json")}, headers=H
    )
    assert posted.status_code == 201
    listed = client.get(f"/v1/trips/{trip_id}/alerts", headers=H).json()
    assert [a["alert_id"] for a in listed] == ["alt_0001"]


def test_replay_unknown_trip_and_paths_are_404(
    client: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DRIVERISK_DATA_DIR", str(tmp_path))
    for bad_id in (
        "own_d03_20261120_02",
        "../own_d01_20261227_01",
        "data/processed/own/own_d01_20261227_01.parquet",
    ):
        resp = client.post(
            "/v1/replay",
            json={"trip_id": bad_id, "driver_id": "drv_demo"},
            headers=H,
        )
        _err(resp, 404, "TRIP_NOT_FOUND")


def test_replay_streams_processed_trip(
    client: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from driverisk.data.stubs import make_stub_trip, write_trip
    from driverisk.utils.config import load_config

    processed_own = tmp_path / "processed" / "own"
    processed_own.mkdir(parents=True)
    stub_cfg = load_config("stub")
    stub_cfg = {**stub_cfg, "duration_s": [12, 12], "segment_s": [6, 6]}
    trip = make_stub_trip(np.random.default_rng(0), "own", "d01", 1, stub_cfg)
    write_trip(trip, processed_own)
    raw_trip_id = trip.manifest_row["trip_id"]
    monkeypatch.setenv("DRIVERISK_DATA_DIR", str(tmp_path))

    resp = client.post(
        "/v1/replay",
        json={"trip_id": raw_trip_id, "driver_id": "drv_demo", "speed": 100.0},
        headers=H,
    )
    assert resp.status_code == 201, resp.text
    replay_trip_id = resp.json()["trip_id"]
    assert resp.json()["stream_url"] == f"/v1/trips/{replay_trip_id}/stream"

    adapter = TypeAdapter(M.WsMessage)
    with client.websocket_connect(f"/v1/trips/{replay_trip_id}/stream?token={KEY}") as ws:
        received = []
        while True:
            try:
                received.append(adapter.validate_json(ws.receive_text()))
            except Exception:
                break

    assert any(m.type == "status" for m in received)
    assert received[-1] == M.TripEndedMessage(trip_id=replay_trip_id)
    assert client.get(f"/v1/trips/{replay_trip_id}", headers=H).json()["ended_at"] is not None

    statuses = [m for m in received if isinstance(m, M.StatusMessage)]
    assert all(s.calibration == "calibrating" for s in statuses)
    stream_alerts = [m.alert for m in received if isinstance(m, M.AlertMessage)]
    assert all(a.personalized is False for a in stream_alerts)

    summary = M.TripSummary.model_validate(
        client.get(f"/v1/trips/{replay_trip_id}/summary", headers=H).json()
    )
    assert summary.trip_id == replay_trip_id
    assert summary.duration_s > 0
    assert summary.route is None
    assert summary.baseline_comparison.personalized is False
    alerts = client.get(f"/v1/trips/{replay_trip_id}/alerts", headers=H).json()
    assert len(alerts) == len(stream_alerts)


def test_replay_two_connections_do_not_duplicate_alerts(
    client: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from driverisk.data.stubs import make_stub_trip, write_trip
    from driverisk.utils.config import load_config

    processed_own = tmp_path / "processed" / "own"
    processed_own.mkdir(parents=True)
    stub_cfg = load_config("stub")
    stub_cfg = {**stub_cfg, "duration_s": [12, 12], "segment_s": [6, 6]}
    trip = make_stub_trip(np.random.default_rng(0), "own", "d01", 1, stub_cfg)
    write_trip(trip, processed_own)
    raw_trip_id = trip.manifest_row["trip_id"]
    monkeypatch.setenv("DRIVERISK_DATA_DIR", str(tmp_path))

    resp = client.post(
        "/v1/replay",
        json={"trip_id": raw_trip_id, "driver_id": "drv_demo", "speed": 100.0},
        headers=H,
    )
    replay_trip_id = resp.json()["trip_id"]
    adapter = TypeAdapter(M.WsMessage)
    url = f"/v1/trips/{replay_trip_id}/stream?token={KEY}"

    def _drain(ws) -> list[M.Alert]:
        out: list[M.Alert] = []
        while True:
            try:
                msg = adapter.validate_json(ws.receive_text())
                if isinstance(msg, M.AlertMessage):
                    out.append(msg.alert)
            except Exception:
                break
        return out

    with client.websocket_connect(url) as ws1, client.websocket_connect(url) as ws2:
        alerts1 = _drain(ws1)
        alerts2 = _drain(ws2)

    assert len(alerts1) > 0
    assert len(alerts1) == len(alerts2)
    stored = client.get(f"/v1/trips/{replay_trip_id}/alerts", headers=H).json()
    assert len(stored) == len(alerts1)


def test_replay_corrupt_trip_closes_with_1011(
    client: TestClient, tmp_path, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    import logging

    from starlette.websockets import WebSocketDisconnect

    processed_own = tmp_path / "processed" / "own"
    processed_own.mkdir(parents=True)
    bad_file = processed_own / "own_d01_20261227_01.parquet"
    bad_file.write_bytes(b"not a valid parquet file")
    monkeypatch.setenv("DRIVERISK_DATA_DIR", str(tmp_path))

    resp = client.post(
        "/v1/replay",
        json={"trip_id": "own_d01_20261227_01", "driver_id": "drv_demo", "speed": 100.0},
        headers=H,
    )
    assert resp.status_code == 201, resp.text
    replay_trip_id = resp.json()["trip_id"]

    with caplog.at_level(logging.ERROR):
        with client.websocket_connect(f"/v1/trips/{replay_trip_id}/stream?token={KEY}") as ws:
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws.receive_text()

    assert exc_info.value.code == 1011
    assert "Replay stream failed" in caplog.text


def test_alert_field_rules() -> None:
    base = example_alert("trp_1", "drv_1").model_dump()
    with pytest.raises(ValueError, match="horizon_s"):
        M.Alert.model_validate({**base, "kind": "detected"})  # detected needs horizon 0
    with pytest.raises(ValueError, match="horizon_s"):
        M.Alert.model_validate({**base, "horizon_s": 4})
    with pytest.raises(ValueError):
        M.Alert.model_validate({**base, "risk_score": 1.2})
    with pytest.raises(ValueError):
        M.Alert.model_validate({**base, "type": "texting"})
    ok = M.Alert.model_validate({**base, "kind": "detected", "horizon_s": 0})
    assert ok.kind == "detected"


def test_alert_types_follow_event_state_taxonomy() -> None:
    """ADR-0007 part 2: event alerts use event names, state alerts use class names."""
    from typing import get_args

    assert get_args(M.AlertType) == (*S.EVENT_TYPES, *S.CLASSES[1:])
    assert M.EVENT_ALERT_TYPES == S.EVENT_TYPES
    assert M.STATE_ALERT_TYPES == S.CLASSES[1:]


def test_predictive_alerts_only_for_event_types() -> None:
    base = example_alert("trp_1", "drv_1").model_dump()
    assert base["kind"] == "predictive" and base["type"] in S.EVENT_TYPES
    for state in S.CLASSES[1:]:
        with pytest.raises(ValueError, match="predictive"):
            M.Alert.model_validate({**base, "type": state})
        # the same state alert is fine once it is a detected one
        ok = M.Alert.model_validate({**base, "type": state, "kind": "detected", "horizon_s": 0})
        assert ok.type == state


def test_old_alert_names_are_gone() -> None:
    base = example_alert("trp_1", "drv_1").model_dump()
    with pytest.raises(ValueError):
        M.Alert.model_validate({**base, "type": "aggressive_accel"})
    assert M.Alert.model_validate({**base, "type": "harsh_accel"}).type == "harsh_accel"


def test_contract_example_numbers() -> None:
    ev = example_alert("trp_1", "drv_1").reason.evidence
    for e in ev:
        assert e.z == pytest.approx((e.value - e.baseline_mean) / e.baseline_std, abs=0.05)


def test_scripted_sequence_order() -> None:
    kinds = [m.type for m in scripted_messages("trp_1", "drv_1")]
    assert kinds[0] == "status" and kinds[-1] == "trip_ended"
    order = [kinds.index(k) for k in ("alert", "degraded", "recovered")]
    assert order == sorted(order)
    calib = [m.calibration for m in scripted_messages("trp_1", "drv_1") if m.type == "status"]
    assert calib[0] == "calibrating" and calib[-1] == "ready"
    # while the camera is degraded, status reports motion only
    degraded = kinds.index("degraded")
    assert scripted_messages("trp_1", "drv_1")[degraded + 1].modalities_used == ["motion"]


def test_websocket_streams_scripted_sequence(client: TestClient, trip_id: str) -> None:
    adapter = TypeAdapter(M.WsMessage)
    with client.websocket_connect(f"/v1/trips/{trip_id}/stream?token={KEY}") as ws:
        received = []
        while True:
            try:
                received.append(adapter.validate_json(ws.receive_text()))
            except Exception:  # server closes after trip_ended
                break
    assert [m.type for m in received] == [m.type for m in scripted_messages(trip_id, "drv_demo")]


def test_websocket_rejects_bad_token_and_unknown_trip(client: TestClient, trip_id: str) -> None:
    from starlette.websockets import WebSocketDisconnect

    for url in (f"/v1/trips/{trip_id}/stream?token=bad", f"/v1/trips/trp_nope/stream?token={KEY}"):
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(url):
            pass


def test_ws_messages_reject_garbage() -> None:
    adapter = TypeAdapter(M.WsMessage)
    with pytest.raises(ValueError):
        adapter.validate_python({"type": "status", "t": 1.0})
    with pytest.raises(ValueError):
        adapter.validate_python({"type": "unknown"})


def test_dashboard_shell_is_served(client: TestClient) -> None:
    page = client.get("/dashboard/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    for needle in ('id="gauge"', 'id="alerts"', "/v1/trips", "?token="):
        assert needle in page.text
    # Alert text comes from the server; it must never be inserted as markup.
    assert "innerHTML" not in page.text


def test_trip_is_marked_ended_once_its_stream_has_finished(
    client: TestClient, trip_id: str
) -> None:
    assert client.get(f"/v1/trips/{trip_id}", headers=H).json()["ended_at"] is None
    with client.websocket_connect(f"/v1/trips/{trip_id}/stream?token={KEY}") as ws:
        while True:
            try:
                ws.receive_text()
            except Exception:  # the server closes after trip_ended
                break
    assert client.get(f"/v1/trips/{trip_id}", headers=H).json()["ended_at"] is not None
    _err(client.post(f"/v1/trips/{trip_id}/end", headers=H), 409, "TRIP_ALREADY_ENDED")


def test_demo_driver_profile_agrees_with_the_scripted_stream(client: TestClient) -> None:
    """The stream says calibration is ready and the alert is personalized; so must the profile."""
    demo = M.Driver.model_validate(client.get("/v1/drivers/drv_demo", headers=H).json())
    assert demo.calibration.status == "ready" and demo.calibration.personalized
    fresh = M.Driver.model_validate(client.post("/v1/drivers", headers=H).json())
    assert fresh.calibration.status == "calibrating"  # new drivers still start cold
