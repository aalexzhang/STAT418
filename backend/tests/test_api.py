import numpy as np
import pytest
from fastapi.testclient import TestClient

from main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_lists_periods(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "present" in body["periods"]
    assert body["months"] == list(range(1, 13))
    assert client.get("/ready").status_code == 200


def test_predict_every_period_and_month(client):
    periods = client.get("/health").json()["periods"]
    for period in periods:
        for month in range(1, 13):
            r = client.get("/predict", params={"period": period, "month": month})
            assert r.status_code == 200, (period, month, r.text)
            body = r.json()
            n = len(body["probability"])
            assert n > 0 and len(body["lat"]) == n and len(body["lon"]) == n
            p = np.asarray(body["probability"])
            assert np.all((p >= 0) & (p <= 1))


def test_predict_is_cached(client):
    a = client.get("/predict", params={"period": "present", "month": 6}).json()
    b = client.get("/predict", params={"period": "present", "month": 6}).json()
    assert a == b


def test_predict_gzip_only_when_accepted(client):
    params = {"period": "present", "month": 6}
    zipped = client.get("/predict", params=params, headers={"Accept-Encoding": "gzip"})
    plain = client.get("/predict", params=params, headers={"Accept-Encoding": "identity"})
    assert zipped.status_code == plain.status_code == 200
    assert zipped.headers["content-encoding"] == "gzip"
    assert "content-encoding" not in plain.headers
    assert zipped.json() == plain.json()


@pytest.mark.parametrize("params", [
    {"period": "present", "month": 0},
    {"period": "present", "month": 13},
    {"period": "present", "month": "june"},
    {"period": "2999-3000", "month": 6},
    {"period": "present"},
])
def test_predict_rejects_bad_input(client, params):
    assert client.get("/predict", params=params).status_code == 422


def test_old_regression_endpoint_removed(client):
    assert client.post("/predict", json={"year": 2024, "month": 7}).status_code == 405
