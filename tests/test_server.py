import json
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

import server

client = TestClient(server.app)
SAMPLE = (Path(__file__).resolve().parents[1] / "sample_data/sample_statement.csv").read_bytes()


def post(data, **opts):
    return client.post("/api/check", content=data, headers={"X-Options": quote(json.dumps(opts))})


def test_sample_numbers_add_up():
    r = post(SAMPLE, name="s.csv").json()
    s, p = r["summary"], r["payments"]
    assert s["payments"] == len(p) == s["checked"] + s["learning"]
    assert s["total"] == pytest.approx(sum(x["amount"] for x in p)) == pytest.approx(sum(m["total"] for m in s["monthly"]))
    assert s["suspicious"] + s["unusual"] == sum(bool(x["reasons"]) for x in p) > 0
    assert client.get("/api/sample").content == SAMPLE


def test_unknown_columns_can_be_picked_by_hand():
    data = SAMPLE.replace(b"Paid To", b"Col X", 1)
    bad = post(data, name="s.csv")
    assert bad.status_code == 422 and "Col X" in bad.json()["columns"]
    fixed = {**bad.json()["chosen"], "payee": "Col X"}
    assert post(data, name="s.csv", columns=fixed).status_code == 200


@pytest.mark.parametrize("data,name", [(b"", "a.csv"), (b"junk", "a.pdf"), (b"junk", "a.xlsx"),
                                       (b"Date,Details,Amount\n01/02/2026,A,5\n", "a.csv")])
def test_bad_files_get_a_message(data, name):
    r = post(data, name=name)
    assert r.status_code == 422 and r.json()["error"]


def test_bad_options_and_size_limit(monkeypatch):
    assert client.post("/api/check", content=b"x", headers={"X-Options": "nope"}).status_code == 400
    monkeypatch.setattr(server, "MAX_BYTES", 10)
    assert post(b"x" * 11, name="a.csv").status_code == 413


def test_metrics_are_consistent():
    for m in client.get("/api/metrics").json().values():
        for a in m["app"].values():
            assert a["precision"] == pytest.approx(a["true_alerts"] / a["alerts"])
            assert a["recall"] == pytest.approx(a["true_alerts"] / a["anomalies"])


def test_page_is_served():
    assert "UPI payment check" in client.get("/").text
