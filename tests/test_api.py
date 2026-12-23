from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from explanation import explainer


PROJECT_ROOT = Path(__file__).parent.parent


@pytest.fixture
def llm_calls(monkeypatch):
    calls = []

    def offline(prompt_data):
        calls.append(prompt_data["cluster_id"])
        raise RuntimeError("offline test")

    monkeypatch.setattr(explainer, "_explain_with_langchain", offline)
    return calls


@pytest.fixture
def audit_entries(monkeypatch):
    entries = []
    monkeypatch.setattr(api_main, "append_audit_entry", lambda **entry: entries.append(entry))
    return entries


@pytest.fixture
def client(monkeypatch, llm_calls, audit_entries):
    monkeypatch.chdir(PROJECT_ROOT)
    return TestClient(api_main.app)


@pytest.fixture(scope="module")
def held_out():
    df = pd.read_csv(PROJECT_ROOT / "data/held_out.csv", dtype=str).fillna("")
    return df.to_dict("records")


def _independent(records, count):
    return [r for r in records if r["account_id"].startswith("indep_")][:count]


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("count", [0, 1, 2])
def test_batch_without_linked_accounts_returns_no_clusters(client, held_out, audit_entries, count):
    response = client.post("/evaluate", json={"accounts": _independent(held_out, count)})

    assert response.status_code == 200
    assert response.json() == {"clusters": []}
    assert audit_entries[0]["request_payload"] == {"account_count": count}


def test_held_out_batch(client, held_out, llm_calls, audit_entries):
    response = client.post("/evaluate", json={"accounts": held_out})

    assert response.status_code == 200
    clusters = response.json()["clusters"]
    flagged = [c for c in clusters if c["flagged"]]
    assert 0 < len(flagged) < len(clusters)

    for cluster in clusters:
        is_monitor = cluster["explanation"]["recommended_action"] == "monitor"
        assert is_monitor != cluster["flagged"]
        assert bool(cluster["flagged_by"]) == cluster["flagged"]

    assert sorted(llm_calls) == sorted(c["cluster_id"] for c in flagged)
    assert len(audit_entries[0]["response_payload"]["clusters"]) == len(clusters)


def test_missing_field_is_rejected(client):
    assert client.post("/evaluate", json={"accounts": [{"account_id": "a"}]}).status_code == 422
