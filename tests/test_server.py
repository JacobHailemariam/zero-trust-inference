import json

import pytest
from fastapi.testclient import TestClient

from zti.engine.generate import weight_hash
from zti.engine.server import SignedLog, create_app, load_or_create_key, public_key_hex, verify_log_line


@pytest.fixture
def setup(engine, tmp_path):
    key = load_or_create_key(tmp_path / "keys" / "server.pem")
    log_path = tmp_path / "log.jsonl"
    client = TestClient(create_app(engine, SignedLog(log_path, key)))
    return client, key, log_path, engine


def test_registered_hash(setup):
    client, _, _, engine = setup
    assert client.get("/registered-hash").json() == {"weight_hash": weight_hash(engine.model)}


def test_generate_returns_records_and_signs_log(setup):
    client, key, log_path, _ = setup
    body = {"prompt_ids": [[5, 6, 7], [9]], "seeds": [1, 2], "temperature": 0.7, "max_new_tokens": 6}
    resp = client.post("/generate", json=body)
    assert resp.status_code == 200
    records = resp.json()["records"]
    assert len(records) == 2 and all(len(r["output_ids"]) == 6 for r in records)

    lines = log_path.read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["entry"]["records"] == records
    assert verify_log_line(lines[0], public_key_hex(key))


def test_tampered_log_line_fails(setup):
    client, key, log_path, _ = setup
    client.post("/generate", json={"prompt_ids": [[5]], "seeds": [1], "temperature": 0, "max_new_tokens": 3})
    item = json.loads(log_path.read_text().splitlines()[0])
    item["entry"]["records"][0]["logprobs"][0] += 0.01
    assert not verify_log_line(json.dumps(item), public_key_hex(key))


def test_wrong_public_key_fails(setup, tmp_path):
    client, _, log_path, _ = setup
    client.post("/generate", json={"prompt_ids": [[5]], "seeds": [1], "temperature": 0, "max_new_tokens": 3})
    other = load_or_create_key(tmp_path / "other.pem")
    assert not verify_log_line(log_path.read_text().splitlines()[0], public_key_hex(other))


def test_key_reloads_and_public_key_file(tmp_path):
    path = tmp_path / "k.pem"
    a = load_or_create_key(path)
    b = load_or_create_key(path)
    assert public_key_hex(a) == public_key_hex(b)
    assert path.with_suffix(".pub").read_text().strip() == public_key_hex(a)


@pytest.mark.parametrize("body", [
    {"prompt_ids": [[5], [6]], "seeds": [1], "temperature": 0, "max_new_tokens": 3},
    {"prompt_ids": [[]], "seeds": [1], "temperature": 0, "max_new_tokens": 3},
    {"prompt_ids": [[5]], "seeds": [1], "temperature": -1, "max_new_tokens": 3},
])
def test_bad_requests_rejected(setup, body):
    client, _, log_path, _ = setup
    assert client.post("/generate", json=body).status_code == 422
    assert not log_path.exists() or log_path.read_text() == ""
