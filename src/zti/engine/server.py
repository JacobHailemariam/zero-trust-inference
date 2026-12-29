"""FastAPI inference server with an Ed25519-signed request log.

Every /generate call appends one JSON line: {"entry": {...}, "signature": hex}. The signature
covers the canonical JSON of the entry, so a verifier holding only the public key can check
that the server really produced each logged record and that the log was not edited.

Run:  python -m zti.engine.server --config configs/server.yaml
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from zti.engine.generate import Engine


def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def load_or_create_key(private_path: str | Path) -> Ed25519PrivateKey:
    """Load the server's private key, or create it. The public key is written next to it as <name>.pub (hex)."""
    private_path = Path(private_path)
    if private_path.exists():
        key = serialization.load_pem_private_key(private_path.read_bytes(), password=None)
    else:
        private_path.parent.mkdir(parents=True, exist_ok=True)
        key = Ed25519PrivateKey.generate()
        private_path.write_bytes(
            key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            )
        )
    private_path.with_suffix(".pub").write_text(public_key_hex(key) + "\n")
    return key


def public_key_hex(key: Ed25519PrivateKey) -> str:
    raw = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return raw.hex()


def verify_log_line(line: str, public_key_hex_str: str) -> bool:
    """True if this log line's signature is valid under the given public key."""
    item = json.loads(line)
    public_key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex_str))
    try:
        public_key.verify(bytes.fromhex(item["signature"]), canonical_json(item["entry"]))
        return True
    except InvalidSignature:
        return False


class SignedLog:
    def __init__(self, path: str | Path, key: Ed25519PrivateKey):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key = key

    def append(self, entry: dict) -> None:
        signature = self.key.sign(canonical_json(entry)).hex()
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"entry": entry, "signature": signature}) + "\n")


class GenerateRequest(BaseModel):
    prompt_ids: list[list[int]] = Field(min_length=1)
    seeds: list[int]
    temperature: float = Field(ge=0)
    max_new_tokens: int = Field(gt=0, le=1024)


def create_app(engine: Engine, log: SignedLog, registered_hash: str | None = None) -> FastAPI:
    app = FastAPI(title="zti inference server")
    registered = registered_hash or engine.claimed_hash
    lock = threading.Lock()  # one model, one log file: serve one request at a time

    @app.get("/registered-hash")
    def get_registered_hash() -> dict:
        return {"weight_hash": registered}

    @app.post("/generate")
    def generate(req: GenerateRequest) -> dict:
        if len(req.seeds) != len(req.prompt_ids):
            raise HTTPException(status_code=422, detail="need one seed per prompt")
        if any(len(p) == 0 for p in req.prompt_ids):
            raise HTTPException(status_code=422, detail="empty prompt")
        with lock:
            records = engine.generate(req.prompt_ids, req.seeds, req.temperature, req.max_new_tokens)
            entry = {
                "time": time.time(),
                "request": req.model_dump(),
                "records": [r.to_dict() for r in records],
            }
            log.append(entry)
        return {"records": entry["records"]}

    return app


def main() -> None:
    import uvicorn
    import yaml

    from zti.engine.generate import load_engine

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/server.yaml")
    cfg = yaml.safe_load(Path(parser.parse_args().config).read_text())

    engine = load_engine(cfg["model"], cfg["precision"], cfg["attn_impl"], cfg["device"])
    key = load_or_create_key(cfg["private_key"])
    print(f"registered hash: {engine.claimed_hash}")
    print(f"public key: {public_key_hex(key)}")
    app = create_app(engine, SignedLog(cfg["log_path"], key))
    uvicorn.run(app, host=cfg["host"], port=cfg["port"])


if __name__ == "__main__":
    main()
