"""Tests for production readiness, Stripe HMAC webhooks, Billingo dry-run, and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from cellgemma_lab.billing_integrations import (
    evaluate_production_readiness,
    issue_billingo_invoice,
    verify_stripe_signature,
)
from cellgemma_lab.config import RuntimeConfig
from cellgemma_lab.server import create_app


def _make_stripe_sig(payload: bytes, secret: str, ts: int | None = None) -> str:
    t = int(ts if ts is not None else time.time())
    sig = hmac.new(secret.encode("utf-8"), f"{t}.".encode("utf-8") + payload, hashlib.sha256).hexdigest()
    return f"t={t},v1={sig}"


def _make_client(tmp_path: Path) -> TestClient:
    cfg = RuntimeConfig(backend="mock", allow_mock_fallback=True)
    app = create_app(config=cfg, saas_db_path=tmp_path / "prod_test.db")
    return TestClient(app)


def test_stripe_signature_verification_unit() -> None:
    secret = "whsec_test_secret_1234567890"
    body = b'{"id":"evt_1","type":"checkout.session.completed"}'
    now = 1_750_000_000

    valid_hdr = _make_stripe_sig(body, secret, ts=now)
    assert verify_stripe_signature(body, valid_hdr, secret, now_ts=now) is True
    assert verify_stripe_signature(body, valid_hdr, "wrong_secret", now_ts=now) is False
    assert verify_stripe_signature(body + b" ", valid_hdr, secret, now_ts=now) is False
    # Expired timestamp (> 300s)
    assert verify_stripe_signature(body, valid_hdr, secret, now_ts=now + 600) is False
    assert verify_stripe_signature(body, None, secret, now_ts=now) is False


def test_stripe_webhook_upgrades_plan_and_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    secret = "whsec_live_test_987654321"
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", secret)
    monkeypatch.delenv("BILLINGO_API_KEY", raising=False)
    monkeypatch.delenv("BILLINGO_BLOCK_ID", raising=False)

    client = _make_client(tmp_path)

    # Register a fresh user
    reg = client.post(
        "/api/auth/register",
        json={"email": "stripe-user@example.hu", "password": "secret123", "full_name": "Teszt Elek"},
    )
    assert reg.status_code == 200
    token = reg.json()["token"]
    user_id = reg.json()["user"]["id"]
    assert reg.json()["user"]["subscription"]["tier"] == "free"

    event = {
        "id": "evt_test_upgrade_001",
        "type": "checkout.session.completed",
        "data": {
            "object": {
                "id": "cs_test_123",
                "metadata": {"user_id": user_id, "tier": "b2c_monthly"},
            }
        },
    }
    raw = json.dumps(event).encode("utf-8")

    # 1. Tampered signature must be rejected with 400
    bad = client.post(
        "/api/billing/webhook/stripe",
        content=raw,
        headers={"Content-Type": "application/json", "Stripe-Signature": "t=123,v1=deadbeef"},
    )
    assert bad.status_code == 400

    # 2. Valid HMAC signature upgrades user and issues dry-run Billingo receipt
    good_sig = _make_stripe_sig(raw, secret)
    ok = client.post(
        "/api/billing/webhook/stripe",
        content=raw,
        headers={"Content-Type": "application/json", "Stripe-Signature": good_sig},
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["upgraded"] is True
    assert data["tier"] == "b2c_monthly"
    assert data["invoice"]["mode"] == "dry_run"
    assert data["invoice"]["amount_huf"] == 3490

    # Verify user's tier actually changed
    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["user"]["subscription"]["tier"] == "b2c_monthly"
    assert me.json()["user"]["subscription"]["monthly_quota"] == 30

    # 3. Replaying the exact same event_id is idempotent
    replay = client.post(
        "/api/billing/webhook/stripe",
        content=raw,
        headers={"Content-Type": "application/json", "Stripe-Signature": good_sig},
    )
    assert replay.status_code == 200
    assert replay.json()["duplicate"] is True


def test_billingo_dry_run_invoice(monkeypatch) -> None:
    monkeypatch.delenv("BILLINGO_API_KEY", raising=False)
    monkeypatch.delenv("BILLINGO_BLOCK_ID", raising=False)
    res = issue_billingo_invoice(
        email="labor@example.hu",
        full_name="Kis Labor Kft.",
        plan_name="Praxis Pro",
        amount_huf=24900,
        external_ref="evt_99",
    )
    assert res["mode"] == "dry_run"
    assert res["invoice_number"].startswith("DRY-")
    assert res["amount_huf"] == 24900


def test_system_readiness_endpoint_and_env_evaluation(tmp_path: Path, monkeypatch) -> None:
    for var in (
        "MEDGEMMA_SECRET_KEY",
        "CORS_ALLOW_ORIGINS",
        "SUPABASE_URL",
        "SUPABASE_SERVICE_ROLE_KEY",
        "STRIPE_SECRET_KEY",
        "STRIPE_WEBHOOK_SECRET",
        "BILLINGO_API_KEY",
        "BILLINGO_BLOCK_ID",
    ):
        monkeypatch.delenv(var, raising=False)

    client = _make_client(tmp_path)
    r = client.get("/api/system/readiness")
    assert r.status_code == 200
    payload = r.json()
    assert payload["ready"] is False
    assert payload["mode"] == "staging_sandbox"
    assert "checks" in payload
    assert len(payload["next_actions"]) >= 5

    # Now simulate all production env vars configured + live MedGemma status
    monkeypatch.setenv("MEDGEMMA_SECRET_KEY", "a" * 64)
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://leleterto.hu")
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "60")
    monkeypatch.setenv("SUPABASE_URL", "https://xyzproject.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "sb_service_role_live_key_12345")
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_live_12345")
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", "whsec_12345")
    monkeypatch.setenv("BILLINGO_API_KEY", "billingo_live_12345")
    monkeypatch.setenv("BILLINGO_BLOCK_ID", "12345")

    full = evaluate_production_readiness({"mode": "live"})
    assert full["ready"] is True
    assert full["mode"] == "production"
    assert full["score"] == "7/7"
    assert full["next_actions"] == []


def test_rate_limiter_enforces_429(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_MIN", "2")
    client = _make_client(tmp_path)

    body = {"lab_text": "Glükóz: 5.4 mmol/L\nTSH: 2.1 mIU/L", "mode": "sandbox"}
    r1 = client.post("/api/medgemma/lab-analyze", json=body)
    r2 = client.post("/api/medgemma/lab-analyze", json=body)
    r3 = client.post("/api/medgemma/lab-analyze", json=body)

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429
    assert r3.headers.get("retry-after") == "60"


def test_auth_config_and_oauth_user_creation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUPABASE_URL", "https://xyzproject.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "sb_anon_key_123")
    client = _make_client(tmp_path)

    r_cfg = client.get("/api/auth/config")
    assert r_cfg.status_code == 200
    assert r_cfg.json()["google_oauth_enabled"] is True

    from cellgemma_lab.saas_store import SaaSStore

    store = SaaSStore(db_path=tmp_path / "oauth.db")
    first = store.authenticate_or_create_oauth(email="anna@gmail.com", full_name="Kovács Anna")
    second = store.authenticate_or_create_oauth(email="anna@gmail.com", full_name="Kovács Anna")
    assert first["user"]["id"] == second["user"]["id"]
    assert first["user"]["subscription"]["tier"] == "free"
    assert first["user"]["profile"]["auth_provider"] == "google"


def test_profile_update_family_profiles_and_account_deletion(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    reg = client.post(
        "/api/auth/register",
        json={"email": "profil-teszt@example.hu", "password": "secret123", "full_name": "Kiss Béla"},
    )
    assert reg.status_code == 200
    token = reg.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    upd = client.patch(
        "/api/auth/me",
        headers=headers,
        json={
            "full_name": "Dr. Kiss Béla",
            "default_age": 62,
            "default_sex": "male",
            "family_profiles": [{"label": "Anya", "age": 84, "sex": "female"}],
        },
    )
    assert upd.status_code == 200
    u = upd.json()["user"]
    assert u["full_name"] == "Dr. Kiss Béla"
    assert u["profile"]["default_age"] == 62
    assert u["profile"]["default_sex"] == "male"
    assert len(u["profile"]["family_profiles"]) == 1
    assert u["profile"]["family_profiles"][0]["label"] == "Anya"

    # Full GDPR account deletion
    dele = client.delete("/api/auth/me/data?delete_account=true", headers=headers)
    assert dele.status_code == 200
    assert dele.json()["account_deleted"] is True

    me_after = client.get("/api/auth/me", headers=headers)
    assert me_after.status_code == 401


def test_runpod_serverless_health_probe(monkeypatch) -> None:
    import httpx
    from cellgemma_lab.medgemma_service import MedGemmaStudioService

    requested_urls: list[str] = []

    class FakeResponse:
        status_code = 200
        content = b'{"workers":{"idle":0,"initializing":1}}'

        def json(self) -> dict:
            return {"workers": {"idle": 0, "initializing": 1}}

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def get(self, url: str, **kwargs) -> FakeResponse:
            requested_urls.append(url)
            if url == "https://api.runpod.ai/v2/test123/health":
                return FakeResponse()
            raise httpx.ConnectError("offline")

    monkeypatch.setenv("MEDGEMMA2_API_URL", "https://api.runpod.ai/v2/test123/openai/v1")
    monkeypatch.setenv("MEDGEMMA2_API_KEY", "rpa_dummy_key")
    monkeypatch.setattr(httpx, "Client", FakeClient)

    svc = MedGemmaStudioService()
    assert svc.timeout_s == 120.0
    status = svc.probe_runtimes()
    assert requested_urls[0] == "https://api.runpod.ai/v2/test123/health"
    assert status["mode"] == "live"
    assert status["active_endpoint"]["base_url"] == "https://api.runpod.ai/v2/test123/openai/v1"
    assert status["endpoints"][0]["medgemma2_ready"] is True
    assert status["endpoints"][0]["workers"] == {"idle": 0, "initializing": 1}


def test_workspace_lock_blocks_public_auth(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCK_PUBLIC_WORKSPACE", "true")
    client = _make_client(tmp_path)

    cfg = client.get("/api/auth/config")
    assert cfg.status_code == 200
    assert cfg.json()["workspace_locked"] is True

    reg = client.post(
        "/api/auth/register",
        json={"email": "uj@example.hu", "password": "secret123", "full_name": "Teszt"},
    )
    assert reg.status_code == 403

    login = client.post(
        "/api/auth/login",
        json={"email": "demo@lelet.hu", "password": "demo1234"},
    )
    assert login.status_code == 403

