"""Production billing (Stripe + Billingo) and system readiness checks for MedGemma SaaS."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
import uuid
from typing import Any

import httpx


def verify_stripe_signature(
    payload_bytes: bytes,
    sig_header: str | None,
    secret: str,
    *,
    tolerance_s: int = 300,
    now_ts: int | None = None,
) -> bool:
    """Verify a Stripe webhook `Stripe-Signature` header using HMAC-SHA256.

    Implements Stripe's standard `t=<unix_ts>,v1=<hex_hmac>` scheme without
    requiring the external `stripe` SDK.
    """
    if not sig_header or not secret:
        return False

    timestamp: int | None = None
    v1_signatures: list[str] = []
    for part in sig_header.split(","):
        part = part.strip()
        if "=" not in part:
            continue
        key, val = part.split("=", 1)
        if key == "t":
            try:
                timestamp = int(val)
            except ValueError:
                return False
        elif key == "v1":
            v1_signatures.append(val.strip())

    if timestamp is None or not v1_signatures:
        return False

    current_ts = int(now_ts if now_ts is not None else time.time())
    if tolerance_s > 0 and abs(current_ts - timestamp) > tolerance_s:
        return False

    signed_payload = f"{timestamp}.".encode("utf-8") + payload_bytes
    expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return any(hmac.compare_digest(expected, candidate) for candidate in v1_signatures)


def issue_billingo_invoice(
    *,
    email: str,
    full_name: str,
    plan_name: str,
    amount_huf: int,
    external_ref: str = "",
) -> dict[str, Any]:
    """Issue a Hungarian NAV-compliant e-invoice via Billingo v3 API.

    Falls back to a deterministic `dry_run` receipt when `BILLINGO_API_KEY` or
    `BILLINGO_BLOCK_ID` is not yet configured.
    """
    api_key = os.getenv("BILLINGO_API_KEY", "").strip()
    block_id_raw = os.getenv("BILLINGO_BLOCK_ID", "").strip()

    if not api_key or not block_id_raw or amount_huf <= 0:
        return {
            "mode": "dry_run",
            "provider": "billingo-v3",
            "invoice_number": f"DRY-{uuid.uuid4().hex[:8].upper()}",
            "email": email,
            "customer_name": full_name or email,
            "plan_name": plan_name,
            "amount_huf": amount_huf,
            "external_ref": external_ref,
            "note": (
                "Billingo API kulcs nincs még beállítva (dry-run mód) — "
                "éles számlázáshoz add meg a BILLINGO_API_KEY és BILLINGO_BLOCK_ID változókat."
            ),
        }

    try:
        block_id = int(block_id_raw)
    except ValueError:
        return {
            "mode": "error",
            "provider": "billingo-v3",
            "error": "BILLINGO_BLOCK_ID egész szám kell legyen.",
        }

    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    base_url = os.getenv("BILLINGO_API_URL", "https://api.billingo.hu/v3").rstrip("/")
    today = time.strftime("%Y-%m-%d")

    try:
        with httpx.Client(timeout=15.0) as client:
            partner_resp = client.post(
                f"{base_url}/partners",
                headers=headers,
                json={
                    "name": full_name or email,
                    "emails": [email],
                    "address": {"country_code": "HU", "post_code": "1051", "city": "Budapest", "address": "Online előfizető"},
                },
            )
            partner_resp.raise_for_status()
            partner_id = partner_resp.json()["id"]

            doc_resp = client.post(
                f"{base_url}/documents",
                headers=headers,
                json={
                    "partner_id": partner_id,
                    "block_id": block_id,
                    "type": "invoice",
                    "fulfillment_date": today,
                    "due_date": today,
                    "payment_method": "online_bankcard",
                    "language": "hu",
                    "currency": "HUF",
                    "electronic": True,
                    "paid": True,
                    "comment": f"Ref: {external_ref}" if external_ref else "MedGemma SaaS előfizetés",
                    "items": [
                        {
                            "name": f"LeletÉrtő / MedGemma SaaS — {plan_name}",
                            "unit_price": float(amount_huf),
                            "unit_price_type": "gross",
                            "quantity": 1,
                            "unit": "hó",
                            "vat": "27%",
                        }
                    ],
                },
            )
            doc_resp.raise_for_status()
            doc = doc_resp.json()
            return {
                "mode": "live",
                "provider": "billingo-v3",
                "invoice_id": doc.get("id"),
                "invoice_number": doc.get("invoice_number"),
                "amount_huf": amount_huf,
                "email": email,
            }
    except Exception as exc:
        return {
            "mode": "error",
            "provider": "billingo-v3",
            "error": str(exc),
            "email": email,
            "amount_huf": amount_huf,
        }


def _is_non_placeholder(val: str, placeholders: tuple[str, ...] = ()) -> bool:
    cleaned = val.strip()
    if not cleaned:
        return False
    upper = cleaned.upper()
    for p in ("CHANGE_ME", "YOUR_", "PLACEHOLDER", "EXAMPLE", *placeholders):
        if p.upper() in upper:
            return False
    return True


def evaluate_production_readiness(medgemma_status: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate whether all required production credentials & hardening controls are active."""
    secret_key = os.getenv("MEDGEMMA_SECRET_KEY", "").strip()
    cors_origins = os.getenv("CORS_ALLOW_ORIGINS", "*").strip()
    supabase_url = os.getenv("SUPABASE_URL", "").strip()
    supabase_service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    stripe_secret = os.getenv("STRIPE_SECRET_KEY", "").strip()
    stripe_webhook = os.getenv("STRIPE_WEBHOOK_SECRET", "").strip()
    billingo_key = os.getenv("BILLINGO_API_KEY", "").strip()
    billingo_block = os.getenv("BILLINGO_BLOCK_ID", "").strip()
    rate_limit_raw = os.getenv("RATE_LIMIT_PER_MIN", "60").strip()

    try:
        rate_limit_enabled = int(rate_limit_raw) > 0
    except ValueError:
        rate_limit_enabled = False

    medgemma_live = bool(medgemma_status and medgemma_status.get("mode") == "live")

    checks = {
        "secret_key_hardened": _is_non_placeholder(secret_key, ("DEV-",)) and len(secret_key) >= 32,
        "cors_restricted": bool(cors_origins) and cors_origins != "*",
        "rate_limit_enabled": rate_limit_enabled,
        "medgemma2_live": medgemma_live,
        "supabase_configured": (
            _is_non_placeholder(supabase_url, ("YOUR_PROJECT_REF",))
            and _is_non_placeholder(supabase_service_key)
        ),
        "stripe_configured": (
            _is_non_placeholder(stripe_secret) and _is_non_placeholder(stripe_webhook)
        ),
        "billingo_configured": (
            _is_non_placeholder(billingo_key) and _is_non_placeholder(billingo_block)
        ),
    }

    action_map = {
        "secret_key_hardened": "Állíts be legalább 32 karakteres véletlen MEDGEMMA_SECRET_KEY kulcsot.",
        "cors_restricted": "Korlátozd a CORS_ALLOW_ORIGINS változót a saját éles domainedre (pl. https://leleterto.hu).",
        "rate_limit_enabled": "Kapcsold be a RATE_LIMIT_PER_MIN korlátot (ajánlott: 60).",
        "medgemma2_live": "Kösd be az EU MedGemma 2 GPU végpontot (MEDGEMMA2_API_URL + MEDGEMMA2_API_KEY) vagy indíts helyi Ollama/LiteRT-LM-et.",
        "supabase_configured": "Add meg a Frankfurt EU Supabase kulcsokat (SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY) és futtasd le a deploy/supabase/schema.sql fájlt.",
        "stripe_configured": "Add meg a Stripe kulcsokat (STRIPE_SECRET_KEY, STRIPE_WEBHOOK_SECRET) az automatikus előfizetéshez.",
        "billingo_configured": "Add meg a Billingo kulcsokat (BILLINGO_API_KEY, BILLINGO_BLOCK_ID) az automatikus magyar e-számlázáshoz.",
    }

    next_actions = [msg for key, msg in action_map.items() if not checks[key]]
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    ready = passed == total

    return {
        "ready": ready,
        "mode": "production" if ready else "staging_sandbox",
        "score": f"{passed}/{total}",
        "checks": checks,
        "next_actions": next_actions,
    }
