"""End-to-end tests for Phase 1 B2C + B2B MedGemma 2 Web SaaS MVP."""

from pathlib import Path

from fastapi.testclient import TestClient

from cellgemma_lab.config import RuntimeConfig
from cellgemma_lab.privacy import scrub_hungarian_pii
from cellgemma_lab.server import create_app


def _make_client(tmp_path: Path) -> TestClient:
    cfg = RuntimeConfig(backend="mock", allow_mock_fallback=True)
    app = create_app(config=cfg, saas_db_path=tmp_path / "test_saas.db")
    return TestClient(app)


def test_hungarian_pii_scrubber_masks_taj_name_phone_email_dob():
    raw = (
        "Név: Kovács János\n"
        "TAJ: 123-456-789\n"
        "Szül. dátum: 1978.05.12\n"
        "Email: kovacs.janos@example.hu\n"
        "Telefon: +36 30 555 1234\n"
        "Éhomi glükóz: 7.2 mmol/L\n"
    )
    res = scrub_hungarian_pii(raw)
    assert "123-456-789" not in res["scrubbed_text"]
    assert "Kovács János" not in res["scrubbed_text"]
    assert "kovacs.janos@example.hu" not in res["scrubbed_text"]
    assert "+36 30 555 1234" not in res["scrubbed_text"]
    assert "1978.05.12" not in res["scrubbed_text"]
    assert "7.2 mmol/L" in res["scrubbed_text"]
    assert res["redacted_total"] >= 5


def test_b2c_register_quota_enforcement_trends_and_gdpr_erasure(tmp_path):
    client = _make_client(tmp_path)

    # Register new B2C user (starts on free tier with quota=3)
    r_reg = client.post(
        "/api/auth/register",
        json={
            "email": "anna.teszt@example.hu",
            "password": "secret123",
            "full_name": "Teszt Anna",
            "account_type": "b2c",
        },
    )
    assert r_reg.status_code == 200
    token = r_reg.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Run 3 lab analyses across 3 dates (exhausting free quota=3)
    for dt, glu in (("2026-08-01", 7.5), ("2026-10-01", 6.8), ("2026-12-01", 6.1)):
        r_lab = client.post(
            "/api/medgemma/lab-analyze",
            headers=headers,
            json={
                "lab_text": f"TAJ: 111-222-333\nÉhomi glükóz: {glu} mmol/L\nSzérum kreatinin: 95 umol/L",
                "patient_age": 42,
                "patient_sex": "female",
                "measured_at": dt,
                "mode": "sandbox",
            },
        )
        assert r_lab.status_code == 200
        body = r_lab.json()
        assert body["pii_redacted_count"] >= 1
        assert len(body["doctor_questions"]) == 5
        assert body["report_id"]

    # 4th call must hit HTTP 402 Payment Required (quota exceeded)
    r_blocked = client.post(
        "/api/medgemma/lab-analyze",
        headers=headers,
        json={"lab_text": "Éhomi glükóz: 5.5 mmol/L", "mode": "sandbox"},
    )
    assert r_blocked.status_code == 402

    # Upgrade to B2C Monthly via checkout -> quota increases to 30
    r_up = client.post("/api/billing/checkout", headers=headers, json={"tier": "b2c_monthly"})
    assert r_up.status_code == 200
    assert r_up.json()["user"]["subscription"]["monthly_quota"] == 30

    # Trends endpoint returns longitudinal glucose series (3 points)
    r_tr = client.get("/api/reports/trends", headers=headers)
    assert r_tr.status_code == 200
    glu_series = [s for s in r_tr.json()["series"] if s["loinc"] == "1558-6"]
    assert len(glu_series) == 1
    assert len(glu_series[0]["points"]) == 3

    # GDPR erasure deletes all reports & observations
    r_del = client.delete("/api/auth/me/data", headers=headers)
    assert r_del.status_code == 200
    assert r_del.json()["deleted_reports"] == 3
    assert client.get("/api/reports", headers=headers).json()["reports"] == []


def test_b2b_branding_clinician_approval_printable_okoslelet_and_admin_metrics(tmp_path):
    client = _make_client(tmp_path)

    # Log into seeded B2B Labor Demo account
    r_login = client.post("/api/auth/login", json={"email": "labor@praxis.hu", "password": "labor1234"})
    assert r_login.status_code == 200
    token = r_login.json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Update white-label branding
    r_brand = client.put(
        "/api/org/branding",
        headers=headers,
        json={
            "name": "Pannon Med Labor Kft.",
            "subtitle": "Győr, Baross út 14.",
            "footer_disclaimer": "Szakorvosi jóváhagyással kiadott betegtájékoztató.",
        },
    )
    assert r_brand.status_code == 200
    assert r_brand.json()["organization"]["name"] == "Pannon Med Labor Kft."

    # Generate lab report
    r_lab = client.post(
        "/api/medgemma/lab-analyze",
        headers=headers,
        json={
            "lab_text": "TSH: 6.4 mIU/L\nFerritin: 12 ug/L\nKálium: 4.3 mmol/L",
            "patient_age": 35,
            "patient_sex": "female",
            "report_title": "Pajzsmirigy kontroll",
            "mode": "sandbox",
        },
    )
    assert r_lab.status_code == 200
    rid = r_lab.json()["report_id"]

    # Before approval, print view shows draft banner
    r_print_draft = client.get(f"/api/reports/{rid}/print?token={token}")
    assert r_print_draft.status_code == 200
    assert "Pannon Med Labor Kft." in r_print_draft.text
    assert "PISZKOZAT" in r_print_draft.text

    # Approve report -> audit log + approved stamp in A4 PDF view
    r_app = client.post(f"/api/reports/{rid}/approve", headers=headers)
    assert r_app.status_code == 200
    assert r_app.json()["report"]["clinician_approved"] is True

    r_print_ok = client.get(f"/api/reports/{rid}/print?token={token}")
    assert r_print_ok.status_code == 200
    assert "jóváhagyva" in r_print_ok.text

    r_audit = client.get("/api/audit", headers=headers)
    assert r_audit.status_code == 200
    assert any(log["action"] == "report.clinician_approved" for log in r_audit.json()["logs"])

    # Admin metrics report MRR & margin
    r_admin = client.get("/api/admin/metrics")
    assert r_admin.status_code == 200
    m = r_admin.json()
    assert m["total_users"] >= 2
    assert m["estimated_mrr_huf"] > 0
    assert m["approved_reports"] >= 1
