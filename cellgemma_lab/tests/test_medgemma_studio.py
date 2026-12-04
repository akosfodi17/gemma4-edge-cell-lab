"""Tests for the MedGemma 2 Praxis & Small-Lab Studio backend and API endpoints."""

from fastapi.testclient import TestClient

from cellgemma_lab.config import RuntimeConfig
from cellgemma_lab.medgemma_service import parse_lab_report, run_clinical_calculator
from cellgemma_lab.server import create_app


def _client() -> TestClient:
    cfg = RuntimeConfig(backend="mock", allow_mock_fallback=True)
    return TestClient(create_app(config=cfg))


def test_parse_lab_report_and_loinc_flags():
    raw = (
        "Éhomi glükóz: 7.4 mmol/L\n"
        "HbA1c: 6.9 %\n"
        "Kálium: 4.3 mmol/L\n"
        "Ferritin: 11 ug/L\n"
    )
    items = parse_lab_report(raw)
    assert len(items) == 4
    by_key = {item["key"]: item for item in items}
    assert by_key["glukoz"]["status"] == "high"
    assert by_key["glukoz"]["loinc"] == "1558-6"
    assert by_key["kalium"]["status"] == "normal"
    assert by_key["ferritin"]["status"] == "low"
    assert by_key["ferritin"]["flag"] == "L"


def test_clinical_calculators_are_deterministic_and_accurate():
    egfr = run_clinical_calculator("egfr", {"creatinine_umol_l": 112, "age": 54, "sex": "female"})
    assert 40.0 < egfr["value"] < 65.0
    assert egfr["unit"] == "mL/perc/1.73m²"

    bmi = run_clinical_calculator("bmi", {"weight_kg": 80, "height_cm": 180})
    assert bmi["value"] == 24.7

    homa = run_clinical_calculator("homa_ir", {"glucose_mmol_l": 6.0, "insulin_uiu_ml": 15.0})
    assert homa["value"] == 4.0

    ca = run_clinical_calculator("corrected_calcium", {"calcium_mmol_l": 2.05, "albumin_g_l": 30})
    assert ca["value"] == 2.25

    chads = run_clinical_calculator(
        "cha2ds2_vasc",
        {"age": 76, "hypertension": True, "diabetes": True, "sex": "female"},
    )
    assert chads["value"] == 5


def test_medgemma_studio_endpoints_sandbox_roundtrip():
    client = _client()

    # Dashboard & /studio serve HTML
    r_ui = client.get("/studio")
    assert r_ui.status_code == 200
    assert "LeletÉrtő &amp; MedGemma Praxis Studio" in r_ui.text

    # Status probe
    r_status = client.get("/api/medgemma/status")
    assert r_status.status_code == 200
    assert r_status.json()["mode"] in ("live", "sandbox")

    # SOAP + BNO + HL7 FHIR R4 Bundle
    r_soap = client.post(
        "/api/medgemma/soap-fhir",
        json={
            "note_text": "58 éves férfi, 2-es típusú diabetes, Glükóz: 8.2 mmol/L, HbA1c: 7.4 %.",
            "patient_label": "Teszt #1",
            "mode": "sandbox",
            "enable_thinking": True,
        },
    )
    assert r_soap.status_code == 200
    soap_data = r_soap.json()
    assert soap_data["execution_mode"] == "sandbox"
    assert soap_data["fhir_bundle"]["resourceType"] == "Bundle"
    assert any(b["code"] == "E11.9" for b in soap_data["bno_suggestions"])
    assert soap_data["thinking"]

    # Lab panel analysis + automatic eGFR
    r_lab = client.post(
        "/api/medgemma/lab-analyze",
        json={
            "lab_text": "Szérum kreatinin: 118 umol/L\nCRP: 24 mg/L\nKálium: 4.2 mmol/L",
            "patient_age": 60,
            "patient_sex": "male",
            "mode": "sandbox",
        },
    )
    assert r_lab.status_code == 200
    lab_data = r_lab.json()
    assert lab_data["summary_counts"]["total"] == 3
    assert lab_data["summary_counts"]["abnormal"] == 2
    assert len(lab_data["auto_calculators"]) == 1
    assert "eGFR" in lab_data["auto_calculators"][0]["calculator"]

    # Vision endpoint
    r_vis = client.post(
        "/api/medgemma/vision",
        json={
            "image_data_url": "data:image/png;base64,iVBORw0KGgo=",
            "modality": "ecg",
            "question": "Elemezd az EKG-t!",
            "mode": "sandbox",
        },
    )
    assert r_vis.status_code == 200
    assert "EKG" in r_vis.json()["findings"]

    # Calculator endpoint & invalid calculator error
    r_calc = client.post(
        "/api/medgemma/calculate",
        json={"calculator": "bmi", "params": {"weight_kg": 75, "height_cm": 175}},
    )
    assert r_calc.status_code == 200
    assert r_calc.json()["value"] == 24.5

    r_bad = client.post(
        "/api/medgemma/calculate",
        json={"calculator": "nonexistent", "params": {}},
    )
    assert r_bad.status_code == 400
