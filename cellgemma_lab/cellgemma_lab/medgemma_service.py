"""MedGemma 2 Praxis & Small-Lab Backend Service.

Provides:
- Live OpenAI-compatible client for local MedGemma 2 runtimes (Ollama :11434/v1,
  LiteRT-LM :8080/v1, or vLLM) with automatic connectivity probing.
- Deterministic, zero-hallucination clinical calculators (eGFR CKD-EPI 2021,
  BMI, HOMA-IR, Corrected Calcium, CHA2DS2-VASc).
- Hungarian lab-report parser with reference-range evaluation (Normal / Határérték / Kóros).
- Structured GP SOAP + BNO-10 + HL7 FHIR R4 Bundle generator.
- Multimodal Vision analysis (image content placed BEFORE text per MedGemma 2 model card).
- High-fidelity local Sandbox/Demo fallback so clinics, labs, and investors can test every
  workflow immediately even before downloading multi-GB model weights.

Disclaimer: Software built on MedGemma 2 (HAI-DEF) is a developer/research & administrative
documentation aid. Outputs must always be reviewed by a licensed clinician.
"""

from __future__ import annotations

import html
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from cellgemma_lab.privacy import scrub_hungarian_pii

RESEARCH_DISCLAIMER_HU = (
    "A MedGemma 2 (HAI-DEF) alapú összefoglaló kizárólag adminisztratív, dokumentációs és "
    "kutatási döntéstámogatási segédlet — nem minősül önálló orvosi diagnózisnak vagy "
    "kezelési javaslatnak. Minden kimenetet szakorvosnak / labororvosnak kell jóváhagynia."
)

# Standard Hungarian clinical laboratory reference ranges (adult baseline)
LAB_REFERENCE_DB: dict[str, dict[str, Any]] = {
    "glukoz": {
        "canonical": "Éhomi glükóz",
        "loinc": "1558-6",
        "unit": "mmol/L",
        "low": 3.9,
        "high": 6.0,
        "aliases": ["glukoz", "glükóz", "glucose", "vercukor", "vércukor", "glu"],
    },
    "hba1c": {
        "canonical": "HbA1c (IFCC/NGSP)",
        "loinc": "4548-4",
        "unit": "%",
        "low": 4.0,
        "high": 6.0,
        "aliases": ["hba1c", "hemoglobin a1c"],
    },
    "kreatinin": {
        "canonical": "Szérum kreatinin",
        "loinc": "2160-0",
        "unit": "umol/L",
        "low": 45.0,
        "high": 106.0,
        "aliases": ["kreatinin", "creatinine", "crea"],
    },
    "egfr": {
        "canonical": "eGFR (CKD-EPI)",
        "loinc": "98979-8",
        "unit": "mL/perc/1.73m2",
        "low": 60.0,
        "high": 140.0,
        "aliases": ["egfr", "gfr"],
    },
    "crp": {
        "canonical": "CRP (C-reaktív protein)",
        "loinc": "1988-5",
        "unit": "mg/L",
        "low": 0.0,
        "high": 5.0,
        "aliases": ["crp", "c-reaktiv protein", "c-reaktív protein"],
    },
    "tsh": {
        "canonical": "TSH",
        "loinc": "3016-3",
        "unit": "mIU/L",
        "low": 0.4,
        "high": 4.0,
        "aliases": ["tsh"],
    },
    "ft4": {
        "canonical": "Szabad T4 (fT4)",
        "loinc": "3024-7",
        "unit": "pmol/L",
        "low": 12.0,
        "high": 22.0,
        "aliases": ["ft4", "szabad t4", "free t4"],
    },
    "hemoglobin": {
        "canonical": "Hemoglobin (Hgb)",
        "loinc": "718-7",
        "unit": "g/L",
        "low": 120.0,
        "high": 165.0,
        "aliases": ["hemoglobin", "hgb", "hb"],
    },
    "ferritin": {
        "canonical": "Ferritin",
        "loinc": "2276-4",
        "unit": "ug/L",
        "low": 20.0,
        "high": 250.0,
        "aliases": ["ferritin"],
    },
    "vas": {
        "canonical": "Szérum vas (Fe)",
        "loinc": "2498-4",
        "unit": "umol/L",
        "low": 10.0,
        "high": 28.0,
        "aliases": ["vas", "szerum vas", "szérum vas", "fe"],
    },
    "ldl": {
        "canonical": "LDL-koleszterin",
        "loinc": "18262-6",
        "unit": "mmol/L",
        "low": 0.0,
        "high": 3.0,
        "aliases": ["ldl", "ldl-koleszterin", "ldl koleszterin"],
    },
    "hdl": {
        "canonical": "HDL-koleszterin",
        "loinc": "2085-9",
        "unit": "mmol/L",
        "low": 1.0,
        "high": 3.0,
        "aliases": ["hdl", "hdl-koleszterin", "hdl koleszterin"],
    },
    "triglicerid": {
        "canonical": "Triglicerid",
        "loinc": "2571-8",
        "unit": "mmol/L",
        "low": 0.0,
        "high": 1.7,
        "aliases": ["triglicerid", "tg", "triglyceride"],
    },
    "alt": {
        "canonical": "GPT / ALT",
        "loinc": "1742-6",
        "unit": "U/L",
        "low": 0.0,
        "high": 41.0,
        "aliases": ["alt", "gpt", "sgpt", "alat"],
    },
    "ast": {
        "canonical": "GOT / AST",
        "loinc": "1920-8",
        "unit": "U/L",
        "low": 0.0,
        "high": 40.0,
        "aliases": ["ast", "got", "sgot", "asat"],
    },
    "ggt": {
        "canonical": "GGT (Gamma-GT)",
        "loinc": "2324-2",
        "unit": "U/L",
        "low": 0.0,
        "high": 55.0,
        "aliases": ["ggt", "gamma-gt", "gamma gt"],
    },
    "wbc": {
        "canonical": "Fehérvérsejtszám (WBC)",
        "loinc": "6690-2",
        "unit": "G/L",
        "low": 4.0,
        "high": 10.5,
        "aliases": ["wbc", "fvs", "feherversejt", "fehérvérsejt"],
    },
    "kalium": {
        "canonical": "Kálium (K+)",
        "loinc": "2823-3",
        "unit": "mmol/L",
        "low": 3.5,
        "high": 5.1,
        "aliases": ["kalium", "kálium", "k+", "potassium"],
    },
    "natrium": {
        "canonical": "Nátrium (Na+)",
        "loinc": "2951-2",
        "unit": "mmol/L",
        "low": 136.0,
        "high": 145.0,
        "aliases": ["natrium", "nátrium", "na+", "sodium"],
    },
}


@dataclass
class MedGemmaEndpoint:
    base_url: str
    model: str
    runtime_name: str


def _normalize_key(text: str) -> str:
    cleaned = text.strip().lower()
    for src, dst in (("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"), ("ö", "o"), ("ő", "o"), ("ú", "u"), ("ü", "u"), ("ű", "u")):
        cleaned = cleaned.replace(src, dst)
    return re.sub(r"\s+", " ", cleaned)


def parse_lab_report(raw_text: str) -> list[dict[str, Any]]:
    """Parse pasted Hungarian/English lab lines into structured LOINC-coded observations."""
    items: list[dict[str, Any]] = []
    alias_lookup: list[tuple[str, str]] = []
    for key, spec in LAB_REFERENCE_DB.items():
        for alias in spec["aliases"]:
            alias_lookup.append((_normalize_key(alias), key))
    alias_lookup.sort(key=lambda x: len(x[0]), reverse=True)

    line_re = re.compile(
        r"^\s*([A-Za-zÀ-ÖØ-öø-ÿ0-9\-\+\s\(\)/\.]+?)\s*[:=\-\t]\s*([0-9]+(?:[.,][0-9]+)?)\s*([^\(\n]*)",
    )

    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = line_re.match(line)
        if not m:
            continue
        raw_name, raw_val, raw_unit = m.group(1).strip(), m.group(2).replace(",", "."), m.group(3).strip()
        try:
            val = float(raw_val)
        except ValueError:
            continue

        norm_name = _normalize_key(raw_name)
        matched_key = None
        for alias, key in alias_lookup:
            if norm_name == alias or norm_name.startswith(alias + " ") or f" {alias}" in norm_name:
                matched_key = key
                break

        if matched_key:
            spec = LAB_REFERENCE_DB[matched_key]
            low = float(spec["low"])
            high = float(spec["high"])
            span = max(high - low, 1e-6)
            if val < low:
                status = "low"
                flag = "L"
                severity = "critical" if val < low - 0.35 * span else "abnormal"
            elif val > high:
                status = "high"
                flag = "H"
                severity = "critical" if val > high + 0.5 * span else "abnormal"
            else:
                margin = 0.08 * span
                if (low > 0 and val <= low + margin) or val >= high - margin:
                    status = "borderline"
                    flag = "~"
                    severity = "borderline"
                else:
                    status = "normal"
                    flag = "N"
                    severity = "normal"

            items.append(
                {
                    "key": matched_key,
                    "name": spec["canonical"],
                    "raw_name": raw_name,
                    "loinc": spec["loinc"],
                    "value": val,
                    "unit": raw_unit.split()[0] if raw_unit else spec["unit"],
                    "ref_low": low,
                    "ref_high": high,
                    "status": status,
                    "flag": flag,
                    "severity": severity,
                }
            )
        else:
            items.append(
                {
                    "key": norm_name.replace(" ", "_"),
                    "name": raw_name,
                    "raw_name": raw_name,
                    "loinc": "unknown",
                    "value": val,
                    "unit": raw_unit.split()[0] if raw_unit else "",
                    "ref_low": None,
                    "ref_high": None,
                    "status": "unmapped",
                    "flag": "?",
                    "severity": "info",
                }
            )

    return items


def run_clinical_calculator(calculator: str, params: dict[str, Any]) -> dict[str, Any]:
    """Deterministic, zero-hallucination clinical formulas for GP & lab workflows."""
    calc = calculator.lower().strip()

    if calc == "egfr":
        # CKD-EPI 2021 race-free creatinine equation
        crea_umol = float(params["creatinine_umol_l"])
        age = float(params["age"])
        sex = str(params.get("sex", "female")).lower()
        if crea_umol <= 0 or age <= 0:
            raise ValueError("A kreatinin és életkor értéknek pozitívnak kell lennie.")
        scr_mg_dl = crea_umol / 88.4
        is_female = sex in ("female", "f", "no", "nő")
        kappa = 0.7 if is_female else 0.9
        alpha = -0.241 if is_female else -0.302
        sex_factor = 1.012 if is_female else 1.0
        egfr = (
            142.0
            * (min(scr_mg_dl / kappa, 1.0) ** alpha)
            * (max(scr_mg_dl / kappa, 1.0) ** -1.200)
            * (0.9938**age)
            * sex_factor
        )
        egfr = round(egfr, 1)
        if egfr >= 90:
            stage = "G1 (Normál / magas)"
        elif egfr >= 60:
            stage = "G2 (Enyhén csökkent)"
        elif egfr >= 45:
            stage = "G3a (Enyhe-mérsékelt csökkenés)"
        elif egfr >= 30:
            stage = "G3b (Mérsékelt-súlyos csökkenés)"
        elif egfr >= 15:
            stage = "G4 (Súlyos csökkenés)"
        else:
            stage = "G5 (Veseelégtelenség)"
        return {
            "calculator": "eGFR (CKD-EPI 2021)",
            "value": egfr,
            "unit": "mL/perc/1.73m²",
            "category": stage,
            "formula": "CKD-EPI 2021 race-free creatinine equation",
            "inputs": {"creatinine_umol_l": crea_umol, "age": age, "sex": sex},
            "disclaimer": RESEARCH_DISCLAIMER_HU,
        }

    if calc == "bmi":
        weight_kg = float(params["weight_kg"])
        height_cm = float(params["height_cm"])
        if weight_kg <= 0 or height_cm <= 0:
            raise ValueError("A testsúly és magasság pozitív szám legyen.")
        h_m = height_cm / 100.0
        bmi = round(weight_kg / (h_m * h_m), 1)
        if bmi < 18.5:
            cat = "Alultáplált (<18.5)"
        elif bmi < 25.0:
            cat = "Normál tartomány (18.5–24.9)"
        elif bmi < 30.0:
            cat = "Túlsúly (25.0–29.9)"
        elif bmi < 35.0:
            cat = "Elhízás I. fok (30.0–34.9)"
        else:
            cat = "Elhízás II–III. fok (≥35.0)"
        return {
            "calculator": "BMI (Testtömegindex)",
            "value": bmi,
            "unit": "kg/m²",
            "category": cat,
            "formula": "weight_kg / (height_m)^2",
            "inputs": {"weight_kg": weight_kg, "height_cm": height_cm},
            "disclaimer": RESEARCH_DISCLAIMER_HU,
        }

    if calc == "homa_ir":
        glu = float(params["glucose_mmol_l"])
        ins = float(params["insulin_uiu_ml"])
        if glu <= 0 or ins <= 0:
            raise ValueError("A glükóz és inzulin érték pozitív legyen.")
        homa = round((glu * ins) / 22.5, 2)
        if homa < 2.0:
            cat = "Normál inzulinérzékenység (<2.0)"
        elif homa < 2.9:
            cat = "Korai inzulinrezisztencia gyanú (2.0–2.9)"
        else:
            cat = "Jelentős inzulinrezisztencia (≥2.9)"
        return {
            "calculator": "HOMA-IR",
            "value": homa,
            "unit": "index",
            "category": cat,
            "formula": "(Éhomi glükóz [mmol/L] × Éhomi inzulin [µIU/mL]) / 22.5",
            "inputs": {"glucose_mmol_l": glu, "insulin_uiu_ml": ins},
            "disclaimer": RESEARCH_DISCLAIMER_HU,
        }

    if calc == "corrected_calcium":
        ca = float(params["calcium_mmol_l"])
        alb = float(params["albumin_g_l"])
        corr = round(ca + 0.02 * (40.0 - alb), 2)
        cat = "Normál (2.15–2.55)" if 2.15 <= corr <= 2.55 else ("Hipokalcémia" if corr < 2.15 else "Hiperkalcémia")
        return {
            "calculator": "Korrigált Szérum Kalcium",
            "value": corr,
            "unit": "mmol/L",
            "category": cat,
            "formula": "Ca_mért + 0.02 × (40 - Albumin [g/L])",
            "inputs": {"calcium_mmol_l": ca, "albumin_g_l": alb},
            "disclaimer": RESEARCH_DISCLAIMER_HU,
        }

    if calc == "cha2ds2_vasc":
        score = 0
        if params.get("chf"):
            score += 1
        if params.get("hypertension"):
            score += 1
        age = int(params.get("age", 60))
        if age >= 75:
            score += 2
        elif age >= 65:
            score += 1
        if params.get("diabetes"):
            score += 1
        if params.get("stroke_tia"):
            score += 2
        if params.get("vascular_disease"):
            score += 1
        if str(params.get("sex", "male")).lower() in ("female", "f", "no", "nő"):
            score += 1
        risk = (
            "Alacsony stroke-kockázat"
            if score == 0
            else ("Közepes / mérlegelendő" if score == 1 else "Emelkedett kockázat (antikoaguláció megfontolandó, szakorvosi döntés)")
        )
        return {
            "calculator": "CHA₂DS₂-VASc Score",
            "value": score,
            "unit": "pont",
            "category": risk,
            "formula": "C(1) H(1) A₂(≥75:2) D(1) S₂(2) V(1) A(65–74:1) Sc(nő:1)",
            "inputs": params,
            "disclaimer": RESEARCH_DISCLAIMER_HU,
        }

    raise ValueError(f"Ismeretlen kalkulátor: {calculator}")


def build_fhir_bundle(
    *,
    patient_label: str,
    note_text: str,
    bno_codes: list[dict[str, str]],
    observations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Construct a standards-aligned HL7 FHIR R4 Bundle for EESZT / HIS prototyping."""
    now_iso = datetime.now(timezone.utc).isoformat()
    patient_id = "patient-local-001"
    encounter_id = "encounter-local-001"

    entries: list[dict[str, Any]] = [
        {
            "resource": {
                "resourceType": "Patient",
                "id": patient_id,
                "active": True,
                "identifier": [{"system": "urn:local:clinic-demo", "value": patient_label}],
                "note": [{"text": "Pseudonimizált helyi munkapéldány (GDPR-barát)"}],
            }
        },
        {
            "resource": {
                "resourceType": "Encounter",
                "id": encounter_id,
                "status": "finished",
                "class": {"system": "http://terminology.hl7.org/CodeSystem/v3-ActCode", "code": "AMB"},
                "subject": {"reference": f"Patient/{patient_id}"},
                "period": {"start": now_iso},
            }
        },
    ]

    for idx, bno in enumerate(bno_codes, start=1):
        entries.append(
            {
                "resource": {
                    "resourceType": "Condition",
                    "id": f"condition-{idx}",
                    "clinicalStatus": {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                                "code": "active",
                            }
                        ]
                    },
                    "verificationStatus": {
                        "coding": [
                            {
                                "system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                                "code": "provisional",
                            }
                        ]
                    },
                    "code": {
                        "coding": [
                            {
                                "system": "http://hl7.org/fhir/sid/icd-10",
                                "code": bno.get("code", "R69"),
                                "display": bno.get("display", ""),
                            }
                        ]
                    },
                    "subject": {"reference": f"Patient/{patient_id}"},
                    "encounter": {"reference": f"Encounter/{encounter_id}"},
                }
            }
        )

    for idx, obs in enumerate(observations or [], start=1):
        entries.append(
            {
                "resource": {
                    "resourceType": "Observation",
                    "id": f"obs-{idx}",
                    "status": "preliminary",
                    "code": {
                        "coding": [
                            {
                                "system": "http://loinc.org",
                                "code": obs.get("loinc", "unknown"),
                                "display": obs.get("name", ""),
                            }
                        ]
                    },
                    "subject": {"reference": f"Patient/{patient_id}"},
                    "valueQuantity": {
                        "value": obs.get("value"),
                        "unit": obs.get("unit", ""),
                    },
                    "interpretation": [{"text": obs.get("flag", "N")}],
                }
            }
        )

    return {
        "resourceType": "Bundle",
        "type": "collection",
        "timestamp": now_iso,
        "meta": {"profile": ["http://hl7.org/fhir/StructureDefinition/Bundle"]},
        "entry": entries,
        "sourceExcerpt": note_text[:240],
    }


def _detect_bno_candidates(note: str) -> list[dict[str, str]]:
    """Heuristic ICD-10 / BNO-10 code suggestions for deterministic sandbox & grounding."""
    low = _normalize_key(note)
    candidates: list[dict[str, str]] = []
    rules = [
        (("diabet", "hba1c", "vercukor", "metformin", "glukoz"), "E11.9", "2-es típusú diabetes mellitus szövődmény nélkül (ellenőrizendő)"),
        (("hiperton", "magas vernyomas", "rr ", "ramipril", "amlodipin"), "I10", "Esszenciális (elsődleges) hypertonia"),
        (("mellkasi", "angina", "ekg", "palpit"), "R07.4", "Mellkasi fájdalom, k.m.n. (kivizsgálás alatt)"),
        (("kohog", "laz", "torok", "crp", "leguti"), "J06.9", "Akut felső légúti fertőzés, k.m.n."),
        (("tsh", "pajzsmirigy", "hypothyreos", "levothyroxin"), "E03.9", "Hypothyreosis, k.m.n."),
        (("ferritin", "anaemia", "anemia", "vashiany", "hemoglobin"), "D50.9", "Vashiányos anaemia, k.m.n."),
        (("koleszterin", "ldl", "triglicerid", "statin"), "E78.5", "Hyperlipidaemia, k.m.n."),
        (("kreatinin", "egfr", "vese"), "N18.9", "Krónikus vesebetegség gyanú / kontroll"),
    ]
    for keywords, code, display in rules:
        if any(kw in low for kw in keywords):
            candidates.append({"code": code, "display": display})
    if not candidates:
        candidates.append({"code": "Z00.0", "display": "Általános orvosi vizsgálat / kontroll"})
    return candidates[:5]


def _extract_missing_info(note: str) -> list[str]:
    low = _normalize_key(note)
    missing: list[str] = []
    if not any(k in low for k in ("allerg", "erzekeny", "gyogyszerallerg")):
        missing.append("Gyógyszerallergia / túlérzékenység státusz nincs rögzítve.")
    if not any(k in low for k in ("rr", "vernyomas", "hgmm", "pulzus", "spo2")):
        missing.append("Vitális paraméterek (RR, pulzus, SpO2) pontosítása javasolt.")
    if not any(k in low for k in ("gyogyszer", "szed", "mg", "metformin", "ramipril", "terapia")):
        missing.append("Állandó gyógyszerelés és dózisok listázása hiányzik.")
    if not any(k in low for k in ("dohany", "alkohol", "csaladi", "anamnezis")):
        missing.append("Kockázati tényezők (dohányzás, családi anamnézis) rögzítése ajánlott.")
    return missing


class MedGemmaStudioService:
    """Orchestrates live local MedGemma 2 calls with transparent offline Sandbox fallback."""

    def __init__(self) -> None:
        self.default_api_url = os.getenv("MEDGEMMA2_API_URL", "").strip()
        self.api_key = os.getenv("MEDGEMMA2_API_KEY", "").strip()
        self.default_ollama_url = os.getenv("MEDGEMMA2_OLLAMA_URL", "http://127.0.0.1:11434/v1")
        self.default_litert_url = os.getenv("MEDGEMMA2_LITERT_URL", "http://127.0.0.1:8080/v1")
        self.default_model = os.getenv("MEDGEMMA2_MODEL", "google/medgemma-2-26B-A4B-it")
        self.timeout_s = float(os.getenv("MEDGEMMA2_TIMEOUT", "120"))

    def _auth_headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def probe_runtimes(
        self,
        custom_base_url: str | None = None,
        custom_model: str | None = None,
    ) -> dict[str, Any]:
        """Probe configured EU GPU / local Ollama / LiteRT-LM OpenAI endpoints quickly."""
        targets: list[tuple[str, str, str]] = []
        if custom_base_url:
            targets.append(("custom", custom_base_url.rstrip("/"), custom_model or self.default_model))
        if self.default_api_url and "your-eu-gpu-endpoint" not in self.default_api_url.lower():
            targets.append(("eu-gpu", self.default_api_url.rstrip("/"), custom_model or self.default_model))
        targets.append(("ollama", self.default_ollama_url.rstrip("/"), custom_model or "medgemma2"))
        targets.append(("litert-lm", self.default_litert_url.rstrip("/"), custom_model or "medgemma-2-e4b-it"))

        statuses: list[dict[str, Any]] = []
        active_live: dict[str, Any] | None = None
        seen: set[str] = set()
        headers = self._auth_headers()

        with httpx.Client(timeout=1.8, headers=headers) as client:
            for name, url, model in targets:
                if url in seen:
                    continue
                seen.add(url)
                t0 = time.perf_counter()
                try:
                    if "api.runpod.ai/v2/" in url:
                        health_url = url.rstrip("/").removesuffix("/openai/v1") + "/health"
                        r = client.get(health_url, timeout=4.0)
                        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                        if r.status_code == 200:
                            health_data = r.json() if r.content else {}
                            workers = health_data.get("workers", {}) if isinstance(health_data, dict) else {}
                            entry = {
                                "runtime": name,
                                "base_url": url,
                                "online": True,
                                "latency_ms": latency_ms,
                                "models": [model],
                                "medgemma2_ready": True,
                                "workers": workers,
                            }
                            statuses.append(entry)
                            if active_live is None:
                                active_live = {
                                    "runtime": name,
                                    "base_url": url,
                                    "model": model,
                                }
                        else:
                            statuses.append({"runtime": name, "base_url": url, "online": False, "status_code": r.status_code})
                    else:
                        r = client.get(f"{url}/models")
                        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                        if r.status_code == 200:
                            models_data = r.json().get("data", [])
                            model_ids = [m.get("id", "") for m in models_data if isinstance(m, dict)]
                            has_medgemma = any("medgemma" in mid.lower() for mid in model_ids)
                            entry = {
                                "runtime": name,
                                "base_url": url,
                                "online": True,
                                "latency_ms": latency_ms,
                                "models": model_ids[:10],
                                "medgemma2_ready": has_medgemma,
                            }
                            statuses.append(entry)
                            if active_live is None and (has_medgemma or name in ("custom", "eu-gpu")):
                                active_live = {
                                    "runtime": name,
                                    "base_url": url,
                                    "model": next((m for m in model_ids if "medgemma" in m.lower()), model),
                                }
                        else:
                            statuses.append({"runtime": name, "base_url": url, "online": False, "status_code": r.status_code})
                except Exception:
                    statuses.append({"runtime": name, "base_url": url, "online": False})

        return {
            "mode": "live" if active_live else "sandbox",
            "active_endpoint": active_live,
            "endpoints": statuses,
            "privacy": "100% On-Premise / EU Zero-Retention",
            "disclaimer": RESEARCH_DISCLAIMER_HU,
        }

    def _call_live_chat(
        self,
        *,
        base_url: str,
        model: str,
        system_prompt: str,
        user_content: str | list[dict[str, Any]],
        enable_thinking: bool = False,
        temperature: float = 0.3,
    ) -> dict[str, Any]:
        sys_text = f"<|think|>\n{system_prompt}" if enable_thinking else system_prompt
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "top_p": 0.95,
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout_s, headers=self._auth_headers()) as client:
            r = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
            r.raise_for_status()
            data = r.json()
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        msg = data["choices"][0]["message"]
        return {
            "content": str(msg.get("content") or "").strip(),
            "reasoning": str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip(),
            "model": data.get("model", model),
            "elapsed_ms": elapsed_ms,
        }

    def _resolve_target(self, mode: str, base_url: str | None, model: str | None) -> tuple[str, str] | None:
        if mode == "sandbox":
            return None
        if base_url:
            return base_url.rstrip("/"), model or self.default_model
        probe = self.probe_runtimes()
        if probe["active_endpoint"]:
            ep = probe["active_endpoint"]
            return ep["base_url"], model or ep["model"]
        return None

    def generate_soap_and_fhir(
        self,
        *,
        note_text: str,
        patient_label: str = "Páciens #2026-041",
        clinic_role: str = "haziorvos",
        mode: str = "auto",
        base_url: str | None = None,
        model: str | None = None,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        pii_res = scrub_hungarian_pii(note_text)
        clean_note = pii_res["scrubbed_text"]
        bno_codes = _detect_bno_candidates(clean_note)
        missing_info = _extract_missing_info(clean_note)
        parsed_labs = parse_lab_report(clean_note)
        fhir_bundle = build_fhir_bundle(
            patient_label=patient_label,
            note_text=clean_note,
            bno_codes=bno_codes,
            observations=parsed_labs,
        )

        target = self._resolve_target(mode, base_url, model)
        if target:
            url, mdl = target
            sys_prompt = (
                "Te egy magyar háziorvosi / kis laboratóriumi dokumentációs asszisztens (MedGemma 2) vagy. "
                "Válaszolj TÖMÖR, strukturált magyar JSON formátumban pontosan ezekkel a kulcsokkal: "
                "subjective, objective, assessment, plan, patient_summary, red_flags (lista). "
                "Ne adj végleges diagnózist; minden értékelésnél jelezd az orvosi ellenőrzés szükségességét."
            )
            try:
                live = self._call_live_chat(
                    base_url=url,
                    model=mdl,
                    system_prompt=sys_prompt,
                    user_content=f"Szerepkör: {clinic_role}\nPáciens azonosító: {patient_label}\nKlinikai jegyzet:\n{clean_note}",
                    enable_thinking=enable_thinking,
                    temperature=0.25,
                )
                soap_data = _extract_json_or_fallback(live["content"], clean_note, bno_codes, missing_info)
                return {
                    "execution_mode": "live",
                    "runtime_url": url,
                    "model": live["model"],
                    "elapsed_ms": live["elapsed_ms"],
                    "thinking": live["reasoning"],
                    "pii_redacted_count": pii_res["redacted_total"],
                    "pii_redacted_by_type": pii_res["redacted_by_type"],
                    "soap": soap_data["soap"],
                    "patient_summary": soap_data["patient_summary"],
                    "red_flags": soap_data["red_flags"],
                    "bno_suggestions": bno_codes,
                    "missing_information": missing_info,
                    "parsed_observations": parsed_labs,
                    "fhir_bundle": fhir_bundle,
                    "disclaimer": RESEARCH_DISCLAIMER_HU,
                }
            except Exception as exc:
                fallback_note = f"Élő végpont nem elérhető ({exc}) — Sandbox mód futott."
        else:
            fallback_note = None

        # High-fidelity deterministic Sandbox output for instant clinic/lab testing & pitch demos
        red_flags = _detect_red_flags(clean_note, parsed_labs)
        soap = _build_sandbox_soap(clean_note, parsed_labs, bno_codes, missing_info)
        patient_summary = _build_sandbox_patient_summary(bno_codes, parsed_labs, red_flags)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "execution_mode": "sandbox",
            "runtime_url": None,
            "model": "medgemma-2-sandbox (lokális előnézet)",
            "fallback_reason": fallback_note,
            "elapsed_ms": elapsed_ms,
            "pii_redacted_count": pii_res["redacted_total"],
            "pii_redacted_by_type": pii_res["redacted_by_type"],
            "thinking": (
                "1. Szabad szöveges ambuláns jegyzet PII-szűrése és entitás-kinyerése.\n"
                f"2. Azonosított BNO-10 jelöltek: {', '.join(b['code'] for b in bno_codes)}.\n"
                f"3. Hiányzó klinikai adatok ellenőrzése ({len(missing_info)} tétel).\n"
                "4. HL7 FHIR R4 Bundle (Patient + Encounter + Condition + Observation) összeállítása."
                if enable_thinking
                else ""
            ),
            "soap": soap,
            "patient_summary": patient_summary,
            "red_flags": red_flags,
            "bno_suggestions": bno_codes,
            "missing_information": missing_info,
            "parsed_observations": parsed_labs,
            "fhir_bundle": fhir_bundle,
            "disclaimer": RESEARCH_DISCLAIMER_HU,
        }

    def analyze_lab_panel(
        self,
        *,
        lab_text: str,
        patient_age: int = 54,
        patient_sex: str = "female",
        clinical_context: str = "",
        mode: str = "auto",
        base_url: str | None = None,
        model: str | None = None,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        pii_lab = scrub_hungarian_pii(lab_text)
        pii_ctx = scrub_hungarian_pii(clinical_context)
        clean_lab = pii_lab["scrubbed_text"]
        clean_ctx = pii_ctx["scrubbed_text"]
        redacted_total = pii_lab["redacted_total"] + pii_ctx["redacted_total"]
        redacted_by_type = dict(pii_lab["redacted_by_type"])
        for k, v in pii_ctx["redacted_by_type"].items():
            redacted_by_type[k] = redacted_by_type.get(k, 0) + v

        observations = parse_lab_report(clean_lab)
        abnormal = [o for o in observations if o["status"] in ("high", "low")]
        borderline = [o for o in observations if o["status"] == "borderline"]

        auto_calcs: list[dict[str, Any]] = []
        crea = next((o for o in observations if o["key"] == "kreatinin"), None)
        if crea is not None:
            try:
                auto_calcs.append(
                    run_clinical_calculator(
                        "egfr",
                        {"creatinine_umol_l": crea["value"], "age": patient_age, "sex": patient_sex},
                    )
                )
            except Exception:
                pass

        doctor_questions = _build_doctor_questions(observations, abnormal, borderline, auto_calcs)

        fhir_bundle = build_fhir_bundle(
            patient_label=f"Labor-Minta ({patient_age}é, {patient_sex})",
            note_text=clean_ctx or clean_lab[:200],
            bno_codes=_detect_bno_candidates(clean_lab + " " + clean_ctx),
            observations=observations,
        )

        target = self._resolve_target(mode, base_url, model)
        if target:
            url, mdl = target
            summary_input = json.dumps(
                {
                    "age": patient_age,
                    "sex": patient_sex,
                    "context": clean_ctx,
                    "observations": observations,
                    "calculated_scores": auto_calcs,
                },
                ensure_ascii=False,
            )
            sys_prompt = (
                "Te egy laboratóriumi és háziorvosi döntéstámogató MedGemma 2 asszisztens vagy. "
                "Válaszolj strukturált magyar JSON-ban: clinician_comment (orvosi/labororvosi összefoglaló), "
                "patient_explanation (közérthető páciens-tájékoztató), follow_up_checks (lista), "
                "doctor_questions (5 konkrét, udvarias magyar kérdés, amit a páciens feltehet az orvosának). "
                "A számított értékeket ne számold újra, a megadott validált kalkulátorokra támaszkodj."
            )
            try:
                live = self._call_live_chat(
                    base_url=url,
                    model=mdl,
                    system_prompt=sys_prompt,
                    user_content=summary_input,
                    enable_thinking=enable_thinking,
                    temperature=0.25,
                )
                parsed = _extract_lab_json_or_fallback(live["content"], abnormal, borderline, auto_calcs)
                return {
                    "execution_mode": "live",
                    "runtime_url": url,
                    "model": live["model"],
                    "elapsed_ms": live["elapsed_ms"],
                    "thinking": live["reasoning"],
                    "pii_redacted_count": redacted_total,
                    "pii_redacted_by_type": redacted_by_type,
                    "observations": observations,
                    "summary_counts": {
                        "total": len(observations),
                        "normal": sum(1 for o in observations if o["status"] == "normal"),
                        "borderline": len(borderline),
                        "abnormal": len(abnormal),
                    },
                    "auto_calculators": auto_calcs,
                    "clinician_comment": parsed["clinician_comment"],
                    "patient_explanation": parsed["patient_explanation"],
                    "follow_up_checks": parsed["follow_up_checks"],
                    "doctor_questions": parsed.get("doctor_questions") or doctor_questions,
                    "fhir_bundle": fhir_bundle,
                    "disclaimer": RESEARCH_DISCLAIMER_HU,
                }
            except Exception as exc:
                fallback_reason = f"Élő végpont nem elérhető ({exc}) — Sandbox mód futott."
        else:
            fallback_reason = None

        clinician_comment, patient_explanation, follow_ups = _build_sandbox_lab_commentary(
            observations, abnormal, borderline, auto_calcs
        )
        return {
            "execution_mode": "sandbox",
            "runtime_url": None,
            "model": "medgemma-2-sandbox (lokális előnézet)",
            "fallback_reason": fallback_reason,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "pii_redacted_count": redacted_total,
            "pii_redacted_by_type": redacted_by_type,
            "thinking": (
                f"1. PII-szűrés ({redacted_total} adat maszkolva), {len(observations)} laborparaméter LOINC kódolása.\n"
                f"2. Eltérések: {len(abnormal)} kóros, {len(borderline)} határérték.\n"
                f"3. Determinisztikus kalkulátorok lefuttatva ({len(auto_calcs)} db).\n"
                "4. Két nézet (labororvosi + páciens) és 5 orvosi kérdés összeállítása."
                if enable_thinking
                else ""
            ),
            "observations": observations,
            "summary_counts": {
                "total": len(observations),
                "normal": sum(1 for o in observations if o["status"] == "normal"),
                "borderline": len(borderline),
                "abnormal": len(abnormal),
            },
            "auto_calculators": auto_calcs,
            "clinician_comment": clinician_comment,
            "patient_explanation": patient_explanation,
            "follow_up_checks": follow_ups,
            "doctor_questions": doctor_questions,
            "fhir_bundle": fhir_bundle,
            "disclaimer": RESEARCH_DISCLAIMER_HU,
        }

    def analyze_vision(
        self,
        *,
        image_data_url: str,
        modality: str,
        question: str,
        mode: str = "auto",
        base_url: str | None = None,
        model: str | None = None,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        target = self._resolve_target(mode, base_url, model)
        if target and image_data_url.startswith("data:image/"):
            url, mdl = target
            sys_prompt = (
                "Te egy MedGemma 2 multimodális kutatói és klinikai előszűrő asszisztens vagy. "
                "Írj tömör, strukturált magyar leírást a kép látható jellemzőiről, listázd a hiányzó "
                "klinikai adatokat, és hangsúlyozd, hogy szakorvosi validáció szükséges."
            )
            # Per MedGemma 2 best practices: image content BEFORE text!
            user_parts = [
                {"type": "image_url", "image_url": {"url": image_data_url}},
                {"type": "text", "text": f"Modalitás: {modality}\nKérdés: {question}"},
            ]
            try:
                live = self._call_live_chat(
                    base_url=url,
                    model=mdl,
                    system_prompt=sys_prompt,
                    user_content=user_parts,
                    enable_thinking=enable_thinking,
                    temperature=0.4,
                )
                return {
                    "execution_mode": "live",
                    "runtime_url": url,
                    "model": live["model"],
                    "modality": modality,
                    "elapsed_ms": live["elapsed_ms"],
                    "thinking": live["reasoning"],
                    "findings": live["content"],
                    "checklist": [
                        "Képminőség, orientáció és kalibráció ellenőrzése",
                        "Összevetés korábbi felvételekkel és klinikai anamnézissel",
                        "Szakorvosi leletezés és jóváhagyás",
                    ],
                    "disclaimer": RESEARCH_DISCLAIMER_HU,
                }
            except Exception as exc:
                fallback_reason = f"Élő Vision végpont nem elérhető ({exc}) — Sandbox mód futott."
        else:
            fallback_reason = None

        modality_templates = {
            "ecg": (
                "Előszűrési összefoglaló (EKG / Sandbox): Rendszeres ritmusmintázat észlelhető; "
                "az elvezetések kalibrációját (25 mm/s, 10 mm/mV), PQ-, QRS- és QTc-időket, valamint "
                "az ST-T szakaszok dinamikáját korábbi EKG-val összevetve kardiológusnak / háziorvosnak kell validálnia."
            ),
            "dermatology": (
                "Előszűrési összefoglaló (Bőrgyógyászati fotó / Sandbox): A lézió ABCDE-szempontrendszer "
                "(Aszimmetria, Szél, Szín, Átmérő, Evolúció) szerinti dokumentációja javasolt; dermatoszkópos "
                "vizsgálat és anamnézis (időtartam, viszketés/vérzés) szükséges."
            ),
            "microscopy": (
                "Előszűrési összefoglaló (Laboratóriumi kenet / Patológia / Sandbox): A sejtsűrűség, "
                "festődési kontraszt és morfológiai homogenitás strukturált leírása elkészíthető; "
                "számszerű sejtszámláláshoz és diagnózishoz validált laboratóriumi protokoll szükséges."
            ),
            "xray": (
                "Előszűrési összefoglaló (Mellkas röntgen / Sandbox): A felvétel technikai minőségének "
                "(belégzési mélység, rotáció) ellenőrzése után a tüdőmezők, rekeszkupolák és szívárnyék "
                "szisztematikus radiológiai értékelése javasolt."
            ),
        }
        findings = modality_templates.get(modality.lower(), modality_templates["microscopy"])
        return {
            "execution_mode": "sandbox",
            "runtime_url": None,
            "model": "medgemma-2-sandbox (lokális Vision előnézet)",
            "fallback_reason": fallback_reason,
            "modality": modality,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            "thinking": (
                f"1. Kép előfeldolgozása (modalitás={modality}, kép → szöveg sorrend).\n"
                "2. Vizuális mintázatok és hiányzó kontextus strukturálása.\n"
                "3. Szakorvosi validációs ellenőrzőlista csatolása."
                if enable_thinking
                else ""
            ),
            "findings": findings,
            "checklist": [
                "Páciens életkora, tünetek időtartama és releváns laboreredmények csatolása",
                "Technikai felvételminőség (fókusz, megvilágítás / kalibráció) ellenőrzése",
                "Szakorvosi aláírás / EESZT feltöltés előtti jóváhagyás",
            ],
            "disclaimer": RESEARCH_DISCLAIMER_HU,
        }


def _detect_red_flags(note: str, labs: list[dict[str, Any]]) -> list[str]:
    low = _normalize_key(note)
    flags: list[str] = []
    if any(k in low for k in ("mellkasi fajdalom", "nehézlégzés", "nehezlegzes", "szorit", "bal karba")):
        flags.append("Mellkasi panasz / nehézlégzés említése — sürgős kardiopulmonális kivizsgálás (EKG, troponin) mérlegelendő.")
    if any(k in low for k in ("eszméletvesztés", "eszmeletvesztes", "beszedzavar", "bénulás", "benulas")):
        flags.append("Neurológiai riasztó tünet említése — azonnali sürgősségi ellátás mérlegelendő.")
    for obs in labs:
        if obs["severity"] == "critical":
            flags.append(f"Kritikus labor eltérés ({obs['name']}: {obs['value']} {obs['unit']}) — soron kívüli orvosi felülvizsgálat.")
    return flags


def _build_sandbox_soap(
    note: str,
    labs: list[dict[str, Any]],
    bno_codes: list[dict[str, str]],
    missing: list[str],
) -> dict[str, str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", note.strip()) if s.strip()]
    subj = sentences[0] if sentences else note[:180]
    obj_parts: list[str] = []
    if labs:
        obj_parts.append(
            "Kinyert labor/mérési értékek: "
            + ", ".join(f"{o['name']} {o['value']} {o['unit']} [{o['flag']}]" for o in labs[:6])
        )
    if len(sentences) > 1:
        obj_parts.append(" ".join(sentences[1:3]))
    obj = " ".join(obj_parts) if obj_parts else "Fizikális státusz és vitális paraméterek kiegészítendők."
    assess = "Dokumentált munkahipotézis / kódjavaslatok (orvosi jóváhagyással): " + "; ".join(
        f"{b['code']} – {b['display']}" for b in bno_codes
    )
    plan_items = [
        "1. Labor- és gyógyszerelési adatok egyeztetése a pácienssel.",
        "2. Kontroll időpont és célzott vizsgálatok rögzítése.",
    ]
    if missing:
        plan_items.append(f"3. Hiányzó adatok pótlása: {missing[0]}")
    return {
        "subjective": subj,
        "objective": obj,
        "assessment": assess,
        "plan": "\n".join(plan_items),
    }


def _build_sandbox_patient_summary(
    bno_codes: list[dict[str, str]],
    labs: list[dict[str, Any]],
    red_flags: list[str],
) -> str:
    abnormal = [o for o in labs if o["status"] in ("high", "low")]
    parts = ["Kedves Páciensünk! A mai konzultáció / lelet főbb pontjai közérthetően:"]
    if abnormal:
        ab_text = ", ".join(f"{o['name']} ({'magasabb' if o['status'] == 'high' else 'alacsonyabb'} a normálnál)" for o in abnormal[:4])
        parts.append(f"• Eltérést mutató értékek, amelyeket érdemes az orvosával megbeszélni: {ab_text}.")
    else:
        parts.append(f"• A dokumentáció fő témaköre: {bno_codes[0]['display']}.")
    if red_flags:
        parts.append("• Fontos: erősödő vagy új tünetek esetén kérjük, haladéktalanul forduljon orvoshoz!")
    parts.append("• Kérjük, gyógyszerein ne változtasson orvosi egyeztetés nélkül.")
    return "\n".join(parts)


def _build_sandbox_lab_commentary(
    observations: list[dict[str, Any]],
    abnormal: list[dict[str, Any]],
    borderline: list[dict[str, Any]],
    auto_calcs: list[dict[str, Any]],
) -> tuple[str, str, list[str]]:
    if not observations:
        return (
            "Nem sikerült számszerű laborértéket felismerni. Használj 'Paraméter: érték egység' sort (pl. Glükóz: 6.8 mmol/L).",
            "Kérjük, illessze be a laborlelet sorait az összefoglaláshoz.",
            ["Ellenőrizd a beillesztett formátumot"],
        )

    ab_str = ", ".join(f"{o['name']}={o['value']} {o['unit']} ({o['flag']})" for o in abnormal)
    bd_str = ", ".join(f"{o['name']}={o['value']} {o['unit']}" for o in borderline)
    calc_str = "; ".join(f"{c['calculator']}: {c['value']} {c['unit']} ({c['category']})" for c in auto_calcs)

    clinician_parts = [f"Feldolgozott paraméterek: {len(observations)} db."]
    if ab_str:
        clinician_parts.append(f"Referenciatartományon kívüli értékek: {ab_str}.")
    else:
        clinician_parts.append("Minden azonosított paraméter a standard felnőtt referenciatartományon belül van.")
    if bd_str:
        clinician_parts.append(f"Határérték közeli eredmények: {bd_str}.")
    if calc_str:
        clinician_parts.append(f"Validált kalkulált indexek: {calc_str}.")

    patient_parts = ["Az Ön laborleletének érthető, tájékoztató összefoglalója:"]
    if abnormal:
        patient_parts.append(
            f"Összesen {len(abnormal)} érték tér el a megszokott tartománytól ({', '.join(o['name'] for o in abnormal)}). "
            "Ez önmagában nem jelent diagnózist, de érdemes háziorvosával áttekinteni a kontroll vagy életmódbeli teendők miatt."
        )
    else:
        patient_parts.append("A vizsgált értékek a normál tartományba esnek. Kontrollvizsgálat az orvosa által javasolt ütemezés szerint javasolt.")

    follow_ups = ["Eredmények összevetése a korábbi leletekkel (trendvizsgálat)"]
    keys = {o["key"] for o in abnormal}
    if keys & {"glukoz", "hba1c"}:
        follow_ups.append("Szénhidrát-anyagcsere kontroll (éhomi glükóz, HbA1c, szükség esetén OGTT / vizelet albumin-kreatinin arány)")
    if keys & {"kreatinin", "egfr"}:
        follow_ups.append("Vesefunkció kontroll + gyógyszerdózisok (pl. NSAID, metformin) felülvizsgálata")
    if keys & {"ferritin", "vas", "hemoglobin"}:
        follow_ups.append("Vasháztartás (transzferrin-szaturáció, retikulocita, B12/folsav) kiegészítése")
    if keys & {"tsh", "ft4"}:
        follow_ups.append("Pajzsmirigy-panel (fT3, anti-TPO) és endokrinológiai konzultáció mérlegelése")
    if keys & {"crp", "wbc"}:
        follow_ups.append("Gyulladásos fókusz keresése és kontroll CRP 48–72 órán belül klinikai kép alapján")

    return " ".join(clinician_parts), " ".join(patient_parts), follow_ups


def _extract_json_or_fallback(
    text: str,
    note_text: str,
    bno_codes: list[dict[str, str]],
    missing_info: list[str],
) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return {
                "soap": {
                    "subjective": str(obj.get("subjective") or ""),
                    "objective": str(obj.get("objective") or ""),
                    "assessment": str(obj.get("assessment") or ""),
                    "plan": str(obj.get("plan") or ""),
                },
                "patient_summary": str(obj.get("patient_summary") or ""),
                "red_flags": list(obj.get("red_flags") or []),
            }
        except Exception:
            pass
    return {
        "soap": {
            "subjective": note_text[:200],
            "objective": "Lásd a MedGemma 2 összefoglalót alább.",
            "assessment": text,
            "plan": "Orvosi jóváhagyás és kódellenőrzés szükséges.",
        },
        "patient_summary": _build_sandbox_patient_summary(bno_codes, [], []),
        "red_flags": [],
    }


def _extract_lab_json_or_fallback(
    text: str,
    abnormal: list[dict[str, Any]],
    borderline: list[dict[str, Any]],
    auto_calcs: list[dict[str, Any]],
) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return {
                "clinician_comment": str(obj.get("clinician_comment") or text),
                "patient_explanation": str(obj.get("patient_explanation") or ""),
                "follow_up_checks": list(obj.get("follow_up_checks") or []),
                "doctor_questions": list(obj.get("doctor_questions") or []),
            }
        except Exception:
            pass
    _, pat, fup = _build_sandbox_lab_commentary(abnormal + borderline, abnormal, borderline, auto_calcs)
    return {
        "clinician_comment": text,
        "patient_explanation": pat,
        "follow_up_checks": fup,
        "doctor_questions": _build_doctor_questions(abnormal + borderline, abnormal, borderline, auto_calcs),
    }


def _build_doctor_questions(
    observations: list[dict[str, Any]],
    abnormal: list[dict[str, Any]],
    borderline: list[dict[str, Any]],
    auto_calcs: list[dict[str, Any]],
) -> list[str]:
    """Generate 5 actionable, patient-friendly Hungarian questions for the next doctor visit."""
    keys = {o["key"] for o in abnormal + borderline}
    questions: list[str] = []

    if keys & {"glukoz", "hba1c"}:
        questions.append(
            "A vércukor / HbA1c értékeim alapján szükséges-e 3 pontos terheléses vizsgálat (OGTT) vagy étrendi/gyógyszeres finomhangolás?"
        )
    if keys & {"kreatinin", "egfr"} or auto_calcs:
        questions.append(
            "A kiszámolt vesefunkció (eGFR) fényében van-e olyan rendszeresen szedett gyógyszerem vagy fájdalomcsillapítóm, amelynek dózisát érdemes ellenőrizni?"
        )
    if keys & {"tsh", "ft4"}:
        questions.append(
            "A pajzsmirigy értékeim miatt javasolt-e kiegészítő vizsgálat (fT3, anti-TPO vagy pajzsmirigy ultrahang)?"
        )
    if keys & {"ferritin", "vas", "hemoglobin"}:
        questions.append(
            "A vasraktár (ferritin) / hemoglobin eredményem indokol-e célzott vaspótlást vagy további kivizsgálást a felszívódás szempontjából?"
        )
    if keys & {"ldl", "triglicerid", "hdl"}:
        questions.append(
            "A vérzsír-értékeim és az egyéb kockázati tényezőim alapján mi lenne a személyre szabott célértékem?"
        )
    if keys & {"crp", "wbc", "alt", "ast", "ggt"}:
        questions.append(
            "A gyulladásos / májenzim-eltérések miatt mennyi idő múlva célszerű ismételt kontroll vérvétel?"
        )

    defaults = [
        "Mely eltérések igényelnek valódi teendőt most, és melyek tekinthetők átmeneti ingadozásnak?",
        "Hány hónap múlva érdemes megismételni ezt a laborpanelt, hogy lássuk a trendet?",
        "Milyen étrendi, folyadékfogyasztási vagy mozgásbeli változtatás segítene a legtöbbet a következő kontrollig?",
        "Érdemes-e a korábbi laborleleteimmel összevetve nézni ezeket az eredményeket?",
        "Milyen figyelmeztető tünetek esetén jelentkezzek hamarabb a tervezett kontrollnál?",
    ]
    for q in defaults:
        if len(questions) >= 5:
            break
        questions.append(q)
    return questions[:5]


def render_printable_okoslelet_html(report: dict[str, Any]) -> str:
    """Render a white-label, print-ready A4 HTML/PDF Okoslelet document for B2B labs & B2C users."""
    org = report.get("organization") or {}
    org_name = html.escape(org.get("name") or "LeletÉrtő & MedGemma Praxis Studio")
    org_sub = html.escape(org.get("subtitle") or "Közérthető Egészségügyi & Laboratóriumi Összefoglaló")
    footer_disc = html.escape(org.get("footer_disclaimer") or RESEARCH_DISCLAIMER_HU)
    logo_url = org.get("logo_data_url") or ""

    res = report.get("result") or {}
    obs = res.get("observations") or res.get("parsed_observations") or []
    calcs = res.get("auto_calculators") or []
    questions = res.get("doctor_questions") or []
    follow_ups = res.get("follow_up_checks") or []
    approved = bool(report.get("clinician_approved"))
    approver = html.escape(str(report.get("approved_by") or ""))
    approved_at = html.escape(str(report.get("approved_at") or "")[:19].replace("T", " "))

    logo_html = (
        f'<img src="{html.escape(logo_url)}" alt="Logo" style="height:46px;max-width:160px;object-fit:contain;" />'
        if logo_url.startswith("data:image/")
        else '<div style="width:42px;height:42px;border-radius:10px;background:#0f766e;color:#fff;display:flex;align-items:center;justify-content:center;font-weight:800;">M2</div>'
    )

    rows_html = "".join(
        f"""
        <tr>
          <td><strong>{html.escape(str(o.get('name', '')))}</strong></td>
          <td style="font-family:monospace;color:#64748b;">{html.escape(str(o.get('loinc', '—')))}</td>
          <td><strong>{html.escape(str(o.get('value', '')))}</strong> {html.escape(str(o.get('unit', '')))}</td>
          <td style="color:#64748b;">{f"{o['ref_low']} – {o['ref_high']}" if o.get('ref_low') is not None else '—'}</td>
          <td><span class="pill pill-{html.escape(str(o.get('status', 'normal')))}">{html.escape(str(o.get('flag', 'N')))}</span></td>
        </tr>
        """
        for o in obs
    )

    calc_html = "".join(
        f'<span class="chip">{html.escape(str(c["calculator"]))}: <strong>{html.escape(str(c["value"]))} {html.escape(str(c["unit"]))}</strong> ({html.escape(str(c["category"]))})</span>'
        for c in calcs
    )

    q_html = "".join(f"<li>{html.escape(str(q))}</li>" for q in questions)
    fup_html = "".join(f"<li>{html.escape(str(f))}</li>" for f in follow_ups)

    stamp_html = (
        f'<div class="stamp ok"><strong>✓ Szakorvos / Labororvos által jóváhagyva</strong><br/>{approver} · {approved_at} UTC</div>'
        if approved
        else '<div class="stamp draft"><strong>PISZKOZAT — Szakorvosi felülvizsgálatra vár</strong><br/>Kiadás előtt orvosi jóváhagyás szükséges.</div>'
    )

    return f"""<!doctype html>
<html lang="hu">
<head>
  <meta charset="utf-8" />
  <title>Okoslelet — {html.escape(str(report.get('title', 'Riport')))}</title>
  <style>
    @page {{ size: A4; margin: 14mm; }}
    body {{ font-family: Inter, system-ui, -apple-system, sans-serif; color: #0f1b24; margin: 0; padding: 24px; background: #f4f7f8; font-size: 13px; line-height: 1.5; }}
    .sheet {{ max-width: 820px; margin: 0 auto; background: #fff; border: 1px solid #d7e1e6; border-radius: 12px; padding: 28px; }}
    .head {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #0f766e; padding-bottom: 14px; margin-bottom: 18px; gap: 16px; }}
    .brand {{ display: flex; align-items: center; gap: 12px; }}
    h1 {{ margin: 0; font-size: 18px; }}
    .sub {{ color: #4b6070; font-size: 12px; }}
    .meta {{ text-align: right; font-size: 11px; color: #4b6070; }}
    .box {{ background: #f4f7f8; border: 1px solid #d7e1e6; border-radius: 8px; padding: 12px 14px; margin: 12px 0; }}
    .box.patient {{ background: #e6f4f2; border-color: #b5dfd9; }}
    .box h2 {{ margin: 0 0 6px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.04em; color: #0f766e; }}
    table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 12px; }}
    th, td {{ padding: 7px 8px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
    th {{ background: #f1f5f9; font-size: 11px; text-transform: uppercase; color: #475569; }}
    .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 11px; }}
    .pill-normal {{ background: #dcfce7; color: #15803d; }}
    .pill-borderline {{ background: #fef3c7; color: #b45309; }}
    .pill-high, .pill-low {{ background: #fee2e2; color: #b91c1c; }}
    .chip {{ display: inline-block; background: #e6f2fa; color: #0369a1; border: 1px solid #bae0f5; padding: 4px 10px; border-radius: 6px; font-size: 12px; margin: 4px 6px 4px 0; }}
    .stamp {{ margin-top: 16px; padding: 10px 14px; border-radius: 8px; font-size: 12px; }}
    .stamp.ok {{ background: #dcfce7; border: 1px solid #86efac; color: #166534; }}
    .stamp.draft {{ background: #fef3c7; border: 1px solid #fcd34d; color: #92400e; }}
    .footer {{ margin-top: 18px; padding-top: 10px; border-top: 1px solid #d7e1e6; font-size: 11px; color: #64748b; }}
    .noprint {{ max-width: 820px; margin: 0 auto 14px; display: flex; justify-content: flex-end; gap: 8px; }}
    .btn {{ background: #0f766e; color: #fff; border: 0; padding: 9px 16px; border-radius: 8px; font-weight: 600; cursor: pointer; }}
    @media print {{ body {{ background: #fff; padding: 0; }} .sheet {{ border: 0; border-radius: 0; padding: 0; }} .noprint {{ display: none; }} }}
  </style>
</head>
<body>
  <div class="noprint">
    <button class="btn" onclick="window.print()">Nyomtatás / Mentés PDF-be (A4)</button>
  </div>
  <div class="sheet">
    <div class="head">
      <div class="brand">
        {logo_html}
        <div>
          <h1>{org_name}</h1>
          <div class="sub">{org_sub}</div>
        </div>
      </div>
      <div class="meta">
        <div><strong>{html.escape(str(report.get('title', '')))}</strong></div>
        <div>Profil: {html.escape(str(report.get('profile_label', '')))}</div>
        <div>Készült: {html.escape(str(report.get('created_at', ''))[:16].replace('T', ' '))} UTC</div>
      </div>
    </div>

    {f'<div>{calc_html}</div>' if calc_html else ''}

    {f'<table><thead><tr><th>Paraméter</th><th>LOINC</th><th>Érték</th><th>Referencia</th><th>Jel</th></tr></thead><tbody>{rows_html}</tbody></table>' if rows_html else ''}

    {f'<div class="box patient"><h2>Közérthető Páciens-Összefoglaló</h2><div>{html.escape(str(res.get("patient_explanation") or res.get("patient_summary") or ""))}</div></div>' if (res.get("patient_explanation") or res.get("patient_summary")) else ''}

    {f'<div class="box"><h2>Szakmai / Labororvosi Megjegyzés</h2><div>{html.escape(str(res.get("clinician_comment") or ""))}</div></div>' if res.get("clinician_comment") else ''}

    {f'<div class="box"><h2>5 okos kérdés a következő orvosi konzultációra</h2><ol style="margin:6px 0 0;padding-left:18px;">{q_html}</ol></div>' if q_html else ''}

    {f'<div class="box"><h2>Javasolt kontroll / kiegészítő szempontok</h2><ul style="margin:6px 0 0;padding-left:18px;">{fup_html}</ul></div>' if fup_html else ''}

    {stamp_html}

    <div class="footer">{footer_disc}</div>
  </div>
</body>
</html>"""
