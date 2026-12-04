"""Hungarian GDPR / PII anonymization & PDF text extraction helpers.

Defense-in-depth layer: even when the browser masks personal identifiers before sending,
the backend re-runs `scrub_hungarian_pii()` before any prompt reaches MedGemma 2.
"""

from __future__ import annotations

import base64
import io
import re
from typing import Any

# Regex rules tuned for Hungarian medical & lab documents (TAJ, email, phone, DOB, labeled names/addresses)
_PII_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "taj",
        "[TAJ-TOROLVE]",
        re.compile(r"\b(?:TAJ(?:\s*sz[aá]m)?\s*[:\-]?\s*)?\d{3}[\s\-]\d{3}[\s\-]\d{3}\b", re.IGNORECASE),
    ),
    (
        "email",
        "[EMAIL-TOROLVE]",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "phone",
        "[TELEFON-TOROLVE]",
        re.compile(r"(?:\+36|06)[\s\-/]?(?:20|30|31|50|70|1|\d{2})[\s\-/]?\d{3}[\s\-/]?\d{3,4}\b"),
    ),
    (
        "birth_date",
        "[SZUL-DATUM-TOROLVE]",
        re.compile(
            r"(?:sz[uü]l(?:et[eé]si)?\.?\s*(?:id[oő]|d[aá]tum|hely)?\s*[:\-]?\s*)\d{4}[.\-/]\d{2}[.\-/]\d{2}\.?",
            re.IGNORECASE,
        ),
    ),
    (
        "labeled_name",
        r"\1[NEV-TOROLVE]",
        re.compile(
            r"((?:N[eé]v|P[aá]ciens(?:\s+neve)?|Beteg(?:\s+neve)?|Anyja\s+neve)\s*[:\-]\s*)([A-ZÁÉÍÓÖŐÚÜŰ][a-záéíóöőúüű.\-]+(?:\s+[A-ZÁÉÍÓÖŐÚÜŰ][a-záéíóöőúüű.\-]+){1,3})",
        ),
    ),
    (
        "labeled_address",
        r"\1[LAKCIM-TOROLVE]",
        re.compile(
            r"((?:Lakc[ií]m|C[ií]m)\s*[:\-]\s*)([^\n]{6,80})",
            re.IGNORECASE,
        ),
    ),
]


def scrub_hungarian_pii(text: str) -> dict[str, Any]:
    """Mask Hungarian personal identifiers and return scrubbed text + counts per category."""
    scrubbed = text
    counts: dict[str, int] = {}
    total = 0

    for label, replacement, pattern in _PII_PATTERNS:
        scrubbed, n = pattern.subn(replacement, scrubbed)
        if n > 0:
            counts[label] = counts.get(label, 0) + n
            total += n

    return {
        "scrubbed_text": scrubbed,
        "redacted_total": total,
        "redacted_by_type": counts,
    }


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text from an uploaded lab report PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "A PDF feldolgozáshoz telepítsd a pypdf csomagot: pip install pypdf"
        ) from exc

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []
    for page in reader.pages[:12]:  # Cap pages to protect memory
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(txt.strip())
    return "\n".join(pages)


def extract_text_from_pdf_base64(pdf_base64: str) -> str:
    """Decode base64 (or data:application/pdf;base64,...) and extract text."""
    raw = pdf_base64.strip()
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    pdf_bytes = base64.b64decode(raw)
    return extract_text_from_pdf_bytes(pdf_bytes)
