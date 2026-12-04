"""FastAPI service & built-in scientific Web Dashboard for CellGemma-E4B + Gemma 4 Agent Tools."""

from __future__ import annotations

from collections import defaultdict, deque
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cellgemma_lab.billing_integrations import (
    evaluate_production_readiness,
    issue_billingo_invoice,
    verify_stripe_signature,
)
from cellgemma_lab.config import DATASET_CATALOG, RuntimeConfig
from cellgemma_lab.hardware import detect_hardware
from cellgemma_lab.medgemma_service import (
    MedGemmaStudioService,
    render_printable_okoslelet_html,
    run_clinical_calculator,
)
from cellgemma_lab.pipeline import CellGemmaPipeline, PerturbationRequest
from cellgemma_lab.privacy import extract_text_from_pdf_base64, scrub_hungarian_pii
from cellgemma_lab.saas_store import PLANS, SaaSStore

STATIC_DIR = Path(__file__).parent / "static"


class _SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter (60-second window)."""

    def __init__(self, max_per_minute: int) -> None:
        self.max_per_minute = max(0, max_per_minute)
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.max_per_minute <= 0:
            return True
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_per_minute:
                return False
            bucket.append(now)
            return True


class PredictPayload(BaseModel):
    dataset: str = Field(default="tahoe", description="One of the 13 pretrained CellGemma datasets")
    perturbation_type: str = Field(
        default="small_molecule",
        description="small_molecule | crispr | cytokine | clinical | raw",
    )
    drug_name: str | None = None
    drug_smiles: str | None = None
    concentration: str | None = None
    gene_symbols: list[str] = Field(default_factory=list)
    clinical_treatment: str | None = None
    raw_perturbation_text: str | None = None
    cell_idx: int = 0
    custom_genes: list[str] | None = None
    custom_expression: list[float] | None = None
    is_raw_counts: bool = False
    temperature: float | None = None
    max_new_tokens: int | None = None
    top_n: int = Field(default=15, ge=1, le=200)


class ScreenPayload(BaseModel):
    dataset: str = "tahoe"
    perturbations: list[PredictPayload]


class SoapFhirPayload(BaseModel):
    note_text: str = Field(..., min_length=3, description="Szabad szöveges ambuláns jegyzet vagy diktálás")
    patient_label: str = Field(default="Páciens #2026-041")
    clinic_role: str = Field(default="haziorvos")
    mode: str = Field(default="auto", description="auto | live | sandbox")
    base_url: str | None = None
    model: str | None = None
    enable_thinking: bool = False


class LabAnalyzePayload(BaseModel):
    lab_text: str = Field(..., min_length=3, description="Laborlelet sorok (Paraméter: érték egység)")
    patient_age: int = Field(default=54, ge=1, le=120)
    patient_sex: str = Field(default="female")
    clinical_context: str = Field(default="")
    profile_label: str = Field(default="Saját profil")
    report_title: str = Field(default="Laborlelet elemzés")
    measured_at: str | None = None
    mode: str = Field(default="auto")
    base_url: str | None = None
    model: str | None = None
    enable_thinking: bool = False


class VisionAnalyzePayload(BaseModel):
    image_data_url: str = Field(..., min_length=5)
    modality: str = Field(default="microscopy")
    question: str = Field(default="Írd le strukturáltan a látható jellemzőket és a hiányzó klinikai adatokat.")
    mode: str = Field(default="auto")
    base_url: str | None = None
    model: str | None = None
    enable_thinking: bool = False


class CalculatorPayload(BaseModel):
    calculator: str = Field(..., description="egfr | bmi | homa_ir | corrected_calcium | cha2ds2_vasc")
    params: dict[str, Any] = Field(default_factory=dict)


class RegisterPayload(BaseModel):
    email: str
    password: str
    full_name: str = ""
    account_type: str = Field(default="b2c", description="b2c | b2b")
    org_name: str | None = None


class LoginPayload(BaseModel):
    email: str
    password: str


class SupabaseOAuthPayload(BaseModel):
    access_token: str = Field(..., min_length=10)


class ProfileUpdatePayload(BaseModel):
    full_name: str | None = None
    default_age: int | None = Field(default=None, ge=1, le=120)
    default_sex: str | None = None
    family_profiles: list[dict[str, Any]] | None = None


class CheckoutPayload(BaseModel):
    tier: str


class BrandingPayload(BaseModel):
    name: str = Field(..., min_length=2)
    subtitle: str = ""
    logo_data_url: str = ""
    footer_disclaimer: str = ""


class ScrubPayload(BaseModel):
    text: str


class PdfExtractPayload(BaseModel):
    pdf_base64: str = Field(..., min_length=10)
    filename: str = "lelet.pdf"


# Native Gemma 4 Tool JSON schemas consumed by Flutter Edge AI & LiteRT-LM CLI agents
GEMMA4_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "predict_drug_perturbation",
        "description": (
            "Run CellGemma-E4B (Stage 1 + ExpressionDecoder) to predict single-cell "
            "transcriptional response (upregulated/downregulated genes, LFC, pathways) "
            "for a small-molecule drug."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dataset": {
                    "type": "string",
                    "enum": ["tahoe", "sciplex", "emeraldbay", "l1000"],
                    "description": "Small-molecule ExpressionDecoder dataset (default: tahoe).",
                },
                "drug_name": {"type": "string", "description": "Compound name (e.g. Panobinostat)."},
                "drug_smiles": {"type": "string", "description": "Optional canonical SMILES string."},
                "concentration": {
                    "type": "string",
                    "description": "Dose with explicit units (e.g. 0.5 uM).",
                },
                "cell_idx": {"type": "integer", "description": "Control cell index (default: 0)."},
            },
            "required": ["drug_name"],
        },
    },
    {
        "name": "predict_gene_knockdown",
        "description": (
            "Run CellGemma-E4B to predict single-cell transcriptional response to single or "
            "combinatorial CRISPR gene knockdowns using official knowledge-graph gene descriptions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dataset": {
                    "type": "string",
                    "enum": ["k562", "hepg2", "jurkat", "rpe1", "norman", "vcc"],
                    "description": "CRISPR ExpressionDecoder dataset (default: k562).",
                },
                "gene_symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One or more uppercase HGNC gene symbols (e.g. ['MYC'] or ['MYC', 'TP53']).",
                },
                "cell_idx": {"type": "integer", "description": "Control cell index (default: 0)."},
            },
            "required": ["gene_symbols"],
        },
    },
    {
        "name": "predict_cytokine_response",
        "description": (
            "Run CellGemma-E4B on PBMC immune cohorts (parse or dong) for cytokine stimulations "
            "(e.g. IFNG, TNF, IL6)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dataset": {
                    "type": "string",
                    "enum": ["parse", "dong"],
                    "description": "PBMC cytokine dataset (default: parse).",
                },
                "gene_symbols": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Cytokine HGNC gene symbols (e.g. ['IFNG']).",
                },
            },
            "required": ["gene_symbols"],
        },
    },
    {
        "name": "lookup_gene_knowledge",
        "description": "Search CellGemma's WikiCrow knowledge-graph sentences for human protein-coding genes.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Gene symbol or keyword (e.g. MYC, TP53)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_cellgemma_datasets",
        "description": "List all 13 pretrained CellGemma ExpressionDecoder datasets and benchmarks.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def create_app(
    config: RuntimeConfig | None = None,
    pipeline: CellGemmaPipeline | None = None,
    saas_db_path: str | Path | None = None,
) -> FastAPI:
    cfg = config or RuntimeConfig.from_env()
    pipe = pipeline or CellGemmaPipeline(config=cfg)
    saas = SaaSStore(db_path=saas_db_path)

    app = FastAPI(
        title="CellGemma-E4B & Gemma 4 Local Lab API",
        version="0.1.0",
        description=(
            "Local two-stage CellGemma-E4B biological perturbation prediction service "
            "with Gemma 4 LiteRT-LM tool-calling integration."
        ),
    )

    cors_raw = os.getenv("CORS_ALLOW_ORIGINS", "*").strip()
    cors_origins = [o.strip() for o in cors_raw.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=cors_origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    try:
        rate_limit_per_min = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
    except ValueError:
        rate_limit_per_min = 60
    rate_limiter = _SlidingWindowRateLimiter(rate_limit_per_min)
    processed_stripe_events: set[str] = set()

    @app.middleware("http")
    async def medgemma_rate_limit_middleware(request: Request, call_next: Any) -> Any:
        if request.method == "POST" and request.url.path.startswith("/api/medgemma/"):
            client_ip = (
                request.headers.get("x-forwarded-for", "").split(",")[0].strip()
                or (request.client.host if request.client else "unknown")
            )
            if not rate_limiter.allow(client_ip):
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": (
                            f"Túl sok kérés ({rate_limit_per_min}/perc limit). "
                            "Kérjük, várjon egy percet az újrapróbálkozás előtt."
                        )
                    },
                    headers={"Retry-After": "60"},
                )
        return await call_next(request)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return HTMLResponse(index_path.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>CellGemma Lab API is running. Visit /docs</h1>")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": pipe.backend.name,
            "model_id": pipe.backend.model_id,
            "is_mock": pipe.backend.is_mock,
            "datasets_available": len(DATASET_CATALOG),
        }

    @app.get("/hardware")
    def hardware() -> dict[str, Any]:
        return detect_hardware().to_dict()

    @app.get("/datasets")
    def datasets() -> dict[str, Any]:
        return {
            "count": len(DATASET_CATALOG),
            "datasets": [d.to_dict() for d in DATASET_CATALOG.values()],
        }

    @app.get("/genes/search")
    def genes_search(
        q: str = Query(default="", description="Gene symbol prefix or biological keyword"),
        limit: int = Query(default=20, ge=1, le=100),
    ) -> dict[str, Any]:
        results = pipe.assets.search_genes(q, limit=limit)
        return {"query": q, "count": len(results), "results": results}

    @app.get("/agent/tool-schemas")
    def tool_schemas() -> dict[str, Any]:
        return {"tools": GEMMA4_TOOL_SCHEMAS}

    @app.post("/predict")
    def predict(payload: PredictPayload) -> dict[str, Any]:
        try:
            req = PerturbationRequest(
                dataset=payload.dataset,
                perturbation_type=payload.perturbation_type,
                drug_name=payload.drug_name,
                drug_smiles=payload.drug_smiles,
                concentration=payload.concentration,
                gene_symbols=payload.gene_symbols,
                clinical_treatment=payload.clinical_treatment,
                raw_perturbation_text=payload.raw_perturbation_text,
                cell_idx=payload.cell_idx,
                custom_genes=payload.custom_genes,
                custom_expression=payload.custom_expression,
                is_raw_counts=payload.is_raw_counts,
                temperature=payload.temperature,
                max_new_tokens=payload.max_new_tokens,
                top_n=payload.top_n,
            )
            result = pipe.predict(req)
            result.pop("_lfc_vector", None)
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    med_svc = MedGemmaStudioService()

    def _extract_bearer(authorization: str | None) -> str | None:
        if not authorization:
            return None
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
        return authorization.strip()

    def _optional_user(authorization: str | None) -> dict[str, Any] | None:
        return saas.verify_token(_extract_bearer(authorization))

    def _require_user(authorization: str | None) -> dict[str, Any]:
        user = _optional_user(authorization)
        if not user:
            raise HTTPException(status_code=401, detail="Bejelentkezés szükséges.")
        return user

    @app.get("/studio", response_class=HTMLResponse)
    def studio_dashboard() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return HTMLResponse(index_path.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>LeletÉrtő &amp; MedGemma Praxis Studio API is running. Visit /docs</h1>")

    # ---------- Auth & GDPR ----------

    def _is_workspace_locked() -> bool:
        return os.getenv("LOCK_PUBLIC_WORKSPACE", "").strip().lower() in ("1", "true", "yes", "on")

    @app.get("/api/auth/config")
    def auth_config() -> dict[str, Any]:
        sb_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
        sb_anon = os.getenv("SUPABASE_ANON_KEY", "").strip()
        enabled = bool(sb_url and sb_anon and "YOUR_PROJECT_REF" not in sb_url)
        return {
            "google_oauth_enabled": enabled,
            "supabase_url": sb_url if enabled else "",
            "provider": "google",
            "fallback_modes": ["email", "demo"],
            "workspace_locked": _is_workspace_locked(),
        }

    @app.post("/api/auth/oauth/supabase")
    def auth_oauth_supabase(payload: SupabaseOAuthPayload) -> dict[str, Any]:
        if _is_workspace_locked():
            raise HTTPException(
                status_code=403,
                detail="A belső rendszer jelenleg fejlesztés és zárt tesztelés alatt áll.",
            )
        sb_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
        sb_anon = os.getenv("SUPABASE_ANON_KEY", "").strip()
        if not sb_url or not sb_anon:
            raise HTTPException(status_code=503, detail="A Google / Supabase belépés még nincs beállítva.")

        import httpx

        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.get(
                    f"{sb_url}/auth/v1/user",
                    headers={
                        "apikey": sb_anon,
                        "Authorization": f"Bearer {payload.access_token}",
                    },
                )
            if resp.status_code != 200:
                raise HTTPException(status_code=401, detail="Érvénytelen vagy lejárt Google / Supabase munkamenet.")
            info = resp.json()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"OAuth ellenőrzési hiba: {exc}") from exc

        email = str(info.get("email") or "").strip().lower()
        if not email:
            raise HTTPException(status_code=400, detail="A Google fiókhoz nem tartozik igazolt e-mail cím.")
        meta = info.get("user_metadata") or {}
        full_name = str(meta.get("full_name") or meta.get("name") or email.split("@", 1)[0]).strip()
        return saas.authenticate_or_create_oauth(email=email, full_name=full_name, provider="google")

    @app.post("/api/auth/register")
    def auth_register(payload: RegisterPayload) -> dict[str, Any]:
        if _is_workspace_locked():
            raise HTTPException(
                status_code=403,
                detail="A belső rendszer jelenleg fejlesztés és zárt tesztelés alatt áll.",
            )
        try:
            return saas.register_user(
                email=payload.email,
                password=payload.password,
                full_name=payload.full_name,
                account_type=payload.account_type,
                org_name=payload.org_name,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/auth/login")
    def auth_login(payload: LoginPayload) -> dict[str, Any]:
        if _is_workspace_locked():
            raise HTTPException(
                status_code=403,
                detail="A belső rendszer jelenleg fejlesztés és zárt tesztelés alatt áll.",
            )
        try:
            return saas.authenticate(payload.email, payload.password)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    @app.get("/api/auth/me")
    def auth_me(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        return {"user": _require_user(authorization)}

    @app.patch("/api/auth/me")
    def auth_update_me(
        payload: ProfileUpdatePayload,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        try:
            updated = saas.update_user_profile(
                user["id"],
                full_name=payload.full_name,
                default_age=payload.default_age,
                default_sex=payload.default_sex,
                family_profiles=payload.family_profiles,
            )
            return {"user": updated}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/auth/me/data")
    def auth_delete_data(
        delete_account: bool = Query(default=False),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        return saas.delete_user_data(user["id"], user["email"], delete_account=delete_account)

    # ---------- Billing & Quotas ----------

    @app.get("/api/billing/plans")
    def billing_plans() -> dict[str, Any]:
        return {"plans": list(PLANS.values())}

    @app.post("/api/billing/checkout")
    def billing_checkout(
        payload: CheckoutPayload,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        try:
            updated = saas.change_plan(user["id"], payload.tier)
            return {
                "status": "activated",
                "provider": "sandbox-checkout (Stripe / Barion kész)",
                "user": updated,
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/billing/webhook/stripe")
    async def billing_webhook_stripe(
        request: Request,
        stripe_signature: str | None = Header(default=None, alias="Stripe-Signature"),
    ) -> dict[str, Any]:
        raw_body = await request.body()
        webhook_secret = os.getenv("STRIPE_WEBHOOK_SECRET", "").strip()
        if webhook_secret:
            if not verify_stripe_signature(raw_body, stripe_signature, webhook_secret):
                raise HTTPException(status_code=400, detail="Érvénytelen Stripe-Signature fejléc.")

        try:
            event = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Érvénytelen JSON webhook törzs: {exc}") from exc

        event_id = str(event.get("id") or "")
        if event_id and event_id in processed_stripe_events:
            return {"received": True, "duplicate": True, "event_id": event_id}

        event_type = str(event.get("type") or "")
        obj = (event.get("data") or {}).get("object") or {}
        if event_type == "checkout.session.completed":
            metadata = obj.get("metadata") or {}
            user_id = str(metadata.get("user_id") or "").strip()
            tier = str(metadata.get("tier") or "").strip()
            if not user_id or not tier:
                raise HTTPException(
                    status_code=400,
                    detail="Hiányzó metadata.user_id vagy metadata.tier a Stripe eseményben.",
                )
            try:
                updated_user = saas.change_plan(user_id, tier)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            plan = PLANS.get(tier, {})
            invoice = issue_billingo_invoice(
                email=updated_user["email"],
                full_name=updated_user.get("full_name") or updated_user["email"],
                plan_name=str(plan.get("name") or tier),
                amount_huf=int(plan.get("price_huf") or 0),
                external_ref=event_id or str(obj.get("id") or ""),
            )
            if event_id:
                processed_stripe_events.add(event_id)
            return {
                "received": True,
                "event_type": event_type,
                "upgraded": True,
                "user_id": user_id,
                "tier": tier,
                "invoice": invoice,
            }

        if event_id:
            processed_stripe_events.add(event_id)
        return {"received": True, "event_type": event_type, "upgraded": False}

    @app.get("/api/system/readiness")
    def system_readiness() -> dict[str, Any]:
        med_status = med_svc.probe_runtimes()
        readiness = evaluate_production_readiness(med_status)
        readiness["medgemma_runtime"] = med_status.get("mode", "sandbox")
        return readiness

    # ---------- Privacy & PDF Extraction ----------

    @app.post("/api/privacy/scrub")
    def privacy_scrub(payload: ScrubPayload) -> dict[str, Any]:
        return scrub_hungarian_pii(payload.text)

    @app.post("/api/reports/extract-pdf")
    def extract_pdf(payload: PdfExtractPayload) -> dict[str, Any]:
        try:
            raw_text = extract_text_from_pdf_base64(payload.pdf_base64)
            scrubbed = scrub_hungarian_pii(raw_text)
            return {
                "filename": payload.filename,
                "characters": len(raw_text),
                "scrubbed_text": scrubbed["scrubbed_text"],
                "redacted_total": scrubbed["redacted_total"],
                "redacted_by_type": scrubbed["redacted_by_type"],
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"PDF feldolgozási hiba: {exc}") from exc

    # ---------- Organization White-Label Branding ----------

    @app.get("/api/org/branding")
    def get_org_branding(authorization: str | None = Header(default=None)) -> dict[str, Any]:
        user = _require_user(authorization)
        return {"organization": user.get("organization")}

    @app.put("/api/org/branding")
    def put_org_branding(
        payload: BrandingPayload,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        org = saas.update_org_branding(
            user["id"],
            name=payload.name,
            subtitle=payload.subtitle,
            logo_data_url=payload.logo_data_url,
            footer_disclaimer=payload.footer_disclaimer,
        )
        return {"organization": org}

    # ---------- Saved Reports, Trends, Approval & Printable A4 Okoslelet ----------

    @app.get("/api/reports")
    def list_reports(
        limit: int = Query(default=30, ge=1, le=100),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        return {"reports": saas.list_reports(user["id"], limit=limit)}

    @app.get("/api/reports/trends")
    def report_trends(
        profile: str | None = Query(default=None),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        return saas.get_lab_trends(user["id"], profile_label=profile)

    @app.post("/api/reports/{report_id}/approve")
    def approve_report(
        report_id: str,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        try:
            rep = saas.approve_report(report_id, user["id"], user["full_name"], user["email"])
            return {"status": "approved", "report": rep}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/reports/{report_id}/print", response_class=HTMLResponse)
    def print_report(
        report_id: str,
        token: str | None = Query(default=None),
        authorization: str | None = Header(default=None),
    ) -> HTMLResponse:
        user = saas.verify_token(token) if token else _optional_user(authorization)
        if not user:
            raise HTTPException(status_code=401, detail="Bejelentkezés szükséges a PDF nézethez.")
        rep = saas.get_report(report_id, user["id"])
        if not rep:
            raise HTTPException(status_code=404, detail="A riport nem található.")
        return HTMLResponse(render_printable_okoslelet_html(rep))

    @app.get("/api/audit")
    def list_audit(
        limit: int = Query(default=25, ge=1, le=100),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _require_user(authorization)
        return {"logs": saas.list_audit_logs(user["id"], limit=limit)}

    @app.get("/api/admin/metrics")
    def admin_metrics() -> dict[str, Any]:
        return saas.admin_metrics()

    # ---------- MedGemma 2 Core Endpoints (with optional SaaS quota & persistence) ----------

    @app.get("/api/medgemma/status")
    def medgemma_status(
        base_url: str | None = Query(default=None),
        model: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return med_svc.probe_runtimes(custom_base_url=base_url, custom_model=model)

    @app.post("/api/medgemma/soap-fhir")
    def medgemma_soap_fhir(
        payload: SoapFhirPayload,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _optional_user(authorization)
        quota_info = None
        if user:
            try:
                quota_info = saas.consume_quota(user["id"])
            except PermissionError as exc:
                raise HTTPException(status_code=402, detail=str(exc)) from exc

        res = med_svc.generate_soap_and_fhir(
            note_text=payload.note_text,
            patient_label=payload.patient_label,
            clinic_role=payload.clinic_role,
            mode=payload.mode,
            base_url=payload.base_url,
            model=payload.model,
            enable_thinking=payload.enable_thinking,
        )
        if user:
            rid = saas.save_report(
                user_id=user["id"],
                org_id=user.get("org_id"),
                report_type="soap",
                profile_label=payload.patient_label,
                title=f"SOAP — {payload.patient_label}",
                result=res,
                redacted_pii_count=int(res.get("pii_redacted_count", 0)),
            )
            res["report_id"] = rid
            res["quota"] = quota_info
        return res

    @app.post("/api/medgemma/lab-analyze")
    def medgemma_lab_analyze(
        payload: LabAnalyzePayload,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _optional_user(authorization)
        quota_info = None
        if user:
            try:
                quota_info = saas.consume_quota(user["id"])
            except PermissionError as exc:
                raise HTTPException(status_code=402, detail=str(exc)) from exc

        res = med_svc.analyze_lab_panel(
            lab_text=payload.lab_text,
            patient_age=payload.patient_age,
            patient_sex=payload.patient_sex,
            clinical_context=payload.clinical_context,
            mode=payload.mode,
            base_url=payload.base_url,
            model=payload.model,
            enable_thinking=payload.enable_thinking,
        )
        if user:
            rid = saas.save_report(
                user_id=user["id"],
                org_id=user.get("org_id"),
                report_type="lab",
                profile_label=payload.profile_label,
                title=payload.report_title,
                result=res,
                redacted_pii_count=int(res.get("pii_redacted_count", 0)),
                measured_at=payload.measured_at,
            )
            res["report_id"] = rid
            res["quota"] = quota_info
        return res

    @app.post("/api/medgemma/vision")
    def medgemma_vision(
        payload: VisionAnalyzePayload,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        user = _optional_user(authorization)
        quota_info = None
        if user:
            try:
                quota_info = saas.consume_quota(user["id"])
            except PermissionError as exc:
                raise HTTPException(status_code=402, detail=str(exc)) from exc

        res = med_svc.analyze_vision(
            image_data_url=payload.image_data_url,
            modality=payload.modality,
            question=payload.question,
            mode=payload.mode,
            base_url=payload.base_url,
            model=payload.model,
            enable_thinking=payload.enable_thinking,
        )
        if user:
            rid = saas.save_report(
                user_id=user["id"],
                org_id=user.get("org_id"),
                report_type="vision",
                profile_label=payload.modality,
                title=f"Vision — {payload.modality}",
                result=res,
            )
            res["report_id"] = rid
            res["quota"] = quota_info
        return res

    @app.post("/api/medgemma/calculate")
    def medgemma_calculate(payload: CalculatorPayload) -> dict[str, Any]:
        try:
            return run_clinical_calculator(payload.calculator, payload.params)
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/screen")
    def screen(payload: ScreenPayload) -> dict[str, Any]:
        if not payload.perturbations:
            raise HTTPException(status_code=400, detail="perturbations list cannot be empty")
        try:
            reqs = [
                PerturbationRequest(
                    dataset=payload.dataset,
                    perturbation_type=p.perturbation_type,
                    drug_name=p.drug_name,
                    drug_smiles=p.drug_smiles,
                    concentration=p.concentration,
                    gene_symbols=p.gene_symbols,
                    clinical_treatment=p.clinical_treatment,
                    raw_perturbation_text=p.raw_perturbation_text,
                    cell_idx=p.cell_idx,
                    temperature=p.temperature,
                    max_new_tokens=p.max_new_tokens,
                    top_n=p.top_n,
                )
                for p in payload.perturbations
            ]
            return pipe.screen(payload.dataset, reqs)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Screening failed: {exc}") from exc

    return app
