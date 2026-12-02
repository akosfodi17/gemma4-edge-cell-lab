"""FastAPI service & built-in scientific Web Dashboard for CellGemma-E4B + Gemma 4 Agent Tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from cellgemma_lab.config import DATASET_CATALOG, RuntimeConfig
from cellgemma_lab.hardware import detect_hardware
from cellgemma_lab.pipeline import CellGemmaPipeline, PerturbationRequest

STATIC_DIR = Path(__file__).parent / "static"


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
) -> FastAPI:
    cfg = config or RuntimeConfig.from_env()
    pipe = pipeline or CellGemmaPipeline(config=cfg)

    app = FastAPI(
        title="CellGemma-E4B & Gemma 4 Local Lab API",
        version="0.1.0",
        description=(
            "Local two-stage CellGemma-E4B biological perturbation prediction service "
            "with Gemma 4 LiteRT-LM tool-calling integration."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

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
