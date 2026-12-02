"""Unified two-stage CellGemmaPipeline combining Stage 1 LLM, Stage 2 ExpressionDecoder, and analytics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from cellgemma_lab.analysis import compare_lfc_profiles, summarize_prediction
from cellgemma_lab.backends import CellGemmaBackend, resolve_backend
from cellgemma_lab.config import DATASET_CATALOG, RuntimeConfig
from cellgemma_lab.decoder import (
    CellGemmaAssetStore,
    build_perturbation_text,
    build_prompt,
    reconstruct_expression,
)


@dataclass
class PerturbationRequest:
    dataset: str
    perturbation_type: str = "small_molecule"  # small_molecule | crispr | cytokine | clinical | raw
    drug_name: str | None = None
    drug_smiles: str | None = None
    concentration: str | None = None
    gene_symbols: list[str] = field(default_factory=list)
    clinical_treatment: str | None = None
    raw_perturbation_text: str | None = None
    cell_idx: int = 0
    custom_genes: list[str] | None = None
    custom_expression: list[float] | None = None
    is_raw_counts: bool = False
    temperature: float | None = None
    max_new_tokens: int | None = None
    top_n: int = 15


class CellGemmaPipeline:
    """High-level orchestrator for CellGemma-E4B perturbation prediction & compound screening."""

    def __init__(
        self,
        config: RuntimeConfig | None = None,
        backend: CellGemmaBackend | None = None,
        assets: CellGemmaAssetStore | None = None,
    ) -> None:
        self.config = config or RuntimeConfig.from_env()
        self.backend = backend or resolve_backend(self.config)
        self.assets = assets or CellGemmaAssetStore(
            model_id=self.config.model_id,
            cache_dir=self.config.cache_dir,
        )

    def predict(self, req: PerturbationRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        ds = req.dataset.lower().strip()
        if ds not in DATASET_CATALOG:
            raise ValueError(f"Unknown dataset '{req.dataset}'. Valid: {sorted(DATASET_CATALOG)}")

        decoder, _, decoder_source = self.assets.load_decoder(ds)
        cell = self.assets.load_control_cell(
            ds,
            cell_idx=req.cell_idx,
            custom_genes=req.custom_genes,
            custom_expression=req.custom_expression,
            is_raw_counts=req.is_raw_counts,
        )

        perturbation_text = build_perturbation_text(
            perturbation_type=req.perturbation_type,
            drug_name=req.drug_name,
            drug_smiles=req.drug_smiles,
            concentration=req.concentration,
            gene_symbols=req.gene_symbols,
            clinical_treatment=req.clinical_treatment,
            raw_text=req.raw_perturbation_text,
            kg_lookup=self.assets.get_kg_sentence,
        )

        prompt = build_prompt(
            perturbation_text=perturbation_text,
            genes=cell.genes,
            ctrl_expr=cell.ctrl_expr,
            baseline=cell.baseline,
        )

        stage1 = self.backend.generate(
            prompt,
            genes_hint=cell.genes,
            perturbation_text=perturbation_text,
            temperature=req.temperature if req.temperature is not None else self.config.temperature,
            max_new_tokens=req.max_new_tokens if req.max_new_tokens is not None else self.config.max_new_tokens,
        )

        pred_expr, pred_lfc, stage1_up, stage1_down = reconstruct_expression(
            text=stage1.raw_text,
            genes=cell.genes,
            ctrl_expr=cell.ctrl_expr,
            baseline=cell.baseline,
            decoder=decoder,
        )

        summary = summarize_prediction(
            genes=cell.genes,
            ctrl_expr=cell.ctrl_expr,
            baseline=cell.baseline,
            predicted_expr=pred_expr,
            predicted_lfc=pred_lfc,
            stage1_up=stage1_up,
            stage1_down=stage1_down,
            top_n=req.top_n,
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "dataset": ds,
            "dataset_display": DATASET_CATALOG[ds].display_name,
            "cell_idx": cell.cell_idx,
            "perturbation_text": perturbation_text,
            "stage1": {
                "backend": stage1.backend_name,
                "model_id": stage1.model_id,
                "is_mock": stage1.is_mock,
                "raw_deg_text": stage1.raw_text,
                "upregulated_genes": stage1_up,
                "downregulated_genes": stage1_down,
            },
            "stage2": {
                "decoder_source": decoder_source,
                "control_source": cell.source,
            },
            "analysis": summary,
            "elapsed_ms": elapsed_ms,
            "disclaimer": (
                "Research use only (Apache 2.0). Predictions reflect single-cell perturbation patterns "
                "and require independent laboratory validation; not for clinical diagnosis."
            ),
            "_lfc_vector": pred_lfc,  # stripped before JSON serialization in API
        }

    def screen(
        self,
        dataset: str,
        perturbations: list[PerturbationRequest],
    ) -> dict[str, Any]:
        """Run an in-silico multi-perturbation screen and compare transcriptional responses."""
        results: list[dict[str, Any]] = []
        lfc_vectors: dict[str, np.ndarray] = {}

        for idx, item in enumerate(perturbations):
            item.dataset = dataset
            res = self.predict(item)
            label = (
                item.drug_name
                or ("+".join(item.gene_symbols) if item.gene_symbols else None)
                or item.clinical_treatment
                or f"perturbation_{idx + 1}"
            )
            lfc_vectors[label] = res.pop("_lfc_vector")
            results.append({"label": label, **res})

        results.sort(key=lambda r: r["analysis"]["stats"]["lfc_l2_norm"], reverse=True)
        similarity = compare_lfc_profiles(lfc_vectors)

        return {
            "dataset": dataset,
            "count": len(results),
            "ranked_results": results,
            "cosine_similarity_matrix": similarity,
        }
