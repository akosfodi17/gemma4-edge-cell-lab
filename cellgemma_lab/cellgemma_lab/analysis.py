"""Downstream bioinformatics analytics for CellGemma predicted expression & LFC vectors."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

# Curated MSigDB-inspired biological hallmark gene signatures for instant biological interpretation
HALLMARK_PATHWAYS: dict[str, list[str]] = {
    "Cell Cycle & Proliferation (G2M/E2F)": [
        "MYC", "CDK2", "CDK4", "CCND1", "CCNE1", "E2F1", "MKI67", "TOP2A", "PCNA", "MCM2", "AURKA", "PLK1", "BIRC5",
    ],
    "p53 & DNA Damage / Cell Cycle Arrest": [
        "TP53", "CDKN1A", "MDM2", "GADD45A", "BAX", "BBC3", "PMAIP1", "FAS", "RB1",
    ],
    "Apoptosis & Stress Response (UPR/ER)": [
        "BAX", "BCL2", "CASP3", "BBC3", "PMAIP1", "ATF3", "DDIT3", "HSPA5", "XBP1", "FAS",
    ],
    "Interferon & Antigen Presentation (Immune)": [
        "STAT1", "IRF1", "IRF7", "ISG15", "MX1", "OAS1", "IFIT1", "IFIT3", "CXCL10", "HLA-A", "HLA-B", "B2M", "TAP1", "PSMB8", "PSMB9", "CD274",
    ],
    "NF-kB & Inflammatory Signaling": [
        "TNF", "IL6", "CCL2", "CXCL10", "NFKBIA", "RELA", "JUN", "FOS", "STAT3",
    ],
    "Epigenetic / Chromatin Remodeling": [
        "HIST1H1C", "H2AC6", "HDAC1", "HDAC2", "EP300", "BRD4", "EZH2", "KDM1A", "DNMT1",
    ],
    "Oxidative Stress & Glycolytic Metabolism": [
        "HMOX1", "NQO1", "GCLC", "SOD2", "GPX4", "HIF1A", "LDHA", "PKM", "HK2", "SLC2A1",
    ],
    "MAPK / PI3K-AKT Growth Signaling": [
        "KRAS", "BRAF", "MAP2K1", "MAPK1", "DUSP6", "SPRY2", "ETV4", "ETV5", "EGFR", "AKT1", "MTOR", "PTEN",
    ],
}


@dataclass
class GeneShift:
    gene: str
    direction: str  # "up" | "down"
    rank_in_stage1: int | None
    control_expr: float
    baseline_expr: float
    predicted_expr: float
    predicted_lfc: float
    residual_delta: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PathwayScore:
    pathway: str
    matched_genes: list[str]
    mean_lfc: float
    direction: str  # "activated" | "repressed" | "neutral"

    def to_dict(self) -> dict:
        return asdict(self)


def summarize_prediction(
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    predicted_expr: np.ndarray,
    predicted_lfc: np.ndarray,
    stage1_up: list[str],
    stage1_down: list[str],
    top_n: int = 15,
) -> dict:
    """Compute ranked DEG tables, summary stats, and pathway enrichment scores."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    up_rank = {g: i + 1 for i, g in enumerate(stage1_up)}
    down_rank = {g: i + 1 for i, g in enumerate(stage1_down)}

    residual = predicted_expr - baseline

    # Top upregulated by predicted LFC
    order_desc = np.argsort(predicted_lfc)[::-1]
    top_up: list[GeneShift] = []
    for idx in order_desc:
        val = float(predicted_lfc[int(idx)])
        if val <= 0 and len(top_up) > 0:
            break
        g = genes[int(idx)]
        top_up.append(
            GeneShift(
                gene=g,
                direction="up",
                rank_in_stage1=up_rank.get(g),
                control_expr=round(float(ctrl_expr[int(idx)]), 4),
                baseline_expr=round(float(baseline[int(idx)]), 4),
                predicted_expr=round(float(predicted_expr[int(idx)]), 4),
                predicted_lfc=round(val, 4),
                residual_delta=round(float(residual[int(idx)]), 4),
            )
        )
        if len(top_up) >= top_n:
            break

    # Top downregulated by predicted LFC
    order_asc = np.argsort(predicted_lfc)
    top_down: list[GeneShift] = []
    for idx in order_asc:
        val = float(predicted_lfc[int(idx)])
        if val >= 0 and len(top_down) > 0:
            break
        g = genes[int(idx)]
        top_down.append(
            GeneShift(
                gene=g,
                direction="down",
                rank_in_stage1=down_rank.get(g),
                control_expr=round(float(ctrl_expr[int(idx)]), 4),
                baseline_expr=round(float(baseline[int(idx)]), 4),
                predicted_expr=round(float(predicted_expr[int(idx)]), 4),
                predicted_lfc=round(val, 4),
                residual_delta=round(float(residual[int(idx)]), 4),
            )
        )
        if len(top_down) >= top_n:
            break

    # Pathway enrichment scores
    pathways: list[PathwayScore] = []
    for name, members in HALLMARK_PATHWAYS.items():
        present = [g for g in members if g in gene_to_idx]
        if not present:
            continue
        lfcs = [float(predicted_lfc[gene_to_idx[g]]) for g in present]
        mean_lfc = float(np.mean(lfcs))
        direction = "activated" if mean_lfc > 0.05 else ("repressed" if mean_lfc < -0.05 else "neutral")
        pathways.append(
            PathwayScore(
                pathway=name,
                matched_genes=present,
                mean_lfc=round(mean_lfc, 4),
                direction=direction,
            )
        )
    pathways.sort(key=lambda p: abs(p.mean_lfc), reverse=True)

    l2_norm = float(np.linalg.norm(predicted_lfc))
    mean_abs_lfc = float(np.mean(np.abs(predicted_lfc))) if len(predicted_lfc) else 0.0

    return {
        "stats": {
            "num_genes": len(genes),
            "stage1_up_count": len(stage1_up),
            "stage1_down_count": len(stage1_down),
            "lfc_l2_norm": round(l2_norm, 4),
            "mean_abs_lfc": round(mean_abs_lfc, 4),
            "max_up_lfc": round(float(np.max(predicted_lfc)) if len(predicted_lfc) else 0.0, 4),
            "max_down_lfc": round(float(np.min(predicted_lfc)) if len(predicted_lfc) else 0.0, 4),
        },
        "top_upregulated": [g.to_dict() for g in top_up],
        "top_downregulated": [g.to_dict() for g in top_down],
        "pathways": [p.to_dict() for p in pathways],
    }


def compare_lfc_profiles(
    profiles: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Compute pairwise cosine similarity matrix across screened perturbations."""
    names = list(profiles.keys())
    matrix: dict[str, dict[str, float]] = {}
    for a in names:
        va = profiles[a]
        na = float(np.linalg.norm(va))
        matrix[a] = {}
        for b in names:
            vb = profiles[b]
            nb = float(np.linalg.norm(vb))
            if na == 0.0 or nb == 0.0:
                sim = 0.0
            else:
                sim = float(np.dot(va, vb) / (na * nb))
            matrix[a][b] = round(sim, 4)
    return matrix
