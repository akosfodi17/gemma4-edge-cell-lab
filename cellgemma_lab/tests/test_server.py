"""API integration tests for CellGemma FastAPI server (isolated offline asset store + mock Stage 1)."""

import numpy as np
from fastapi.testclient import TestClient

from cellgemma_lab.backends import MockDemoBackend
from cellgemma_lab.config import DATASET_CATALOG, RuntimeConfig
from cellgemma_lab.decoder import (
    OFFLINE_DEMO_GENES,
    OFFLINE_KG_SENTENCES,
    CellGemmaAssetStore,
    LoadedControlCell,
    NumpyExpressionDecoder,
)
from cellgemma_lab.pipeline import CellGemmaPipeline
from cellgemma_lab.server import create_app


class _OfflineTestAssetStore(CellGemmaAssetStore):
    """Avoids network calls during unit/CI tests while exercising full Stage-2 math."""

    def load_decoder(self, dataset: str):
        mean_deltas = {g: 0.02 for g in OFFLINE_DEMO_GENES}
        return NumpyExpressionDecoder.heuristic_fallback(), mean_deltas, "offline_demo"

    def load_control_cell(self, dataset: str, cell_idx: int = 0, **kwargs):
        genes = list(OFFLINE_DEMO_GENES)
        ctrl = np.linspace(0.5, 3.0, len(genes), dtype=np.float32)
        base = ctrl + 0.02
        return LoadedControlCell(
            dataset=dataset,
            cell_idx=cell_idx,
            genes=genes,
            ctrl_expr=ctrl,
            baseline=base,
            source="offline_demo",
        )

    def get_kg_sentence(self, gene_symbol: str):
        return OFFLINE_KG_SENTENCES.get(gene_symbol.upper())


def _make_client() -> TestClient:
    pipe = CellGemmaPipeline(
        config=RuntimeConfig(backend="mock"),
        backend=MockDemoBackend(),
        assets=_OfflineTestAssetStore(),
    )
    app = create_app(pipeline=pipe)
    return TestClient(app)


def test_health_datasets_hardware_and_tool_schemas():
    client = _make_client()

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["datasets_available"] == len(DATASET_CATALOG)

    r_ds = client.get("/datasets")
    assert r_ds.status_code == 200
    assert r_ds.json()["count"] == 13

    r_hw = client.get("/hardware")
    assert r_hw.status_code == 200
    assert "recommended_tier" in r_hw.json()

    r_tools = client.get("/agent/tool-schemas")
    assert r_tools.status_code == 200
    tool_names = {t["name"] for t in r_tools.json()["tools"]}
    assert {"predict_drug_perturbation", "predict_gene_knockdown", "lookup_gene_knowledge"} <= tool_names


def test_predict_drug_and_crispr_and_screen():
    client = _make_client()

    r_drug = client.post(
        "/predict",
        json={
            "dataset": "tahoe",
            "perturbation_type": "small_molecule",
            "drug_name": "Panobinostat",
            "drug_smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
            "concentration": "0.5 uM",
        },
    )
    assert r_drug.status_code == 200
    data = r_drug.json()
    assert data["dataset"] == "tahoe"
    assert "CDKN1A" in data["stage1"]["upregulated_genes"]
    assert "MYC" in data["stage1"]["downregulated_genes"]
    assert len(data["analysis"]["pathways"]) > 0

    r_ko = client.post(
        "/predict",
        json={
            "dataset": "k562",
            "perturbation_type": "crispr",
            "gene_symbols": ["MYC"],
        },
    )
    assert r_ko.status_code == 200
    assert "Gene knockdown:" in r_ko.json()["perturbation_text"]

    r_screen = client.post(
        "/screen",
        json={
            "dataset": "tahoe",
            "perturbations": [
                {"perturbation_type": "small_molecule", "drug_name": "Panobinostat", "concentration": "0.5 uM"},
                {"perturbation_type": "small_molecule", "drug_name": "Vorinostat", "concentration": "1.0 uM"},
            ],
        },
    )
    assert r_screen.status_code == 200
    scr = r_screen.json()
    assert scr["count"] == 2
    assert scr["cosine_similarity_matrix"]["Panobinostat"]["Vorinostat"] > 0.5
