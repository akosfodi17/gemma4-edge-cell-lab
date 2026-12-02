"""Tests for bioinformatics analysis and multi-perturbation screening comparison."""

import numpy as np

from cellgemma_lab.analysis import compare_lfc_profiles, summarize_prediction


def test_summarize_prediction_rankings_and_pathways():
    genes = ["CDKN1A", "TP53", "MYC", "CDK4", "MKI67", "STAT1", "IRF1"]
    ctrl = np.array([1.0, 1.0, 3.0, 2.5, 2.0, 0.5, 0.5], dtype=np.float32)
    base = ctrl.copy()
    pred = np.array([2.5, 1.8, 1.0, 1.2, 0.8, 2.0, 1.9], dtype=np.float32)
    lfc = pred - ctrl

    summary = summarize_prediction(
        genes=genes,
        ctrl_expr=ctrl,
        baseline=base,
        predicted_expr=pred,
        predicted_lfc=lfc,
        stage1_up=["CDKN1A", "STAT1", "IRF1", "TP53"],
        stage1_down=["MYC", "CDK4", "MKI67"],
        top_n=5,
    )

    assert summary["stats"]["num_genes"] == 7
    assert summary["top_upregulated"][0]["gene"] in ("CDKN1A", "STAT1")
    assert summary["top_downregulated"][0]["gene"] == "MYC"
    pathway_map = {p["pathway"]: p for p in summary["pathways"]}
    assert pathway_map["Cell Cycle & Proliferation (G2M/E2F)"]["direction"] == "repressed"
    assert pathway_map["Interferon & Antigen Presentation (Immune)"]["direction"] == "activated"


def test_compare_lfc_profiles_cosine_similarity():
    v1 = np.array([1.0, 0.0, -1.0], dtype=np.float32)
    v2 = np.array([2.0, 0.0, -2.0], dtype=np.float32)
    v3 = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    sim = compare_lfc_profiles({"A": v1, "B": v2, "C": v3})
    assert sim["A"]["B"] == 1.0
    assert sim["A"]["C"] == -1.0
