"""Tests for CellGemma prompt formatting, preprocessing, parsing, and ExpressionDecoder."""

import numpy as np
import pytest

from cellgemma_lab.config import PREAMBLE
from cellgemma_lab.decoder import (
    NumpyExpressionDecoder,
    build_perturbation_text,
    build_prompt,
    format_gemma4_turn,
    parse_genes,
    preprocess_raw_counts,
    reconstruct_expression,
    top_genes,
)


def test_gemma4_turn_format_exact():
    wrapped = format_gemma4_turn("HELLO")
    assert wrapped == "<bos><|turn>user\nHELLO<turn|>\n<|turn>model\n"


def test_preprocess_raw_counts_pseudobulk_and_log1p():
    # Two cells x 3 genes
    raw = np.array([[10.0, 0.0, 90.0], [10.0, 0.0, 90.0]])
    expr = preprocess_raw_counts(raw, target_sum=1000.0)
    assert expr.shape == (3,)
    # Gene 0 is 10% -> 100 -> log1p(100)
    assert np.isclose(expr[0], np.log1p(100.0), atol=1e-5)
    assert expr[1] == 0.0
    assert np.isclose(expr[2], np.log1p(900.0), atol=1e-5)


def test_top_genes_filters_zeros_and_sorts_desc():
    genes = ["AAA", "BBB", "CCC", "DDD"]
    vals = np.array([0.0, 3.2, 1.1, 5.4], dtype=np.float32)
    assert top_genes(vals, genes, k=10) == "DDD BBB CCC"
    assert top_genes(vals, genes, k=2) == "DDD BBB"


def test_build_perturbation_text_formats():
    drug = build_perturbation_text(
        perturbation_type="small_molecule",
        drug_name="Panobinostat",
        drug_smiles="CCC",
        concentration="0.5 uM",
    )
    assert drug == "Drug name: Panobinostat\nDrug SMILES: CCC\nConcentration: 0.5 uM"

    crispr = build_perturbation_text(
        perturbation_type="crispr",
        gene_symbols=["myc", "tp53"],
        kg_lookup=lambda g: f"{g} knowledge sentence.",
    )
    assert crispr == "Gene knockdown: MYC knowledge sentence.\nGene knockdown: TP53 knowledge sentence."

    cyto = build_perturbation_text(
        perturbation_type="cytokine",
        gene_symbols=["IFNG"],
        kg_lookup=lambda g: "interferon gamma.",
    )
    assert cyto == "IFNG interferon gamma."


def test_build_prompt_exact_sections():
    genes = ["MYC", "TP53", "CDKN1A"]
    ctrl = np.array([2.0, 1.0, 0.5], dtype=np.float32)
    base = np.array([1.8, 1.2, 0.9], dtype=np.float32)
    prompt = build_prompt("Drug name: Test", genes, ctrl, base)
    assert prompt.startswith(PREAMBLE)
    assert "Source: MYC TP53 CDKN1A" in prompt
    assert "Mean Global prediction: MYC TP53 CDKN1A" in prompt
    assert prompt.endswith("Target: ")


def test_parse_genes_preserves_order_and_deduplicates():
    g2i = {"CDKN1A": 0, "MYC": 1, "TP53": 2}
    up, down = parse_genes("+CDKN1A -MYC +UNKNOWN +cdkn1a -TP53 -MYC", g2i)
    assert up == ["CDKN1A"]
    assert down == ["MYC", "TP53"]


def test_numpy_expression_decoder_non_negativity_and_safetensors_math():
    # Build synthetic deterministic state_dict matching PyTorch ExpressionDecoder keys
    input_dim = 12
    h1 = 4
    state = {
        "mlp.0.running_mean": np.zeros(input_dim + 1, dtype=np.float32),
        "mlp.0.running_var": np.ones(input_dim + 1, dtype=np.float32),
        "mlp.0.weight": np.ones(input_dim + 1, dtype=np.float32),
        "mlp.0.bias": np.zeros(input_dim + 1, dtype=np.float32),
        "mlp.1.weight": np.full((h1, input_dim + 1), 0.1, dtype=np.float32),
        "mlp.1.bias": np.zeros(h1, dtype=np.float32),
        "mlp.3.weight": np.full((1, h1), -10.0, dtype=np.float32),  # force strongly negative raw output
        "mlp.3.bias": np.array([-5.0], dtype=np.float32),
    }
    dec = NumpyExpressionDecoder(input_dim=input_dim, hidden_dims=[h1], state_dict=state)
    genes = ["MYC", "TP53", "CDKN1A"]
    ctrl = np.array([1.5, 0.2, 0.0], dtype=np.float32)
    base = np.array([1.4, 0.2, 0.0], dtype=np.float32)

    pred_expr, pred_lfc, up, down = reconstruct_expression(
        "+CDKN1A -MYC -TP53", genes, ctrl, base, dec
    )
    assert up == ["CDKN1A"]
    assert down == ["MYC", "TP53"]
    # Even under huge negative MLP output, predicted expression must NEVER be negative!
    assert np.all(pred_expr >= 0.0)
    assert pred_lfc.shape == (3,)


def test_invalid_perturbation_type_raises():
    with pytest.raises(ValueError):
        build_perturbation_text(perturbation_type="unknown_modality")
