"""Configuration, constants, and the official 13-dataset CellGemma decoder catalog."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Literal

# Official Hugging Face model IDs (all Apache 2.0 / public)
MODEL_ID = "google/cellgemma-e4b"
GGUF_COMMUNITY_REPO = "Omega-Factory/CellGemma-E4B-Turbo-GGUF"
MLX_4BIT_COMMUNITY_REPO = "pratikgx/cellgemma-e4b-MLX-4bit"
MLX_8BIT_COMMUNITY_REPO = "pratikgx/cellgemma-e4b-MLX-8bit"

# Official Gemma 4 LiteRT-LM repos (Apache 2.0, no HF token required)
GEMMA4_E2B_LITERT_REPO = "litert-community/gemma-4-E2B-it-litert-lm"
GEMMA4_E4B_LITERT_REPO = "litert-community/gemma-4-E4B-it-litert-lm"
EMBEDDING_GEMMA2_270M_REPO = "litert-community/embeddinggemma-2-text-270m-litert-lm"
EMBEDDING_GEMMA2_440M_REPO = "litert-community/embeddinggemma-2-text-vision-440m-litert-lm"
EMBEDDING_GEMMA2_740M_REPO = "litert-community/embeddinggemma-2-740m-litert-lm"

# Official MedGemma 2 models (HAI-DEF Terms of Use — built on Gemma 4)
MEDGEMMA2_E4B_REPO = "google/medgemma-2-E4B-it"
MEDGEMMA2_26B_REPO = "google/medgemma-2-26B-A4B-it"
MEDGEMMA2_E4B_LITERT_REPO = "litert-community/medgemma-2-e4b-it-litert-lm"
MEDGEMMA2_E4B_LITERT_FILE = "medgemma-2-e4b-it.litertlm"
MEDGEMMA2_OLLAMA_E4B = "medgemma2"
MEDGEMMA2_OLLAMA_26B = "medgemma2:26b"

# Exact word-for-word preamble required by CellGemma-E4B (Best Practice #2)
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# Official evaluation sampling parameters (Best Practice #1)
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_NEW_TOKENS = 8192
DEFAULT_TOP_K_GENES = 1000

PerturbationCategory = Literal["small_molecule", "crispr", "cytokine", "clinical"]


@dataclass(frozen=True)
class DatasetInfo:
    """Metadata for each pretrained ExpressionDecoder in google/cellgemma-e4b/decoders/."""

    id: str
    display_name: str
    category: PerturbationCategory
    assay_type: str
    cell_context: str
    description: str
    example_perturbation: str
    pearson_delta_unseen: float

    def to_dict(self) -> dict:
        return asdict(self)


# All 13 pretrained ExpressionDecoders shipped in google/cellgemma-e4b/decoders/
DATASET_CATALOG: dict[str, DatasetInfo] = {
    "tahoe": DatasetInfo(
        id="tahoe",
        display_name="Tahoe-100M (Cancer Drug Screen)",
        category="small_molecule",
        assay_type="Single-cell RNA-seq (combinatorial barcoding)",
        cell_context="Human cancer cell lines",
        description="High-throughput single-cell chemical perturbation screen across diverse small molecules and doses.",
        example_perturbation=(
            "Drug name: Panobinostat\n"
            "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
            "Concentration: 0.5 uM"
        ),
        pearson_delta_unseen=0.56,
    ),
    "sciplex": DatasetInfo(
        id="sciplex",
        display_name="SciPlex 3 (A549/K562/MCF7)",
        category="small_molecule",
        assay_type="Single-cell RNA-seq",
        cell_context="A549, K562, MCF7 cancer cell lines",
        description="Single-cell chemical screen with annotated mechanisms of action across multiple concentrations.",
        example_perturbation=(
            "Drug name: Vorinostat\n"
            "Drug SMILES: O=C(CCCCCCC(=O)Nc1ccccc1)NO\n"
            "Concentration: 1.0 uM"
        ),
        pearson_delta_unseen=0.28,
    ),
    "emeraldbay": DatasetInfo(
        id="emeraldbay",
        display_name="EmeraldBay (Targeted Pharmacology)",
        category="small_molecule",
        assay_type="Single-cell RNA-seq",
        cell_context="Cancer cell lines",
        description="Targeted small-molecule and combination oncology pharmacology screen.",
        example_perturbation=(
            "Drug name: Trametinib\n"
            "Drug SMILES: CC1=C2C(=C(N(C1=O)C)Nc3ccc(cc3F)I)C(=O)N(C(=O)N2c4cccc(c4)NC(=O)C)C5CC5\n"
            "Concentration: 0.1 uM"
        ),
        pearson_delta_unseen=0.25,
    ),
    "l1000": DatasetInfo(
        id="l1000",
        display_name="LINCS L1000 (Bulk Chemical Screen)",
        category="small_molecule",
        assay_type="Bulk L1000 transcriptomics",
        cell_context="Broad panel of human cancer cell lines",
        description="High-throughput bulk chemical perturbation profiles across thousands of small molecules.",
        example_perturbation=(
            "Drug name: Bortezomib\n"
            "Drug SMILES: CC(C)CC(NC(=O)C(Cc1ccccc1)NC(=O)c1cnccn1)B(O)O\n"
            "Concentration: 1.0 uM"
        ),
        pearson_delta_unseen=0.34,
    ),
    "k562": DatasetInfo(
        id="k562",
        display_name="Nadig/Replogle K562 (CRISPRi)",
        category="crispr",
        assay_type="Single-cell Perturb-seq (CRISPRi)",
        cell_context="K562 leukemia cells",
        description="Genome-scale CRISPR interference gene knockdown screen in K562 cells.",
        example_perturbation="Gene knockdown: MYC",
        pearson_delta_unseen=0.45,
    ),
    "hepg2": DatasetInfo(
        id="hepg2",
        display_name="Nadig/Replogle HepG2 (CRISPRi)",
        category="crispr",
        assay_type="Single-cell Perturb-seq (CRISPRi)",
        cell_context="HepG2 hepatocellular carcinoma cells",
        description="CRISPRi genetic knockdown screen in HepG2 liver cancer cells.",
        example_perturbation="Gene knockdown: TP53",
        pearson_delta_unseen=0.57,
    ),
    "jurkat": DatasetInfo(
        id="jurkat",
        display_name="Nadig/Replogle Jurkat (CRISPRi)",
        category="crispr",
        assay_type="Single-cell Perturb-seq (CRISPRi)",
        cell_context="Jurkat T-cell leukemia cells",
        description="CRISPRi genetic knockdown screen in Jurkat T cells.",
        example_perturbation="Gene knockdown: STAT3",
        pearson_delta_unseen=0.45,
    ),
    "rpe1": DatasetInfo(
        id="rpe1",
        display_name="Nadig/Replogle RPE1 (CRISPRi)",
        category="crispr",
        assay_type="Single-cell Perturb-seq (CRISPRi)",
        cell_context="RPE1 retinal pigment epithelial cells",
        description="Essential & non-essential CRISPRi knockdown screen in near-diploid RPE1 cells.",
        example_perturbation="Gene knockdown: CDK4",
        pearson_delta_unseen=0.61,
    ),
    "norman": DatasetInfo(
        id="norman",
        display_name="Norman Combinatorial CRISPRa",
        category="crispr",
        assay_type="Single-cell Perturb-seq (CRISPRa)",
        cell_context="K562 cells (single & pairwise)",
        description="Single and combinatorial dual-gene CRISPR activation perturbations.",
        example_perturbation="Gene knockdown: CEBPE",
        pearson_delta_unseen=0.55,
    ),
    "vcc": DatasetInfo(
        id="vcc",
        display_name="Virtual Cell Challenge (hESC)",
        category="crispr",
        assay_type="Single-cell CRISPR knockdown",
        cell_context="Human embryonic stem cells (hESC)",
        description="Single-cell genetic knockdown benchmark in human embryonic stem cells.",
        example_perturbation="Gene knockdown: POU5F1",
        pearson_delta_unseen=0.16,
    ),
    "parse": DatasetInfo(
        id="parse",
        display_name="Parse 10M PBMC (Cytokines)",
        category="cytokine",
        assay_type="Combinatorial single-cell RNA-seq",
        cell_context="Primary human PBMCs (multi-donor)",
        description="Immune cell responses to diverse cytokine stimulations across donors.",
        example_perturbation="IFNG",
        pearson_delta_unseen=0.16,
    ),
    "dong": DatasetInfo(
        id="dong",
        display_name="Dong PBMC (Cytokine Combinations)",
        category="cytokine",
        assay_type="Single-cell RNA-seq",
        cell_context="Human PBMC subpopulations",
        description="Single and combinatorial immune cytokine stimulation responses.",
        example_perturbation="TNF",
        pearson_delta_unseen=0.47,
    ),
    "tisch": DatasetInfo(
        id="tisch",
        display_name="TISCH2 Clinical Cohorts",
        category="clinical",
        assay_type="Patient single-cell tumor microenvironment",
        cell_context="Clinical oncology cohorts",
        description="Patient tumor microenvironment responses to clinical therapies (e.g., checkpoint blockade).",
        example_perturbation="Anti-PD-1 immunotherapy",
        pearson_delta_unseen=0.28,
    ),
}


@dataclass
class RuntimeConfig:
    """Resolved runtime configuration for CellGemma Lab."""

    backend: str = "auto"  # auto | transformers | transformers-4bit | openai | mlx | mock
    model_id: str = MODEL_ID
    openai_base_url: str = "http://127.0.0.1:8000/v1"
    openai_api_key: str = "local-cellgemma"
    host: str = "127.0.0.1"
    port: int = 8420
    allow_mock_fallback: bool = True
    temperature: float = DEFAULT_TEMPERATURE
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    cache_dir: str | None = None

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        return cls(
            backend=os.getenv("CELLGEMMA_BACKEND", "auto"),
            model_id=os.getenv("CELLGEMMA_MODEL_ID", MODEL_ID),
            openai_base_url=os.getenv("CELLGEMMA_OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
            openai_api_key=os.getenv("CELLGEMMA_OPENAI_API_KEY", "local-cellgemma"),
            host=os.getenv("CELLGEMMA_HOST", "127.0.0.1"),
            port=int(os.getenv("CELLGEMMA_PORT", "8420")),
            allow_mock_fallback=os.getenv("CELLGEMMA_ALLOW_MOCK", "1").lower() not in ("0", "false", "no"),
            temperature=float(os.getenv("CELLGEMMA_TEMPERATURE", str(DEFAULT_TEMPERATURE))),
            max_new_tokens=int(os.getenv("CELLGEMMA_MAX_NEW_TOKENS", str(DEFAULT_MAX_NEW_TOKENS))),
            cache_dir=os.getenv("CELLGEMMA_CACHE_DIR") or None,
        )
