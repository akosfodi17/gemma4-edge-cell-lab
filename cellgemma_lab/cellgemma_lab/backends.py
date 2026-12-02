"""Pluggable Stage-1 CellGemma inference backends across all hardware tiers."""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from cellgemma_lab.config import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    MODEL_ID,
    RuntimeConfig,
)
from cellgemma_lab.decoder import format_gemma4_turn
from cellgemma_lab.hardware import detect_hardware

logger = logging.getLogger(__name__)


@dataclass
class Stage1Result:
    raw_text: str
    backend_name: str
    model_id: str
    is_mock: bool = False


class CellGemmaBackend(ABC):
    name: str
    model_id: str
    is_mock: bool = False

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        genes_hint: list[str],
        perturbation_text: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> Stage1Result:
        """Generate ranked residual DEGs (+GENE / -GENE)."""


class TransformersBackend(CellGemmaBackend):
    """Official Hugging Face Transformers backend (BF16 or 4-bit NF4 bitsandbytes)."""

    def __init__(self, model_id: str = MODEL_ID, load_in_4bit: bool = False) -> None:
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.name = "transformers-4bit" if load_in_4bit else "transformers-bf16"
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading CellGemma via Transformers (%s, 4bit=%s)...", self.model_id, self.load_in_4bit)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        kwargs: dict = {"device_map": "auto"}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs).eval()

    def generate(
        self,
        prompt: str,
        *,
        genes_hint: list[str],
        perturbation_text: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> Stage1Result:
        import torch

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        formatted = format_gemma4_turn(prompt)
        inputs = self._tokenizer(
            formatted,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(self._model.device)

        eot_id = self._tokenizer.convert_tokens_to_ids("<turn|>")
        eos_ids = [self._tokenizer.eos_token_id]
        if isinstance(eot_id, int) and eot_id >= 0:
            eos_ids.append(eot_id)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0.0,
                temperature=max(temperature, 1e-5),
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=eos_ids,
            )
        decoded = self._tokenizer.decode(
            outputs[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()
        return Stage1Result(
            raw_text=decoded,
            backend_name=self.name,
            model_id=self.model_id,
            is_mock=False,
        )


class OpenAICompatBackend(CellGemmaBackend):
    """Connects to vLLM, SGLang, llama.cpp llama-server, or Docker Model Runner via /v1/completions.

    Uses the raw `/v1/completions` endpoint with exact Gemma 4 turn tokens so the server
    does NOT wrap or alter CellGemma's non-conversational prompt template.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000/v1",
        model_id: str = MODEL_ID,
        api_key: str = "local-cellgemma",
        timeout_seconds: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.name = f"openai-compat ({self.base_url})"

    def is_reachable(self) -> bool:
        try:
            r = httpx.get(f"{self.base_url}/models", timeout=2.0)
            return r.status_code < 500
        except Exception:
            return False

    def generate(
        self,
        prompt: str,
        *,
        genes_hint: list[str],
        perturbation_text: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> Stage1Result:
        formatted = format_gemma4_turn(prompt)
        payload = {
            "model": self.model_id,
            "prompt": formatted,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "stop": ["<turn|>", "<eos>"],
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(f"{self.base_url}/completions", json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        text = data["choices"][0]["text"].strip()
        return Stage1Result(
            raw_text=text,
            backend_name=self.name,
            model_id=self.model_id,
            is_mock=False,
        )


class MlxBackend(CellGemmaBackend):
    """Apple Silicon native MLX backend (e.g., pratikgx/cellgemma-e4b-MLX-4bit or 8bit)."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.name = "mlx-apple-silicon"
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from mlx_lm import load

        logger.info("Loading CellGemma via MLX (%s)...", self.model_id)
        self._model, self._tokenizer = load(self.model_id)

    def generate(
        self,
        prompt: str,
        *,
        genes_hint: list[str],
        perturbation_text: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> Stage1Result:
        from mlx_lm import generate as mlx_generate
        from mlx_lm.sample_utils import make_sampler

        self._ensure_loaded()
        formatted = format_gemma4_turn(prompt)
        sampler = make_sampler(temp=temperature)
        text = mlx_generate(
            self._model,
            self._tokenizer,
            prompt=formatted,
            max_tokens=max_new_tokens,
            sampler=sampler,
            verbose=False,
        )
        # Strip trailing turn delimiter if emitted
        text = text.split("<turn|>")[0].strip()
        return Stage1Result(
            raw_text=text,
            backend_name=self.name,
            model_id=self.model_id,
            is_mock=False,
        )


class MockDemoBackend(CellGemmaBackend):
    """Deterministic biologically-plausible Stage-1 mock for testing/CI/low-RAM demos.

    Produces properly formatted ranked `+GENE -GENE` tokens drawn strictly from the active
    dataset gene list, with biologically anchored responses for classic perturbations
    (HDAC inhibitors like Panobinostat/Vorinostat, MYC/TP53 knockdowns, IFNG/TNF cytokines)
    so Stage-2 ExpressionDecoder, pathway scoring, Flutter UI, and Gemma 4 tool loops
    work end-to-end even before downloading the 15.6 GB checkpoint.
    """

    name = "mock-demo"
    model_id = "mock://cellgemma-e4b-demo"
    is_mock = True

    _SIGNATURE_PRIORS: dict[str, tuple[list[str], list[str]]] = {
        "panobinostat": (
            ["CDKN1A", "HIST1H1C", "H2AC6", "GADD45A", "DDIT3", "ATF3", "BBC3", "PMAIP1", "HMOX1", "BCL2"],
            ["MYC", "CCND1", "CDK4", "MKI67", "TOP2A", "BIRC5", "AURKA", "PLK1", "E2F1", "EZH2"],
        ),
        "vorinostat": (
            ["CDKN1A", "HIST1H1C", "GADD45A", "ATF3", "DDIT3", "BBC3", "HMOX1"],
            ["MYC", "CCND1", "MKI67", "TOP2A", "BIRC5", "CDK2", "E2F1"],
        ),
        "myc": (
            ["CDKN1A", "GADD45A", "TP53", "MDM2", "BAX", "NFKBIA", "DUSP6"],
            ["MYC", "CDK4", "CCND1", "CCNE1", "MKI67", "TOP2A", "PCNA", "LDHA", "HK2", "RPLP0"],
        ),
        "tp53": (
            ["MYC", "CCND1", "CDK2", "MKI67", "TOP2A", "BIRC5", "AURKA"],
            ["TP53", "CDKN1A", "MDM2", "BAX", "BBC3", "PMAIP1", "GADD45A", "FAS"],
        ),
        "ifng": (
            ["STAT1", "IRF1", "ISG15", "MX1", "OAS1", "IFIT1", "IFIT3", "CXCL10", "HLA-A", "HLA-B", "B2M", "TAP1", "PSMB8", "CD274"],
            ["MYC", "CCND1", "MKI67", "CDK4", "VEGFA"],
        ),
        "tnf": (
            ["NFKBIA", "RELA", "IL6", "CCL2", "CXCL10", "JUN", "FOS", "ATF3", "SOD2", "FAS"],
            ["MYC", "CDK4", "CCND1", "RB1", "CDH1"],
        ),
    }

    def generate(
        self,
        prompt: str,
        *,
        genes_hint: list[str],
        perturbation_text: str,
        temperature: float = DEFAULT_TEMPERATURE,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> Stage1Result:
        gene_set = {g.upper() for g in genes_hint}
        lower_pert = perturbation_text.lower()

        up_genes: list[str] = []
        down_genes: list[str] = []

        for key, (prior_up, prior_down) in self._SIGNATURE_PRIORS.items():
            if key in lower_pert:
                up_genes.extend(g for g in prior_up if g in gene_set and g not in up_genes)
                down_genes.extend(g for g in prior_down if g in gene_set and g not in down_genes)

        # Deterministic hash-seeded fill so any unseen drug/gene produces realistic ranked DEGs
        digest = hashlib.sha256(perturbation_text.encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "little")
        ordered = list(genes_hint)
        if ordered:
            step = max(1, (seed % 7) + 3)
            pos = seed % len(ordered)
            used = set(up_genes) | set(down_genes)
            while len(up_genes) < min(18, len(ordered) // 3):
                cand = ordered[pos % len(ordered)].upper()
                if cand not in used:
                    up_genes.append(cand)
                    used.add(cand)
                pos += step
            while len(down_genes) < min(18, len(ordered) // 3):
                cand = ordered[pos % len(ordered)].upper()
                if cand not in used:
                    down_genes.append(cand)
                    used.add(cand)
                pos += step + 2

        interleaved: list[str] = []
        max_len = max(len(up_genes), len(down_genes))
        for i in range(max_len):
            if i < len(up_genes):
                interleaved.append(f"+{up_genes[i]}")
            if i < len(down_genes):
                interleaved.append(f"-{down_genes[i]}")

        return Stage1Result(
            raw_text=" ".join(interleaved),
            backend_name=self.name,
            model_id=self.model_id,
            is_mock=True,
        )


def resolve_backend(config: RuntimeConfig) -> CellGemmaBackend:
    """Resolve the best available Stage-1 backend according to config and local hardware."""
    mode = config.backend.lower().strip()

    if mode == "mock":
        return MockDemoBackend()

    if mode == "openai":
        backend = OpenAICompatBackend(
            base_url=config.openai_base_url,
            model_id=config.model_id,
            api_key=config.openai_api_key,
        )
        if backend.is_reachable() or not config.allow_mock_fallback:
            return backend
        logger.warning("OpenAI-compatible server at %s unreachable; falling back to mock.", config.openai_base_url)
        return MockDemoBackend()

    if mode == "mlx":
        return MlxBackend(model_id=config.model_id)

    if mode in ("transformers", "transformers-bf16"):
        return TransformersBackend(model_id=config.model_id, load_in_4bit=False)

    if mode == "transformers-4bit":
        return TransformersBackend(model_id=config.model_id, load_in_4bit=True)

    # Auto mode:
    # 1) Prefer running local OpenAI-compatible server (vLLM / SGLang / llama-server / Docker Model Runner)
    oa = OpenAICompatBackend(
        base_url=config.openai_base_url,
        model_id=config.model_id,
        api_key=config.openai_api_key,
    )
    if oa.is_reachable():
        logger.info("Auto-detected live OpenAI-compatible backend at %s", config.openai_base_url)
        return oa

    # 2) Check hardware profile & installed ML stack
    hw = detect_hardware()
    if hw.recommended_cellgemma_backend == "mlx":
        try:
            import mlx_lm  # noqa: F401

            return MlxBackend(model_id=hw.recommended_cellgemma_model)
        except ImportError:
            pass

    if hw.recommended_cellgemma_backend in ("transformers", "transformers-4bit"):
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401

            use_4bit = hw.recommended_cellgemma_backend == "transformers-4bit"
            return TransformersBackend(model_id=config.model_id, load_in_4bit=use_4bit)
        except ImportError:
            pass

    if config.allow_mock_fallback:
        logger.info(
            "No live GPU/MLX/OpenAI CellGemma runtime active yet; running in MockDemo Stage-1 + real Stage-2 ExpressionDecoder mode."
        )
        return MockDemoBackend()

    raise RuntimeError(
        "No CellGemma inference backend available. Install torch+transformers, mlx-lm, "
        "start llama-server/vLLM, or set CELLGEMMA_BACKEND=mock."
    )
