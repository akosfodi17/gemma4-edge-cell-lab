"""Cross-platform hardware telemetry & optimal runtime advisor for Gemma 4 + CellGemma."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from cellgemma_lab.config import (
    EMBEDDING_GEMMA2_270M_REPO,
    EMBEDDING_GEMMA2_440M_REPO,
    EMBEDDING_GEMMA2_740M_REPO,
    GEMMA4_E2B_LITERT_REPO,
    GEMMA4_E4B_LITERT_REPO,
    GGUF_COMMUNITY_REPO,
    MEDGEMMA2_E4B_LITERT_REPO,
    MEDGEMMA2_OLLAMA_26B,
    MEDGEMMA2_OLLAMA_E4B,
    MLX_4BIT_COMMUNITY_REPO,
    MLX_8BIT_COMMUNITY_REPO,
    MODEL_ID,
)

HardwareTier = Literal["tier_s_bf16", "tier_a_quant_gpu", "tier_b_cpu_gguf", "tier_c_minimal"]


@dataclass
class GpuInfo:
    vendor: str
    name: str
    vram_gb: float
    backend_hint: str  # cuda | metal | vulkan | dx12 | none


@dataclass
class HardwareProfile:
    os_name: str
    os_version: str
    arch: str
    cpu_cores: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    gpus: list[GpuInfo] = field(default_factory=list)
    apple_silicon: bool = False
    intel_npu_candidate: bool = False
    tools: dict[str, bool] = field(default_factory=dict)
    recommended_tier: HardwareTier = "tier_b_cpu_gguf"
    recommended_cellgemma_backend: str = "openai"
    recommended_cellgemma_model: str = GGUF_COMMUNITY_REPO
    recommended_gemma4_model: str = GEMMA4_E2B_LITERT_REPO
    recommended_gemma4_backend: str = "cpu"
    recommended_medgemma2_model: str = MEDGEMMA2_E4B_LITERT_REPO
    recommended_medgemma2_runtime: str = "litert-lm"
    recommended_medgemma2_command: str = "python litert_bridge/run_gemma4_cli.py run --model medgemma2-e4b"
    recommended_embedder: str = EMBEDDING_GEMMA2_440M_REPO
    notes_hu: list[str] = field(default_factory=list)
    notes_en: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _read_ram_gb() -> tuple[float, float]:
    """Read total & available RAM in GiB without requiring psutil."""
    system = platform.system()
    if system == "Linux" and Path("/proc/meminfo").exists():
        info: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                val = parts[1].strip().split()[0]
                if val.isdigit():
                    info[parts[0]] = int(val)
        total = info.get("MemTotal", 0) / (1024 * 1024)
        avail = info.get("MemAvailable", info.get("MemFree", 0)) / (1024 * 1024)
        return round(total, 2), round(avail, 2)

    if system == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
            total = int(out) / (1024**3)
            return round(total, 2), round(total * 0.7, 2)
        except Exception:
            pass

    if system == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(stat.ullTotalPhys / (1024**3), 2), round(stat.ullAvailPhys / (1024**3), 2)
        except Exception:
            pass

    return 0.0, 0.0


def _detect_nvidia_gpus() -> list[GpuInfo]:
    """Probe NVIDIA GPUs via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        )
        gpus: list[GpuInfo] = []
        for line in out.strip().splitlines():
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                vram_mb = float(parts[1])
                gpus.append(
                    GpuInfo(
                        vendor="NVIDIA",
                        name=parts[0],
                        vram_gb=round(vram_mb / 1024.0, 2),
                        backend_hint="cuda",
                    )
                )
        return gpus
    except Exception:
        return []


def _detect_apple_silicon(ram_total_gb: float) -> tuple[bool, list[GpuInfo]]:
    if platform.system() != "Darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
        return False, []
    chip = "Apple Silicon"
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3
        ).strip()
    except Exception:
        pass
    # Unified memory: ~75% usable by Metal/MLX safely
    return True, [
        GpuInfo(
            vendor="Apple",
            name=chip,
            vram_gb=round(ram_total_gb * 0.75, 2),
            backend_hint="metal",
        )
    ]


def _detect_intel_npu_candidate() -> bool:
    if platform.system() != "Windows":
        return False
    proc = platform.processor().lower()
    return any(tag in proc for tag in ("core ultra", "lunar lake", "panther lake", "meteor lake"))


def classify_hardware(
    os_name: str,
    arch: str,
    ram_total_gb: float,
    gpus: list[GpuInfo],
    apple_silicon: bool,
    intel_npu_candidate: bool,
) -> tuple[HardwareTier, str, str, str, str, str, list[str], list[str]]:
    """Pure decision engine mapping detected hardware to optimal Gemma 4 + CellGemma settings."""
    cuda_gpus = [g for g in gpus if g.backend_hint == "cuda"]
    max_cuda_vram = max((g.vram_gb for g in cuda_gpus), default=0.0)

    notes_hu: list[str] = []
    notes_en: list[str] = []

    # Tier S: 16+ GB CUDA VRAM OR 32+ GB Apple Silicon Unified Memory
    if max_cuda_vram >= 16.0:
        notes_hu.append(
            f"Csúcskategóriás NVIDIA GPU észlelve ({max_cuda_vram:.1f} GB VRAM): a CellGemma-E4B teljes BF16 pontossággal futtatható (Transformers vagy vLLM)."
        )
        notes_hu.append(
            "A Gemma 4 E4B LiteRT-LM (DX12/Vulkan GPU) és az EmbeddingGemma 2 (740M multimodális) is simán elfér mellette."
        )
        notes_en.append(
            f"High-VRAM NVIDIA GPU detected ({max_cuda_vram:.1f} GB): run full BF16 CellGemma-E4B via Transformers or vLLM alongside Gemma 4 E4B LiteRT-LM."
        )
        return (
            "tier_s_bf16",
            "transformers",
            MODEL_ID,
            GEMMA4_E4B_LITERT_REPO,
            "gpu",
            EMBEDDING_GEMMA2_740M_REPO,
            notes_hu,
            notes_en,
        )

    if apple_silicon and ram_total_gb >= 32.0:
        notes_hu.append(
            f"Apple Silicon ({ram_total_gb:.0f} GB Unified Memory): a legjobb teljesítményt MLX 8-bit CellGemma + Metal Gemma 4 E4B LiteRT-LM kombináció adja."
        )
        notes_en.append(
            f"Apple Silicon ({ram_total_gb:.0f} GB Unified Memory): optimal setup is MLX 8-bit CellGemma + Metal Gemma 4 E4B LiteRT-LM."
        )
        return (
            "tier_s_bf16",
            "mlx",
            MLX_8BIT_COMMUNITY_REPO,
            GEMMA4_E4B_LITERT_REPO,
            "gpu",
            EMBEDDING_GEMMA2_740M_REPO,
            notes_hu,
            notes_en,
        )

    # Tier A: 8–15.9 GB CUDA VRAM OR 16–31 GB Apple Silicon
    if max_cuda_vram >= 7.5:
        notes_hu.append(
            f"Közép/felső NVIDIA GPU ({max_cuda_vram:.1f} GB VRAM): a CellGemma-E4B 4-bit NF4 (bitsandbytes) kvantálással ~5.5 GB VRAM-ból fut."
        )
        notes_hu.append(
            "A Gemma 4 E2B (vagy E4B) LiteRT-LM GPU gyorsítással, plusz EmbeddingGemma 2 440M (szöveg+kép) ajánlott."
        )
        notes_en.append(
            f"Mid-VRAM NVIDIA GPU ({max_cuda_vram:.1f} GB): use 4-bit NF4 bitsandbytes CellGemma (~5.5 GB VRAM) with Gemma 4 E2B/E4B LiteRT-LM."
        )
        return (
            "tier_a_quant_gpu",
            "transformers-4bit",
            MODEL_ID,
            GEMMA4_E2B_LITERT_REPO,
            "gpu",
            EMBEDDING_GEMMA2_440M_REPO,
            notes_hu,
            notes_en,
        )

    if apple_silicon and ram_total_gb >= 16.0:
        notes_hu.append(
            f"Apple Silicon ({ram_total_gb:.0f} GB RAM): MLX 4-bit CellGemma (~4.8 GB) + Gemma 4 E2B/E4B Metal LiteRT-LM."
        )
        notes_en.append(
            f"Apple Silicon ({ram_total_gb:.0f} GB RAM): run MLX 4-bit CellGemma (~4.8 GB) + Gemma 4 E2B/E4B on Metal."
        )
        return (
            "tier_a_quant_gpu",
            "mlx",
            MLX_4BIT_COMMUNITY_REPO,
            GEMMA4_E2B_LITERT_REPO,
            "gpu",
            EMBEDDING_GEMMA2_440M_REPO,
            notes_hu,
            notes_en,
        )

    # Tier B: CPU-only / iGPU / Intel NPU with >= 14 GB system RAM
    if ram_total_gb >= 14.0:
        gemma_backend = "npu" if intel_npu_candidate else ("gpu" if os_name == "Windows" else "cpu")
        notes_hu.append(
            f"Nincs ≥8 GB dedikált GPU, de van {ram_total_gb:.1f} GB RAM: a CellGemma-E4B GGUF (Q4_K_M) verziója llama.cpp szerveren futtatható kényelmesen."
        )
        if intel_npu_candidate:
            notes_hu.append(
                "Intel Core Ultra / NPU jelölt észlelve: Windows alatt a Gemma 4 LiteRT-LM akár NPU-n (OpenVINO) vagy DX12 GPU-n is futhat."
            )
        notes_en.append(
            f"No >=8 GB dedicated GPU ({ram_total_gb:.1f} GB RAM): run CellGemma-E4B GGUF via llama-server/Docker Model Runner + Gemma 4 E2B LiteRT-LM."
        )
        return (
            "tier_b_cpu_gguf",
            "openai",
            GGUF_COMMUNITY_REPO,
            GEMMA4_E2B_LITERT_REPO,
            gemma_backend,
            EMBEDDING_GEMMA2_440M_REPO,
            notes_hu,
            notes_en,
        )

    # Tier C: Minimal RAM (<14 GB, e.g., cloud dev VM or thin laptop)
    notes_hu.append(
        f"Korlátozott memória ({ram_total_gb:.1f} GB RAM, dedikált GPU nélkül): fejlesztéshez/teszteléshez a Mock/Demo mód (valódi Stage-2 ExpressionDecoderrel) + Gemma 4 E2B (CPU) ajánlott."
    )
    notes_en.append(
        f"Constrained environment ({ram_total_gb:.1f} GB RAM, no dedicated GPU): use Mock Stage-1 with real Stage-2 ExpressionDecoder for development, or external GGUF/vLLM endpoint."
    )
    return (
        "tier_c_minimal",
        "mock",
        GGUF_COMMUNITY_REPO,
        GEMMA4_E2B_LITERT_REPO,
        "cpu",
        EMBEDDING_GEMMA2_270M_REPO,
        notes_hu,
        notes_en,
    )


def recommend_medgemma2(
    os_name: str,
    ram_total_gb: float,
    gpus: list[GpuInfo],
    apple_silicon: bool,
    has_ollama: bool = False,
    has_litert_lm: bool = False,
) -> tuple[str, str, str]:
    """Select the most memory/speed-efficient MedGemma 2 variant and runtime for this hardware."""
    cuda_gpus = [g for g in gpus if g.backend_hint == "cuda"]
    max_cuda_vram = max((g.vram_gb for g in cuda_gpus), default=0.0)

    # 24+ GB NVIDIA GPU or 32+ GB Apple Silicon: 26B MoE fits cleanly via Ollama (~18-19 GB)
    # while E4B LiteRT-LM (~4-5 GB) is ideal for concurrent edge/mobile workflows.
    if max_cuda_vram >= 24.0 or (apple_silicon and ram_total_gb >= 32.0):
        return (
            MEDGEMMA2_OLLAMA_26B,
            "ollama (26B MoE) + litert-lm (E4B GPU)",
            "python litert_bridge/run_gemma4_cli.py run --model medgemma2-26b",
        )

    # 8-23 GB NVIDIA GPU or 16-31 GB Apple Silicon: E4B LiteRT-LM (~4-5 GB) on GPU is the most
    # efficient runtime and leaves room to run CellGemma-E4B simultaneously.
    if max_cuda_vram >= 7.5 or (apple_silicon and ram_total_gb >= 16.0):
        if has_ollama and not has_litert_lm:
            return (
                MEDGEMMA2_OLLAMA_E4B,
                "ollama (E4B GPU)",
                "python litert_bridge/run_gemma4_cli.py run --model medgemma2-e4b --runtime ollama",
            )
        return (
            MEDGEMMA2_E4B_LITERT_REPO,
            "litert-lm (4/8-bit GPU)",
            "python litert_bridge/run_gemma4_cli.py run --model medgemma2-e4b --backend gpu",
        )

    # CPU / iGPU with >= 14 GB RAM: LiteRT-LM (~4-5 GB) or Ollama E4B (~6.6-7.5 GB)
    if ram_total_gb >= 14.0:
        if has_ollama and not has_litert_lm:
            return (
                MEDGEMMA2_OLLAMA_E4B,
                "ollama (E4B)",
                "python litert_bridge/run_gemma4_cli.py run --model medgemma2-e4b --runtime ollama",
            )
        backend = "gpu" if os_name == "Windows" else "cpu"
        return (
            MEDGEMMA2_E4B_LITERT_REPO,
            f"litert-lm (4/8-bit {backend})",
            f"python litert_bridge/run_gemma4_cli.py run --model medgemma2-e4b --backend {backend}",
        )

    # Low-memory device (<14 GB RAM): LiteRT-LM E4B on CPU (~4-5 GB) or free Colab T4
    return (
        MEDGEMMA2_E4B_LITERT_REPO,
        "litert-lm (4/8-bit CPU) / Colab T4",
        "python litert_bridge/run_gemma4_cli.py run --model medgemma2-e4b --backend cpu",
    )


def detect_hardware(disk_path: str = ".") -> HardwareProfile:
    """Inspect current machine hardware & installed developer tools."""
    os_name = platform.system()
    os_version = platform.release()
    arch = platform.machine()
    cpu_cores = os.cpu_count() or 1
    ram_total, ram_avail = _read_ram_gb()
    disk_free = round(shutil.disk_usage(disk_path).free / (1024**3), 2)

    apple_silicon, apple_gpus = _detect_apple_silicon(ram_total)
    nvidia_gpus = _detect_nvidia_gpus()
    gpus = nvidia_gpus + apple_gpus
    intel_npu = _detect_intel_npu_candidate()

    tools = {
        "python3": shutil.which("python3") is not None or shutil.which("python") is not None,
        "flutter": shutil.which("flutter") is not None,
        "dart": shutil.which("dart") is not None,
        "litert_lm_cli": shutil.which("litert-lm") is not None,
        "ollama": shutil.which("ollama") is not None,
        "docker": shutil.which("docker") is not None,
        "llama_server": shutil.which("llama-server") is not None,
        "vllm": shutil.which("vllm") is not None,
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "uv": shutil.which("uv") is not None,
    }

    (
        tier,
        cg_backend,
        cg_model,
        g4_model,
        g4_backend,
        embedder,
        notes_hu,
        notes_en,
    ) = classify_hardware(os_name, arch, ram_total, gpus, apple_silicon, intel_npu)

    mg2_model, mg2_runtime, mg2_cmd = recommend_medgemma2(
        os_name=os_name,
        ram_total_gb=ram_total,
        gpus=gpus,
        apple_silicon=apple_silicon,
        has_ollama=tools["ollama"],
        has_litert_lm=tools["litert_lm_cli"],
    )

    return HardwareProfile(
        os_name=os_name,
        os_version=os_version,
        arch=arch,
        cpu_cores=cpu_cores,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        disk_free_gb=disk_free,
        gpus=gpus,
        apple_silicon=apple_silicon,
        intel_npu_candidate=intel_npu,
        tools=tools,
        recommended_tier=tier,
        recommended_cellgemma_backend=cg_backend,
        recommended_cellgemma_model=cg_model,
        recommended_gemma4_model=g4_model,
        recommended_gemma4_backend=g4_backend,
        recommended_medgemma2_model=mg2_model,
        recommended_medgemma2_runtime=mg2_runtime,
        recommended_medgemma2_command=mg2_cmd,
        recommended_embedder=embedder,
        notes_hu=notes_hu,
        notes_en=notes_en,
    )
