"""Tests for hardware tier classification across NVIDIA, Apple Silicon, CPU, and minimal devices."""

from cellgemma_lab.hardware import GpuInfo, classify_hardware, detect_hardware


def test_classify_nvidia_24gb_tier_s():
    tier, cg_be, _, g4_model, g4_be, _, notes_hu, _ = classify_hardware(
        os_name="Windows",
        arch="AMD64",
        ram_total_gb=32.0,
        gpus=[GpuInfo("NVIDIA", "RTX 4090", 24.0, "cuda")],
        apple_silicon=False,
        intel_npu_candidate=False,
    )
    assert tier == "tier_s_bf16"
    assert cg_be == "transformers"
    assert "E4B" in g4_model
    assert g4_be == "gpu"
    assert len(notes_hu) >= 1


def test_classify_nvidia_12gb_tier_a():
    tier, cg_be, _, _, g4_be, _, _, _ = classify_hardware(
        os_name="Windows",
        arch="AMD64",
        ram_total_gb=32.0,
        gpus=[GpuInfo("NVIDIA", "RTX 4070", 12.0, "cuda")],
        apple_silicon=False,
        intel_npu_candidate=False,
    )
    assert tier == "tier_a_quant_gpu"
    assert cg_be == "transformers-4bit"
    assert g4_be == "gpu"


def test_classify_apple_silicon_36gb_tier_s_mlx():
    tier, cg_be, cg_model, _, g4_be, _, _, _ = classify_hardware(
        os_name="Darwin",
        arch="arm64",
        ram_total_gb=36.0,
        gpus=[GpuInfo("Apple", "Apple M4 Pro", 27.0, "metal")],
        apple_silicon=True,
        intel_npu_candidate=False,
    )
    assert tier == "tier_s_bf16"
    assert cg_be == "mlx"
    assert "MLX-8bit" in cg_model
    assert g4_be == "gpu"


def test_classify_cpu_32gb_tier_b():
    tier, cg_be, cg_model, _, g4_be, _, _, _ = classify_hardware(
        os_name="Windows",
        arch="AMD64",
        ram_total_gb=32.0,
        gpus=[],
        apple_silicon=False,
        intel_npu_candidate=True,
    )
    assert tier == "tier_b_cpu_gguf"
    assert cg_be == "openai"
    assert "GGUF" in cg_model
    assert g4_be == "npu"


def test_detect_hardware_smoke():
    profile = detect_hardware()
    assert profile.cpu_cores >= 1
    assert profile.disk_free_gb >= 0.0
    assert profile.recommended_tier in (
        "tier_s_bf16",
        "tier_a_quant_gpu",
        "tier_b_cpu_gguf",
        "tier_c_minimal",
    )
