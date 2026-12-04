"""Tests for hardware tier classification across NVIDIA, Apple Silicon, CPU, and minimal devices."""

from cellgemma_lab.hardware import GpuInfo, classify_hardware, detect_hardware, recommend_medgemma2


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


def test_recommend_medgemma2_tiers():
    m26, rt26, _ = recommend_medgemma2(
        os_name="Windows",
        ram_total_gb=32.0,
        gpus=[GpuInfo("NVIDIA", "RTX 4090", 24.0, "cuda")],
        apple_silicon=False,
    )
    assert m26 == "medgemma2:26b"
    assert "26B" in rt26

    m4, rt4, cmd4 = recommend_medgemma2(
        os_name="Windows",
        ram_total_gb=16.0,
        gpus=[GpuInfo("NVIDIA", "RTX 4070", 12.0, "cuda")],
        apple_silicon=False,
        has_litert_lm=True,
    )
    assert "medgemma-2-e4b-it-litert-lm" in m4
    assert "litert-lm" in rt4
    assert "--backend gpu" in cmd4

    m_ol, rt_ol, _ = recommend_medgemma2(
        os_name="Linux",
        ram_total_gb=16.0,
        gpus=[],
        apple_silicon=False,
        has_ollama=True,
        has_litert_lm=False,
    )
    assert m_ol == "medgemma2"
    assert "ollama" in rt_ol


def test_detect_hardware_smoke():
    profile = detect_hardware()
    assert profile.cpu_cores >= 1
    assert profile.disk_free_gb >= 0.0
    assert profile.recommended_medgemma2_model
    assert profile.recommended_medgemma2_command
    assert profile.recommended_tier in (
        "tier_s_bf16",
        "tier_a_quant_gpu",
        "tier_b_cpu_gguf",
        "tier_c_minimal",
    )
