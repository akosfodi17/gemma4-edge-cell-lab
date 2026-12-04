"""Tests for the LiteRT Bridge components (Voice/Reachy Mini bridge & Agent tool compactor)."""

import importlib.util
import sys
from pathlib import Path

from fastapi.testclient import TestClient


def _load_module(rel_path: str, name: str):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_voice_robotics_bridge_commentary_and_reachy_gestures():
    mod = _load_module("litert_bridge/voice_robotics_bridge.py", "voice_robotics_bridge")
    app = mod.create_bridge_app(enable_tts=False)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_post = client.post(
        "/commentary",
        json={"text": "Elképesztő megmozdulás!", "mood": "excited", "speak": False},
    )
    assert r_post.status_code == 200
    data = r_post.json()
    assert data["record"]["mood"] == "excited"
    assert data["record"]["reachy_mini_command"]["antennas_deg"] == [45, -45]


def test_gemma4_agent_compacts_large_cellgemma_payload():
    mod = _load_module("litert_bridge/gemma4_cell_agent.py", "gemma4_cell_agent")
    sample = {
        "dataset": "tahoe",
        "stage1": {"backend": "transformers-bf16", "is_mock": False},
        "analysis": {
            "stats": {"num_genes": 19720, "lfc_l2_norm": 4.2},
            "top_upregulated": [{"gene": f"G{i}", "predicted_lfc": 1.0} for i in range(20)],
            "top_downregulated": [{"gene": f"D{i}", "predicted_lfc": -1.0} for i in range(20)],
            "pathways": [{"pathway": f"P{i}", "direction": "activated", "mean_lfc": 0.5} for i in range(10)],
        },
    }
    compact = mod._compact_tool_result(sample)
    assert len(compact["top_up"]) == 6
    assert len(compact["top_down"]) == 6
    assert len(compact["pathways"]) == 5


def test_run_gemma4_cli_builds_medgemma2_litert_and_ollama_commands():
    mod = _load_module("litert_bridge/run_gemma4_cli.py", "run_gemma4_cli")

    # Auto mode prefers LiteRT-LM for MedGemma 2 E4B when available
    rt, argv = mod.build_launch_command(
        "run",
        "medgemma2-e4b",
        runtime="auto",
        backend="gpu",
        prompt="Summarize note",
        litert_bin="/usr/bin/litert-lm",
        ollama_bin="/usr/bin/ollama",
    )
    assert rt == "litert"
    assert "--from-huggingface-repo=litert-community/medgemma-2-e4b-it-litert-lm" in argv
    assert "medgemma-2-e4b-it.litertlm" in argv
    assert "--backend=gpu" in argv
    assert "--prompt=Summarize note" in argv

    # Auto mode falls back to Ollama when litert-lm is absent
    rt2, argv2 = mod.build_launch_command(
        "run",
        "medgemma2-e4b",
        runtime="auto",
        litert_bin="",
        ollama_bin="/usr/bin/ollama",
    )
    assert rt2 == "ollama"
    assert argv2 == ["/usr/bin/ollama", "run", "medgemma2"]

    # 26B MoE uses Ollama medgemma2:26b
    rt3, argv3 = mod.build_launch_command(
        "run",
        "medgemma2-26b",
        runtime="auto",
        litert_bin="/usr/bin/litert-lm",
        ollama_bin="/usr/bin/ollama",
    )
    assert rt3 == "ollama"
    assert argv3 == ["/usr/bin/ollama", "run", "medgemma2:26b"]


def test_medgemma2_agent_places_image_before_text_and_exposes_presets(tmp_path):
    mod = _load_module("litert_bridge/gemma4_cell_agent.py", "gemma4_cell_agent")
    assert "medgemma2" in mod.AGENT_PRESETS
    assert "medgemma2-ollama" in mod.AGENT_PRESETS
    assert "medgemma2-26b-ollama" in mod.AGENT_PRESETS

    img_file = tmp_path / "sample.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfakepng")
    parts = mod.build_user_content("Elemezd ezt a képet!", image_path=img_file)
    assert isinstance(parts, list)
    assert len(parts) == 2
    assert parts[0]["type"] == "image_url"
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert parts[1] == {"type": "text", "text": "Elemezd ezt a képet!"}
