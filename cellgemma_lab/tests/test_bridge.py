"""Tests for the LiteRT Bridge components (Voice/Reachy Mini bridge & Agent tool compactor)."""

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient


def _load_module(rel_path: str, name: str):
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(name, root / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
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
