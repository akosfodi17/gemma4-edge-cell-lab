# LiteRT-LM Bridge (Gemma 4 CLI, OpenAI API, CellGemma Agent & Reachy Mini Hook)

Ez a modul 3 önálló, Pythonból / terminálból futtatható rendszert ad a **Gemma 4 + LiteRT-LM** és a **CellGemma-E4B** összekapcsolásához:

1. **`run_gemma4_cli.py`** — Intelligens LiteRT-LM indító:
   - Interaktív **Gemma 4 E2B / E4B** futtatás (`litert-lm run`)
   - Lokális **OpenAI-kompatibilis HTTP szerver** (`litert-lm serve` a `http://127.0.0.1:8080/v1` címen) — azonnal használható VS Code / Cursor / Continue / Python / Flutter alkalmazásokból!
2. **`gemma4_cell_agent.py`** — **Gemma 4 ↔ CellGemma Ügynök**:
   - A CellGemma szándékosan *nem társalgási* (csak rangsorolt `+GÉN / -GÉN` listát ad).
   - A **Gemma 4** viszont kiválóan beszél magyarul/angolul és natívan támogatja a **tool calling**-ot!
   - Ez az ügynök összeköti a kettőt: a Gemma 4 automatikusan meghívja a lokális CellGemma szerver eszközeit (`predict_drug_perturbation`, `predict_gene_knockdown`, `predict_cytokine_response`, `lookup_gene_knowledge`), majd biológiailag értelmezi a kapott LFC-értékeket és útvonalakat.
3. **`voice_robotics_bridge.py`** — **Élő kommentár / TTS / Reachy Mini robot híd**:
   - Lokális HTTP + WebSocket bridge (`http://127.0.0.1:8787`), amely fogadja a Flutter Edge AI app **Live Commentator** képernyőjének vagy a Gemma 4 ügynöknek a szöveges kommentárjait, opcionálisan felolvassa lokális OS TTS-sel (Windows SAPI / macOS `say` / Linux `espeak-ng`), és továbbítja **Reachy Mini** (vagy tetszőleges robot / OSC / WebSocket kliens) felé!

## Gyors indítás

```bash
pip install -U litert-lm httpx fastapi uvicorn

# --- A) MedGemma 2 (leghatékonyabb helyi futtatás) ---
# 1a) LiteRT-LM E4B (~4-5 GB RAM, GPU/CPU, Vision+Audio; előtte `hf auth login` + HAI-DEF elfogadás):
python run_gemma4_cli.py serve --model medgemma2-e4b --backend gpu --port 8080
python gemma4_cell_agent.py --preset medgemma2 --ask "Vizsgáld meg a Panobinostat hatását Tahoe adathalmazon!"

# 1b) Ollama (HF token nélkül; 4B ~7 GB vagy 26B MoE ~19 GB):
ollama run medgemma2            # vagy: ollama run medgemma2:26b
python gemma4_cell_agent.py --preset medgemma2-ollama --ask "Elemezd a MYC CRISPR hatását K562 sejtben!"

# --- B) Gemma 4 E2B / E4B (Apache 2.0, nem kell HF token) ---
python run_gemma4_cli.py serve --model e2b --port 8080

# 2) Másik terminálban: CellGemma Lab szerver (8420-as port)
cellgemma-lab serve --port 8420

# 3) Gemma 4 <-> CellGemma kutatói ügynök indítása
python gemma4_cell_agent.py --ask "Vizsgáld meg a Panobinostat hatását Tahoe adathalmazon és magyarázd el magyarul!"

# 4) Opcionális: Élő kommentár + TTS + Reachy Mini híd indítása (8787-es port)
python voice_robotics_bridge.py --tts
```
