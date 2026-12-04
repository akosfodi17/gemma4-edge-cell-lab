# 🚀 Gemma 4 Edge & CellGemma Local Lab

Teljes értékű, lokálisan (100%-ban a saját gépeden) futtatható AI platform, amely egyesíti:

1. **Gemma 4 + LiteRT-LM (`flutter_edge_ai_litertlm`)** — cross-platform Flutter Desktop/Mobil/Web alkalmazás natív `dart:ffi` GPU/CPU/NPU gyorsítással:
   - Multimodális chat (**szöveg + kép + WAV hang**) és **Thinking Mode**
   - **Natív Tool Calling** (Gemma 4 ↔ CellGemma összekapcsolás + rendszereszközök)
   - **Okos Fotórendező** tool callinggal + **EmbeddingGemma 2 Vision** szemantikus képkeresés
   - **Élő Kép / Játék Kommentátor** + **Voice/TTS & Reachy Mini 🤖** robot/overlay híd
2. **CellGemma-E4B (`google/cellgemma-e4b`)** — Google DeepMind kétlépcsős egysejtű biológiai perturbáció-előrejelző labor:
   - Mind a **13 hivatalos előtanított `ExpressionDecoder`** (`tahoe`, `sciplex`, `emeraldbay`, `l1000`, `k562`, `hepg2`, `jurkat`, `rpe1`, `norman`, `vcc`, `parse`, `dong`, `tisch`)
   - **Tiszta NumPy + Safetensors Stage 2 Decoder** (PyTorch nélkül is bitpontosan futtatja a Google `decoders/*/model.safetensors` fájlokat!)
   - Adaptív Stage 1 motorok: **NVIDIA CUDA BF16**, **CUDA 4-bit NF4 (bitsandbytes)**, **Apple Silicon MLX 4/8-bit**, **OpenAI-kompatibilis szerver (vLLM / SGLang / llama.cpp GGUF / Docker Model Runner)**, és azonnali **Demo/Mock mód**
   - FastAPI REST API + beépített sötét webes labor felület (`http://127.0.0.1:8420`)
3. **LiteRT-LM CLI & Ügynök Híd (`litert_bridge/`)** — Gemma 4 terminálból, OpenAI-kompatibilis lokális szerverként (`:8080`), önálló Python kutatói ügynökként, valamint TTS/Reachy Mini hídként (`:8787`).

---

## 📁 Projekt felépítése

| Mappa / Fájl | Tartalom |
|---|---|
| `flutter_edge_lab/` | Cross-platform Flutter app (`flutter_edge_ai` + `flutter_edge_ai_litertlm`, 5 munkafelület) |
| `cellgemma_lab/` | Python csomag, FastAPI szerver, beépített webes labor, CLI és pytest tesztek |
| `litert_bridge/` | `litert-lm` CLI/OpenAI szerver indító, Gemma 4 ↔ CellGemma ügynök, Voice/Reachy Mini híd |
| `scripts/` | `hardware_advisor.py`, `setup_windows.ps1`, `setup_unix.sh` |
| `docs/` | `HARDWARE_AND_OPTIMIZATION_GUIDE.md` és `ARCHITECTURE.md` |
| `docker-compose.yml` | Opcionális NVIDIA GPU vLLM + CellGemma Lab Docker stack |

---

## 🧭 Lépésről lépésre indulás a saját gépeden

### 1. lépés — Klónozás és hardver-felmérés
```bash
git clone https://github.com/akosfodi17/gemma4-edge-cell-lab.git
cd gemma4-edge-cell-lab
python scripts/hardware_advisor.py
```
A script megvizsgálja a gépedet (OS, RAM, NVIDIA VRAM / Apple Silicon / Intel NPU) és megmondja az ideális futtatási profilt. Részletes magyarázat és optimalizálási tippek: [`docs/HARDWARE_AND_OPTIMIZATION_GUIDE.md`](docs/HARDWARE_AND_OPTIMIZATION_GUIDE.md).

### 2. lépés — Automatikus telepítés

**Windows (PowerShell):**
```powershell
.\scripts\setup_windows.ps1
```

**macOS (Apple Silicon) / Linux:**
```bash
chmod +x scripts/setup_unix.sh
./scripts/setup_unix.sh
```

> **Előfeltételek a saját gépeden:**
> - **Python 3.10+** (Windows: telepítőben pipáld be az *Add to PATH*-t)
> - **Flutter SDK ≥ 3.44** (Desktop buildhez Windows: Visual Studio Desktop C++ workload; macOS: Xcode 16+ / macOS 14+; Linux: `clang cmake ninja-build libgtk-3-dev lld vulkan-tools`)

### 3. lépés — CellGemma Labor szerver elindítása (1. terminál)

```bash
# Windows:
cellgemma_lab\.venv\Scripts\cellgemma-lab doctor
cellgemma_lab\.venv\Scripts\cellgemma-lab serve --port 8420

# macOS / Linux:
cellgemma_lab/.venv/bin/cellgemma-lab doctor
cellgemma_lab/.venv/bin/cellgemma-lab serve --port 8420
```

Nyisd meg a böngészőben: **`http://127.0.0.1:8420`** (beépített CellGemma tudományos labor UI + Swagger API doksi a `/docs` címen).

#### Valódi CellGemma-E4B súlyok futtatása hardver szerint:
- **16+ GB NVIDIA GPU (BF16):** `CELLGEMMA_BACKEND=transformers cellgemma-lab serve` *(vagy `docker compose --profile gpu up -d` vLLM-mel!)*
- **8–12 GB NVIDIA GPU (4-bit NF4, ~5.5 GB VRAM):** `CELLGEMMA_BACKEND=transformers-4bit cellgemma-lab serve`
- **Apple Silicon Mac (MLX):** `CELLGEMMA_BACKEND=mlx CELLGEMMA_MODEL_ID=pratikgx/cellgemma-e4b-MLX-4bit cellgemma-lab serve`
- **CPU / kevés VRAM (GGUF):**
  ```bash
  # Indíts llama-servert (vagy Docker Model Runnert: docker model run hf.co/google/cellgemma-e4b)
  llama-server -hf Omega-Factory/CellGemma-E4B-Turbo-GGUF --port 8000
  # Majd a cellgemma-lab automatikusan felismeri az 127.0.0.1:8000/v1 címen!
  CELLGEMMA_BACKEND=openai cellgemma-lab serve
  ```

### 4. lépés — (Opcionális) Voice / TTS & Reachy Mini Híd (2. terminál)
```bash
# Windows:
cellgemma_lab\.venv\Scripts\python litert_bridge\voice_robotics_bridge.py --tts --port 8787
# macOS / Linux:
cellgemma_lab/.venv/bin/python litert_bridge/voice_robotics_bridge.py --tts --port 8787
```

### 5. lépés — Flutter Edge AI alkalmazás indítása (3. terminál)
```bash
cd flutter_edge_lab
flutter run -d windows   # vagy: -d macos / -d linux / -d android / -d ios / -d chrome
```
Az alkalmazás megnyitása után:
1. A **Modell Központ** fülön kattints a **Gemma 4 E2B** (vagy **E4B**) *Telepítés* gombjára (nyilvános Apache 2.0, **nem kell Hugging Face token!**), majd a **Gemma 4 betöltése memóriába** gombra.
2. Opcionálisan telepítsd az **EmbeddingGemma 2 Text + Vision (440M)** modellt a szemantikus fotókereséshez.
3. Próbáld ki mind az 5 munkafelületet:
   - **Gemma 4 Ügynök:** Multimodális chat + Thinking Mode + élő CellGemma tool calling!
   - **Fotórendező:** Válassz ki fotókat → Gemma 4 tool callinggal albumokba sorolja + EmbeddingGemma 2 keresővel rákereshetsz!
   - **Élő Kommentár:** Képkockák / játék screenshotok élő narrálása + TTS / Reachy Mini gesztusok!
   - **CellGemma Labor:** Gyógyszer / CRISPR / Citokin szimuláció → egy kattintással *"Magyarázd el helyi Gemma 4-gyel!"*.

---

## 💻 Terminál / OpenAI API használat (Flutter nélkül is)

```bash
# MedGemma 2 E4B (automatikusan a leghatékonyabb helyi motort választja: LiteRT-LM ~4-5 GB vagy Ollama):
python litert_bridge/run_gemma4_cli.py run --model medgemma2-e4b --backend gpu

# MedGemma 2 26B MoE (24+ GB VRAM vagy 32+ GB RAM / Apple Silicon esetén Ollama-val):
python litert_bridge/run_gemma4_cli.py run --model medgemma2-26b

# MedGemma 2 E4B OpenAI-kompatibilis lokális szerver (8080-as port):
python litert_bridge/run_gemma4_cli.py serve --model medgemma2-e4b --port 8080

# MedGemma 2 <-> CellGemma biomedikai kutatói ügynök (képpel vagy csak szöveggel):
python litert_bridge/gemma4_cell_agent.py --preset medgemma2 --ask "Elemezd a Panobinostat hatását Tahoe adathalmazon!"
# Ollama futtatással (HF token nélkül, 4B vagy 26B MoE):
python litert_bridge/gemma4_cell_agent.py --preset medgemma2-ollama --ask "Mi történik K562 sejtben MYC CRISPR knockdown hatására?"
python litert_bridge/gemma4_cell_agent.py --preset medgemma2-26b-ollama --image sample.png --ask "Elemezd a képet kutatási célból!"

# Gemma 4 E2B interaktív chat / OpenAI szerver (Apache 2.0, nem kell HF token):
python litert_bridge/run_gemma4_cli.py run --model e2b
python litert_bridge/run_gemma4_cli.py serve --model e2b --port 8080
```

> **MedGemma 2 a Flutter alkalmazásban (100% offline GPU/CPU):**
> 1. Fogadd el a **HAI-DEF** feltételeket a [`litert-community/medgemma-2-e4b-it-litert-lm`](https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm) oldalon.
> 2. A **Modell Központ** fülön írd be a Hugging Face Read tokenedet (vagy indítsd `flutter run --dart-define=HUGGINGFACE_TOKEN=hf_...`-vel), kattints a **MedGemma 2 E4B** *Telepítés* gombjára, majd töltsd be GPU/CPU gyorsítással!

---

## 🧪 Tesztek futtatása

```bash
# Python backend & ExpressionDecoder & MedGemma 2 bridge tesztek:
cd cellgemma_lab && .venv/bin/pytest -v

# Flutter elemzés & unit/widget tesztek:
cd flutter_edge_lab && flutter analyze --no-fatal-infos && flutter test
```

## ⚖️ Licenc és Tudományos Felelősségvállalás
- A **Gemma 4** és a **CellGemma-E4B** egyaránt **Apache 2.0** nyílt licenc alatt érhető el.
- A **MedGemma 2** a Google **Health AI Developer Foundations (HAI-DEF) Terms of Use** licenc alá tartozik.
- Sem a **CellGemma**, sem a **MedGemma 2** nem önálló klinikai diagnosztikai eszköz — kizárólag **kutatási, fejlesztési és oktatási célra** szolgálnak; klinikai diagnózisra vagy kezelési döntéshozatalra validálás nélkül nem használhatók.
