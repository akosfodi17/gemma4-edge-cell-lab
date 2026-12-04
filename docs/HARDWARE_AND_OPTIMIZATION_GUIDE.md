# Hardver-választási és Optimalizálási Útmutató (Gemma 4 + LiteRT-LM + CellGemma-E4B)

Ez az útmutató pontosan megmutatja, hogyan tudod a **lehető legtöbbet kihozni** a lokális gépedből, bármilyen operációs rendszered és hardvered legyen is.

---

## 1. A két modell architektúrájának lényegi különbsége (és miért tökéletes pár együtt!)

| Tulajdonság | **Gemma 4 E2B / E4B (LiteRT-LM)** | **CellGemma-E4B (`google/cellgemma-e4b`)** |
|---|---|---|
| **Szerep** | Általános multimodális AI asszisztens (szöveg, kép, hang, gondolkodás, **natív tool calling**) | Specializált **egysejtű biológiai perturbáció-előrejelző** (NEM társalgási modell!) |
| **Paraméterszám** | E2B (~2.3B effektív) / E4B (~4.5B effektív, 8B összesen PLE-vel) | 4.5B effektív / 8B összesen + 20K humán gén-token (282K szókincs) |
| **Fájlformátum** | `.litertlm` (INT4/INT2 kvantált, memóriába map-elt PLE) | Safetensors BF16 (~15.6 GB), plusz 4-bit NF4, MLX 4/8-bit, GGUF |
| **Kimenet** | Természetes nyelv, érvelés, strukturált JSON, eszközhívások | Rangsorolt `+GÉN / -GÉN` lista → **Stage 2 `ExpressionDecoder`** → folyamatos LFC vektor |
| **Futtatókörnyezet** | `flutter_edge_ai_litertlm` (`dart:ffi` GPU/CPU/NPU) és `litert-lm` CLI | `cellgemma_lab` (Transformers / vLLM / MLX / llama.cpp + NumPy ExpressionDecoder) |

> **Miért zseniális a kettőt összekötni?**
> A CellGemma szándékosan *nem* beszélget — csak nyers rangsorolt géneket (`+CDKN1A -MYC ...`) és `ExpressionDecoder` segítségével LFC-értékeket ad. A **Gemma 4** viszont lokálisan, adatvédelmi kockázat nélkül elindítja a CellGemmát **natív tool callinggal**, összefoglalja a biológiai útvonalakat magyarul, sőt vizuális/hangos felületeket (fotórendezés, élő kommentár, Reachy Mini) is kezel!

---

## 2. Hardver-kategóriák (Tier-ek) és az ajánlott beállítások

Futtasd először a saját gépeden a hardverfelmérőt:

```bash
python scripts/hardware_advisor.py
```

### 🏆 Tier S — Csúcsteljesítmény (16+ GB NVIDIA VRAM *vagy* 32+ GB Apple Silicon)
- **Mire képes:** Mindkét modell **egyszerre, kompromisszum nélkül** fut maximális minőségben!
- **Windows / Linux (NVIDIA RTX 4080 / 4090 / 5080 / 5090 / 3090 / A4000+):**
  - **CellGemma:** Teljes BF16 (`CELLGEMMA_BACKEND=transformers` vagy `docker compose --profile gpu up` vLLM szerverrel — villámgyors batch screening!).
  - **Gemma 4:** `Gemma 4 E4B` LiteRT-LM (`PreferredBackend.gpu`, DX12 Windows / Vulkan Linux, `maxTokens: 8192`).
  - **Embedder:** `EmbeddingGemma 2 740M` (szöveg + kép + hang).
- **macOS (M3/M4/M5 Pro/Max, 32–64+ GB Unified Memory):**
  - **CellGemma:** `pratikgx/cellgemma-e4b-MLX-8bit` (`CELLGEMMA_BACKEND=mlx`) — natív Apple Metal sebesség (~40–70 tok/s)!
  - **Gemma 4:** `Gemma 4 E4B` LiteRT-LM Metal GPU-n (`PreferredBackend.gpu`).

### ⚡ Tier A — Arany középút (8–12 GB NVIDIA VRAM *vagy* 16–24 GB Apple Silicon)
- **Windows / Linux (RTX 3060 12GB, RTX 4060 Ti, RTX 4070 / 4070 Super):**
  - **CellGemma:** `CELLGEMMA_BACKEND=transformers-4bit` (`bitsandbytes` NF4 duplakvantálás → csak **~5.5 GB VRAM**, minimális minőségvesztéssel!).
  - **Gemma 4:** `Gemma 4 E2B` (2.5 GB, nagyon gyors, marad bőven VRAM a CellGemma mellett) vagy `E4B` (ha nem egyszerre töltöd be mindkettőt).
  - **Embedder:** `EmbeddingGemma 2 440M` (szöveg + kép).
- **macOS (M1/M2/M3/M4, 16–24 GB RAM):**
  - **CellGemma:** `pratikgx/cellgemma-e4b-MLX-4bit` (~4.8 GB RAM).
  - **Gemma 4:** `Gemma 4 E2B` Metal GPU-n (~1.5–2.5 GB RAM).

### 💻 Tier B — Dedikált GPU nélkül (16–32 GB RAM, iGPU vagy Intel Core Ultra NPU)
- **CellGemma:** `Omega-Factory/CellGemma-E4B-Turbo-GGUF` (Q4_K_M, ~4.8 GB) futtatva helyi `llama-server`-en (`port 8000`) vagy Docker Model Runnerrel (`docker model run hf.co/google/cellgemma-e4b`), és `CELLGEMMA_BACKEND=openai`!
  - **Nagy előny:** A `cellgemma_lab` Stage 2 `ExpressionDecoder`-e **tiszta NumPy + Safetensors** alapú, így PyTorch telepítése nélkül is bitpontos eredményt ad!
- **Gemma 4:** `Gemma 4 E2B` LiteRT-LM (`PreferredBackend.gpu` DX12/Vulkan iGPU-n, vagy `PreferredBackend.cpu` XNNPack-kel).
- **Intel Core Ultra (Lunar Lake / Panther Lake) Windows laptopon:** A `flutter_edge_ai_litertlm` beépített OpenVINO NPU dispatch-et tartalmaz — NPU-ra fordított `.litertlm` csomagokkal (`PreferredBackend.npu`) elképesztően alacsony fogyasztással fut!

### 📱 Mobil (Android / iOS) + PC Hybrid Architektúra (A legjobb kombináció!)
- Futtasd a **Gemma 4 E2B**-t natívan a telefonodon (`flutter run -d android` / `ios` — legalább 6 GB RAM ajánlott),
- miközben a telefon a helyi Wi-Fi hálózaton keresztül eléri az asztali gépen futó **CellGemma-E4B FastAPI labort** (`CELLGEMMA_API_URL=http://<PC-IP>:8420`)!

---

## 3. Profi teljesítmény-optimalizálási tippek (a dokumentációk mélyéből)

1. **Ne töltsd újra feleslegesen a Gemma 4 motort!**
   - A `FlutterEdgeAi.getActiveModel(...)` minden paramétert (`maxTokens`, `preferredBackend`, `supportImage`, `supportAudio`) összevet — ha bármelyik változik, lezárja és újratölti a teljes modellt (2–10 mp). Ezért az appunk **egyszer tölti be a motort**, és minden feladat (Agent Studio, Photo Sorter, Live Commentator) olcsó `openChat()` sessionöket nyit rajta!
2. **Gemma 4 modalitási sorrend (`MultimodalOrder.imagesTextAudio`):**
   - A Gemma 4 hivatalos mérései alapján a **képek → szöveg → hang** sorrend drasztikusan csökkenti a téves visszautasításokat és hibás tool-hívásokat (szignifikáns javulás, p < 0.001). Az `EdgeAiService` ezt alapértelmezetten beállítja.
3. **Képek EXIF elforgatása és 1024px-re kicsinyítése:**
   - A LiteRT-LM vision encoder nem veszi figyelembe a mobilfotók EXIF orientációját, és feleslegesen dekódolja a 12 MP-es képeket. Az `EdgeAiService.uprightAndSmallPng()` minden fotót elforgat és max 1024 px-re méretez — gyorsabb és pontosabb (cos 0.998 vs 0.89).
4. **Használható kontextus-ablak (`maxTokens: 4096`):**
   - A Gemma 4 generic bundle legkisebb prefill szignatúrája 128 token, ezért 4096 `maxTokens` esetén **3968 token** használható valós üzenetekre. A `gemma4_cell_agent.py` és az `AgentToolRouter` ezért kompakt összefoglalót ad vissza a CellGemma 19 720 génjéből (Top 6 fel/le + Top 4 útvonal), így soha nem telik be a kontextus!
5. **CellGemma pontosság szabályai (Best Practices #1–#6):**
   - **SOHA** ne tegyél system promptot vagy thinking tokent a CellGemma elé!
   - Mindig `add_special_tokens=False` mellett használd a `<bos><|turn>user\n...<turn|>\n<|turn>model\n` formátumot.
   - CRISPR és citokin perturbációknál **mindig** használd a hivatalos `kg_sentences.json` tudásgráf-mondatot (a `cellgemma_lab` ezt automatikusan beszúrja neked!).
   - Saját single-cell nyers count mátrix esetén a `preprocess_raw_counts()` elvégzi a pseudobulk + CP10K normalizálás + `log1p` átalakítást.
6. **Ha nincs még dedikált GPU-d, mit érdemes beszerezni / bérelni?**
   - **Legjobb ár/érték asztali PC-be:** használt/új **RTX 3090 (24 GB)** vagy **RTX 4070 Ti Super / 5070 Ti (16 GB)** → teljes BF16 CellGemma + villámgyors Gemma 4 E4B / MedGemma 2.
   - **Legjobb hordozható / halk megoldás:** **MacBook Pro / Mac mini M4 Pro (24–48 GB Unified Memory)** → MLX 4/8-bit CellGemma + Metal Gemma 4 / MedGemma 2 (akár 26B MoE) + iOS/macOS Flutter fejlesztés egyben!

---

## 4. MedGemma 2 — A leghatékonyabb futtatási mód hardverenként

| Hardvered | Ajánlott MedGemma 2 modell | Leghatékonyabb motor | Memóriaigény | Indítás |
|---|---|---|---|---|
| **24+ GB NVIDIA GPU** vagy **32+ GB Apple Silicon** | **MedGemma 2 26B MoE** (~4B aktív/token) + **E4B** | **Ollama** (`medgemma2:26b`) vagy **vLLM** (`medgemma-gpu` Docker profil) | ~18–19 GB (kvantált) / ~58 GB (BF16) | `python litert_bridge/run_gemma4_cli.py run --model medgemma2-26b` |
| **8–16 GB NVIDIA GPU** vagy **16–24 GB Apple Silicon** | **MedGemma 2 E4B** (Text + Vision + Audio) | **Flutter App / LiteRT-LM GPU** (4/8-bit `.litertlm`) vagy **Ollama** (`medgemma2`) | **~4–5 GB** (LiteRT-LM) / ~7 GB (Ollama) | Flutter *Modell Központ* vagy `python litert_bridge/run_gemma4_cli.py run --model medgemma2-e4b --backend gpu` |
| **Dedikált GPU nélkül (12–32 GB RAM)** | **MedGemma 2 E4B** | **LiteRT-LM** (DX12/Vulkan iGPU vagy XNNPack CPU) vagy **Ollama** (`medgemma2`) | **~4–5 GB** (LiteRT-LM) | `python litert_bridge/run_gemma4_cli.py run --model medgemma2-e4b` |
| **Kevés RAM (<12 GB)** | **MedGemma 2 E4B** (4-bit) | Ingyenes **Google Colab T4 GPU** notebook | 0 GB helyi VRAM | Hivatalos MedGemma 2 Colab Quick Start |

> **Miért a LiteRT-LM E4B a leghatékonyabb a legtöbb saját gépen?**
> A `medgemma-2-e4b-it.litertlm` 4/8-bites vegyes kvantálással csak **~4–5 GB memóriát** igényel, miközben támogatja a **GPU/CPU gyorsítást, képeket, hangot (WAV), Thinking Mode-ot és a natív CellGemma tool callingot** — közvetlenül a Flutter alkalmazásból és a `litert_bridge` szkriptekből is. Ha nem akarsz Hugging Face tokennel bajlódni, vagy 26B MoE-t futtatnál, válaszd az **Ollamát** (`ollama run medgemma2` / `ollama run medgemma2:26b`).
