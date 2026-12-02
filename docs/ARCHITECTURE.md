# Rendszerarchitektúra — Gemma 4 Edge & CellGemma Local Lab

```mermaid
flowchart LR
  subgraph FlutterApp["Flutter Edge AI App (Windows / macOS / Linux / Android / iOS / Web)"]
    MH["1. Modell Központ\n(LiteRT-LM & Embedder)"]
    AS["2. Gemma 4 Ügynök\n(Chat + Vision + Audio + Tools)"]
    PS["3. Fotórendező\n(Tool Calling + EmbeddingGemma 2)"]
    LC["4. Élő Kommentár\n(Vision Stream)"]
    CL["5. CellGemma Labor UI\n(13 Decoder + LFC Chart)"]
    RT["LiteRtLmEngine (dart:ffi)\nGemma 4 E2B / E4B (.litertlm)\nEmbeddingGemma 2 (.litertlm)"]
  end

  subgraph CellGemmaSrv["CellGemma Local Lab (Python FastAPI :8420)"]
    API["REST API + Web Dashboard\n/predict, /screen, /genes/search"]
    S1["Stage 1: CellGemma-E4B\n(BF16 / 4-bit NF4 / MLX / GGUF / Mock)"]
    S2["Stage 2: ExpressionDecoder\n(13 hivatalos safetensors MLP, pure NumPy)"]
    AN["Bioinformatikai Elemző\n(DEG rangsor + Hallmark útvonalak)"]
  end

  subgraph Bridge["LiteRT Bridge & Voice/Reachy (:8787 / :8080)"]
    CLI["litert-lm OpenAI szerver (:8080)"]
    AG["gemma4_cell_agent.py"]
    VR["voice_robotics_bridge.py (:8787)\n(Lokális OS TTS + Reachy Mini WS)"]
  end

  AS <--> RT
  PS <--> RT
  LC <--> RT
  AS -- "Natív Gemma 4 Tool Calling" --> API
  CL -- "HTTP JSON" --> API
  CL -- "Magyarázd el Gemma 4-gyel!" --> AS
  API --> S1 --> S2 --> AN
  LC -- "POST /commentary" --> VR
  AS -- "emit_reachy_reaction" --> VR
  AG <--> CLI
  AG <--> API
```

## Adatfolyamok összefoglalása

1. **100% On-Device Edge AI (Internet nélkül):**
   - `Flutter Edge AI App` ↔ `LiteRtLmEngine` (`dart:ffi` / WebGPU) → Gemma 4 E2B/E4B + EmbeddingGemma 2 közvetlenül a saját GPU/CPU/NPU-don fut, adat nem hagyja el a gépedet.
2. **Gemma 4 ↔ CellGemma Kutatói Hurok:**
   - A felhasználó magyarul vagy angolul kérdez az **Agent Studio**-ban (vagy a `gemma4_cell_agent.py` CLI-ben).
   - A **Gemma 4** natív function call-t generál (`predict_drug_perturbation` / `predict_gene_knockdown`).
   - A `cellgemma_lab` összeállítja a pontos fix CellGemma promptot (beleértve a `kg_sentences.json` tudásgráf-mondatokat és a top-1000 baseline géneket), lefuttatja a **Stage 1** modellt, majd a **Stage 2 `ExpressionDecoder`**-rel kiszámítja a 19 720 gén folyamatos LFC vektorát és a Hallmark útvonalakat.
   - A kompakt eredményt a **Gemma 4** visszakapja `Message.toolResponse(...)` formában, és világos emberi nyelven elmagyarázza a sejtbiológiai hatásmechanizmust.
3. **Fotórendezés & Szemantikus Keresés:**
   - A `PhotoSorterScreen` EXIF-normalizált (≤1024px) fotókat küld a Gemma 4-nek (`classify_and_plan_photo` tool), majd albumokba rendezi őket; az `EmbeddingGemma 2 440M/740M` pedig szöveges kereséssel megtalálja a megfelelő képeket.
4. **Élő Játék / Kép Kommentátor + Reachy Mini:**
   - A `LiveCommentatorScreen` periodikusan elemez képkockákat alacsony késleltetéssel (`enableThinking: false`, `maxOutputTokens: 120`), és továbbítja a `voice_robotics_bridge.py`-nak, amely helyi OS TTS-sel felolvassa és WebSocketen Reachy Mini gesztusparancsokká alakítja.
