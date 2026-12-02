#!/usr/bin/env bash
set -euo pipefail

echo "=== Gemma 4 & CellGemma Local Lab — macOS / Linux Telepítő ==="

HW_JSON="$(python3 scripts/hardware_advisor.py)"
echo "$HW_JSON"

TIER="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["recommended_tier"])' "$HW_JSON")"
CG_BACKEND="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["cellgemma_backend"])' "$HW_JSON")"
CG_EXTRA="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["cellgemma_pip_extra"])' "$HW_JSON")"
CG_MODEL="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["cellgemma_model"])' "$HW_JSON")"

pushd cellgemma_lab >/dev/null
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip

if [ -n "$CG_EXTRA" ]; then
  echo "Telepítés extrával: [$CG_EXTRA,dev] (Tier: $TIER)"
  .venv/bin/pip install -e ".[${CG_EXTRA},dev]"
else
  echo "Könnyűsúlyú telepítés: [dev] (Tier: $TIER)"
  .venv/bin/pip install -e ".[dev]"
fi

echo "Google LiteRT-LM CLI telepítése..."
.venv/bin/pip install -U litert-lm || echo "[Figyelem] litert-lm wheel ezen a platformon opcionális."
popd >/dev/null

cat > .env <<EOF
CELLGEMMA_BACKEND=${CG_BACKEND}
CELLGEMMA_MODEL_ID=${CG_MODEL}
CELLGEMMA_OPENAI_BASE_URL=http://127.0.0.1:8000/v1
CELLGEMMA_HOST=127.0.0.1
CELLGEMMA_PORT=8420
CELLGEMMA_ALLOW_MOCK=1
EOF

echo "Optimalizált .env elkészült (Tier: ${TIER})."

if command -v flutter >/dev/null 2>&1; then
  pushd flutter_edge_lab >/dev/null
  flutter pub get
  popd >/dev/null
  if [ "$(uname -s)" = "Darwin" ]; then
    echo "Flutter kész! Indítás: cd flutter_edge_lab && flutter run -d macos"
  else
    echo "Flutter kész! Indítás: cd flutter_edge_lab && flutter run -d linux"
  fi
else
  echo "[Figyelem] A Flutter SDK (>= 3.44) még nincs telepítve."
fi

echo ""
echo "Indítás:"
echo "  1) cellgemma_lab/.venv/bin/cellgemma-lab serve"
echo "  2) (opcionális) cellgemma_lab/.venv/bin/python litert_bridge/voice_robotics_bridge.py --tts"
echo "  3) cd flutter_edge_lab && flutter run"
