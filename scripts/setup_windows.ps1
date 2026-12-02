<#
.SYNOPSIS
  Gemma 4 (Flutter Edge AI + LiteRT-LM) & CellGemma-E4B automatikus Windows telepitő.
#>
$ErrorActionPreference = "Stop"

Write-Host "=== Gemma 4 & CellGemma Local Lab — Windows Telepito ===" -ForegroundColor Cyan

# 1. Hardver felmeres
$hwJson = python scripts\hardware_advisor.py
Write-Host $hwJson
$hw = $hwJson | ConvertFrom-Json

# 2. CellGemma Python kornyezet
Push-Location cellgemma_lab
if (-not (Test-Path ".venv")) {
    python -m venv .venv
}
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

$extra = $hw.cellgemma_pip_extra
if ($extra -eq "torch" -or $extra -eq "cuda-quant") {
    Write-Host "NVIDIA GPU eszlelve -> PyTorch CUDA + CellGemma ($extra) telepitese..." -ForegroundColor Green
    & $py -m pip install torch --index-url https://download.pytorch.org/whl/cu124
    & $py -m pip install -e ".[$extra,dev]"
} else {
    Write-Host "Konnyusulyu CellGemma (NumPy ExpressionDecoder + API) telepitese..." -ForegroundColor Yellow
    & $py -m pip install -e ".[dev]"
}

# LiteRT-LM CLI telepitese (Gemma 4 terminal / OpenAI szerver)
Write-Host "Google LiteRT-LM CLI telepitese..." -ForegroundColor Cyan
& $py -m pip install -U litert-lm
Pop-Location

# 3. .env generalas a detektalt profil alapjan
$envContent = @"
CELLGEMMA_BACKEND=$($hw.cellgemma_backend)
CELLGEMMA_MODEL_ID=$($hw.cellgemma_model)
CELLGEMMA_OPENAI_BASE_URL=http://127.0.0.1:8000/v1
CELLGEMMA_HOST=127.0.0.1
CELLGEMMA_PORT=8420
CELLGEMMA_ALLOW_MOCK=1
"@
Set-Content -Path ".env" -Value $envContent -Encoding UTF8
Write-Host "Optimalizalt .env elkeszult (tier=$($hw.recommended_tier))." -ForegroundColor Green

# 4. Flutter fuggosegek
if (Get-Command flutter -ErrorAction SilentlyContinue) {
    Push-Location flutter_edge_lab
    flutter pub get
    Pop-Location
    Write-Host "Flutter Edge AI alkalmazas kesz! Inditas: cd flutter_edge_lab; flutter run -d windows" -ForegroundColor Green
} else {
    Write-Host "[FIGYELEM] A Flutter SDK nincs a PATH-ban (flutter >= 3.44 szukseges). Telepitsd innen: https://docs.flutter.dev" -ForegroundColor Yellow
}

Write-Host "`nKesz! Kovetkezo lepesek:" -ForegroundColor Cyan
Write-Host "  1) cellgemma_lab\.venv\Scripts\cellgemma-lab serve"
Write-Host "  2) cd flutter_edge_lab && flutter run -d windows"
