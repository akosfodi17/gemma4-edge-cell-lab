#!/usr/bin/env python3
"""Smart launcher for Gemma 4 & MedGemma 2 via Google's `litert-lm` CLI or Ollama.

Most efficient local runtime matrix:
- MedGemma 2 E4B (`medgemma2-e4b`):
    * LiteRT-LM (~4-5 GB RAM, GPU DX12/Vulkan/Metal or CPU, Vision + Audio + OpenAI server :8080)
    * Ollama (`medgemma2`, ~6.6-7.5 GB, 128K context, zero HF token required, OpenAI API :11434/v1)
- MedGemma 2 26B MoE (`medgemma2-26b`):
    * Ollama (`medgemma2:26b`, ~18-19 GB, ~4B active params/token, 256K context)
- Gemma 4 E2B / E4B (`e2b`, `e4b`):
    * LiteRT-LM (Apache 2.0, no HF token required)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from typing import NamedTuple


class ModelSpec(NamedTuple):
    key: str
    litert_repo: str | None = None
    litert_file: str | None = None
    ollama_tag: str | None = None
    gated_hf: bool = False
    description: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "e2b": ModelSpec(
        key="e2b",
        litert_repo="litert-community/gemma-4-E2B-it-litert-lm",
        description="Gemma 4 E2B (Apache 2.0, ~2.6 GB, LiteRT-LM)",
    ),
    "e4b": ModelSpec(
        key="e4b",
        litert_repo="litert-community/gemma-4-E4B-it-litert-lm",
        description="Gemma 4 E4B (Apache 2.0, ~3.7 GB, LiteRT-LM)",
    ),
    "medgemma2-e4b": ModelSpec(
        key="medgemma2-e4b",
        litert_repo="litert-community/medgemma-2-e4b-it-litert-lm",
        litert_file="medgemma-2-e4b-it.litertlm",
        ollama_tag="medgemma2",
        gated_hf=True,
        description="MedGemma 2 E4B (HAI-DEF, ~4-5 GB LiteRT-LM / ~7 GB Ollama, Text+Vision+Audio)",
    ),
    "medgemma2": ModelSpec(
        key="medgemma2",
        litert_repo="litert-community/medgemma-2-e4b-it-litert-lm",
        litert_file="medgemma-2-e4b-it.litertlm",
        ollama_tag="medgemma2",
        gated_hf=True,
        description="Alias for medgemma2-e4b",
    ),
    "medgemma2-26b": ModelSpec(
        key="medgemma2-26b",
        ollama_tag="medgemma2:26b",
        gated_hf=False,
        description="MedGemma 2 26B MoE (~4B active/token, ~18-19 GB via Ollama)",
    ),
}

# Kept for backward compatibility with existing callers/tests.
MODELS: dict[str, str] = {
    k: v.litert_repo for k, v in MODEL_SPECS.items() if v.litert_repo is not None
}


def resolve_runtime(
    spec: ModelSpec,
    requested: str = "auto",
    *,
    litert_bin: str | None = None,
    ollama_bin: str | None = None,
) -> tuple[str, str]:
    """Choose the best available local runtime ('litert' or 'ollama') and binary path."""
    litert = litert_bin if litert_bin is not None else shutil.which("litert-lm")
    ollama = ollama_bin if ollama_bin is not None else shutil.which("ollama")

    if requested == "litert":
        if not spec.litert_repo:
            raise ValueError(
                f"A(z) '{spec.key}' modell nem rendelkezik .litertlm csomaggal; használd --runtime ollama módban!"
            )
        if not litert:
            raise FileNotFoundError(
                "A `litert-lm` CLI nincs telepítve. Telepítés: pip install -U litert-lm"
            )
        return "litert", litert

    if requested == "ollama":
        if not spec.ollama_tag:
            raise ValueError(
                f"A(z) '{spec.key}' modellhez LiteRT-LM ajánlott (--runtime litert)."
            )
        if not ollama:
            raise FileNotFoundError(
                "Az `ollama` nincs telepítve. Letöltés: https://ollama.com"
            )
        return "ollama", ollama

    # Auto mode: prefer LiteRT-LM when available (smallest footprint ~4-5 GB + Vision/Audio),
    # otherwise fall back to Ollama (zero HF-token friction & supports 26B MoE).
    if spec.litert_repo and litert:
        return "litert", litert
    if spec.ollama_tag and ollama:
        return "ollama", ollama

    hints: list[str] = []
    if spec.litert_repo:
        hints.append("  • LiteRT-LM (legkisebb RAM, ~4-5 GB): pip install -U litert-lm")
    if spec.ollama_tag:
        hints.append(f"  • Ollama (HF token nélkül): https://ollama.com -> ollama run {spec.ollama_tag}")
    raise FileNotFoundError(
        f"Nem található megfelelő futtatókörnyezet a(z) '{spec.key}' modellhez.\n"
        "Telepítsd az alábbiak egyikét:\n" + "\n".join(hints)
    )


def build_launch_command(
    cmd: str,
    model_key: str,
    *,
    runtime: str = "auto",
    backend: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8080,
    prompt: str | None = None,
    litert_bin: str | None = None,
    ollama_bin: str | None = None,
) -> tuple[str, list[str]]:
    """Build the concrete CLI command for running or serving Gemma 4 / MedGemma 2."""
    spec = MODEL_SPECS[model_key]
    chosen_rt, binary = resolve_runtime(
        spec,
        requested=runtime,
        litert_bin=litert_bin,
        ollama_bin=ollama_bin,
    )

    if chosen_rt == "litert":
        assert spec.litert_repo is not None
        if cmd == "run":
            argv = [binary, "run", f"--from-huggingface-repo={spec.litert_repo}"]
            if spec.litert_file:
                argv.append(spec.litert_file)
            if backend:
                argv.append(f"--backend={backend}")
            if prompt:
                argv.append(f"--prompt={prompt}")
            return chosen_rt, argv

        argv = [
            binary,
            "serve",
            f"--from-huggingface-repo={spec.litert_repo}",
            f"--host={host}",
            f"--port={port}",
        ]
        if spec.litert_file:
            argv.append(spec.litert_file)
        if backend:
            argv.append(f"--backend={backend}")
        return chosen_rt, argv

    # Ollama runtime
    assert spec.ollama_tag is not None
    if cmd == "run":
        argv = [binary, "run", spec.ollama_tag]
        if prompt:
            argv.append(prompt)
        return chosen_rt, argv

    # Ollama serves OpenAI-compatible API automatically on http://127.0.0.1:11434/v1;
    # pulling ensures the checkpoint is downloaded and ready for agent clients.
    return chosen_rt, [binary, "pull", spec.ollama_tag]


def main(argv_in: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gemma 4 & MedGemma 2 LiteRT-LM / Ollama CLI & OpenAI-kompatibilis szerver indító"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    model_choices = list(MODEL_SPECS.keys())

    p_run = sub.add_parser("run", help="Interaktív (vagy egyszeri --prompt) futtatás terminálban")
    p_run.add_argument("--model", choices=model_choices, default="e2b")
    p_run.add_argument("--runtime", choices=["auto", "litert", "ollama"], default="auto")
    p_run.add_argument("--backend", choices=["gpu", "cpu"], default=None)
    p_run.add_argument("--prompt", default=None, help="Opcionális egyszeri prompt")

    p_srv = sub.add_parser("serve", help="Lokális OpenAI-kompatibilis szerver indítása")
    p_srv.add_argument("--model", choices=model_choices, default="e2b")
    p_srv.add_argument("--runtime", choices=["auto", "litert", "ollama"], default="auto")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--backend", choices=["gpu", "cpu"], default=None)

    args = parser.parse_args(argv_in)

    try:
        chosen_rt, cmd = build_launch_command(
            args.cmd,
            args.model,
            runtime=args.runtime,
            backend=args.backend,
            host=getattr(args, "host", "127.0.0.1"),
            port=getattr(args, "port", 8080),
            prompt=getattr(args, "prompt", None),
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[HIBA] {exc}", file=sys.stderr)
        return 1

    spec = MODEL_SPECS[args.model]
    if chosen_rt == "litert" and spec.gated_hf:
        print(
            "[Megjegyzés] A MedGemma 2 LiteRT-LM csomaghoz először fogadd el a HAI-DEF feltételeket "
            f"a https://huggingface.co/{spec.litert_repo} oldalon, majd futtasd: hf auth login"
        )
    if chosen_rt == "ollama" and args.cmd == "serve":
        print(
            f"[Ollama] Modell előkészítése ({spec.ollama_tag})... "
            "Utána az OpenAI-kompatibilis API elérhető itt: http://127.0.0.1:11434/v1\n"
            f"Használat a CellGemma ügynökkel: python litert_bridge/gemma4_cell_agent.py "
            f"--preset {'medgemma2-26b-ollama' if args.model == 'medgemma2-26b' else 'medgemma2-ollama'}"
        )

    print(f"Futtatás ({chosen_rt}): {' '.join(cmd)}")
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
