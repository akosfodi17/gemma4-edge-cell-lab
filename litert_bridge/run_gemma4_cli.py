#!/usr/bin/env python3
"""Smart launcher for Google's official `litert-lm` CLI & local OpenAI-compatible server."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

MODELS: dict[str, str] = {
    "e2b": "litert-community/gemma-4-E2B-it-litert-lm",
    "e4b": "litert-community/gemma-4-E4B-it-litert-lm",
}


def _check_cli() -> str:
    cli = shutil.which("litert-lm")
    if not cli:
        print(
            "[HIBA] A `litert-lm` CLI még nincs telepítve.\n"
            "Telepítés:\n"
            "  pip install -U litert-lm\n"
            "Bővebben: https://developers.google.com/edge/litert-lm/cli",
            file=sys.stderr,
        )
        sys.exit(1)
    return cli


def main() -> int:
    parser = argparse.ArgumentParser(description="Gemma 4 LiteRT-LM CLI & OpenAI-kompatibilis szerver indító")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Interaktív Gemma 4 chat indítása a terminálban")
    p_run.add_argument("--model", choices=list(MODELS.keys()), default="e2b")
    p_run.add_argument("--backend", choices=["gpu", "cpu"], default=None)

    p_srv = sub.add_parser("serve", help="Lokális OpenAI-kompatibilis szerver indítása (Gemma 4)")
    p_srv.add_argument("--model", choices=list(MODELS.keys()), default="e2b")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--backend", choices=["gpu", "cpu"], default=None)

    args = parser.parse_args()
    cli = _check_cli()
    repo = MODELS[args.model]

    if args.cmd == "run":
        cmd = [cli, "run", f"--from-huggingface-repo={repo}"]
        if args.backend:
            cmd.append(f"--backend={args.backend}")
    else:
        cmd = [
            cli,
            "serve",
            f"--from-huggingface-repo={repo}",
            f"--host={args.host}",
            f"--port={args.port}",
        ]
        if args.backend:
            cmd.append(f"--backend={args.backend}")

    print(f"Futtatás: {' '.join(cmd)}")
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
