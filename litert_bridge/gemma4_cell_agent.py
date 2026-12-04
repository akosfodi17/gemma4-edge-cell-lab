#!/usr/bin/env python3
"""Conversational Gemma 4 / MedGemma 2 ↔ CellGemma-E4B Agent Loop.

Why this exists:
- CellGemma-E4B is intentionally NON-conversational (outputs ranked +GENE / -GENE + continuous LFC).
- Gemma 4 & MedGemma 2 (running locally via LiteRT-LM OpenAI-compatible server :8080 or Ollama :11434/v1)
  ARE conversational, multimodal (Vision + Text), and support native tool calling.

This agent connects them: Gemma 4 / MedGemma 2 autonomously invokes CellGemma tools on the local FastAPI
backend (http://127.0.0.1:8420), inspects the quantitative LFC & pathway enrichment results,
and explains the biological/biomedical mechanism in Hungarian or English!
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
from pathlib import Path
from typing import Any

import httpx

SYSTEM_PROMPT = (
    "Te egy helyben futó Gemma 4 bioinformatikai kutatói asszisztens vagy. "
    "Hozzáférsz a lokális CellGemma-E4B egysejtű perturbációs előrejelző laborhoz "
    "eszközhívásokon (tool calling) keresztül. "
    "Ha a felhasználó gyógyszerhatásra, CRISPR génkiütésre, citokin stimulációra vagy "
    "géninformációra kíváncsi, MINDIG hívd meg a megfelelő CellGemma eszközt, majd "
    "értelmezd a visszaadott felülszabályozott (+GENE), alulszabályozott (-GENE) géneket, "
    "LFC-értékeket és biológiai útvonalakat érthetően. "
    "Mindig jelezd, hogy az in-silico előrejelzés kutatási célú és laboratóriumi validációt igényel."
)

MEDGEMMA2_SYSTEM_PROMPT = (
    "Te egy helyben futó MedGemma 2 biomedikai és kutatói asszisztens vagy. "
    "Hozzáférsz a lokális CellGemma-E4B egysejtű perturbációs előrejelző laborhoz "
    "natív eszközhívásokon (tool calling) keresztül. "
    "Ha a felhasználó gyógyszerhatásra, CRISPR génkiütésre, citokin stimulációra vagy "
    "géninformációra kíváncsi, hívd meg a megfelelő CellGemma eszközt, majd értelmezd a "
    "felül- és alulszabályozott géneket (+GENE / -GENE), LFC-értékeket és biológiai útvonalakat "
    "pontos, szakmai, mégis érthető magyar nyelven. "
    "Ha orvosi vagy biológiai képet kapsz, elemezd tárgyilagosan a látható struktúrákat. "
    "FONTOS: Kizárólag kutatási és oktatási célú segédlet vagy; kimeneteid nem helyettesítik "
    "az orvosi diagnózist, kezelési döntést vagy laboratóriumi validációt."
)

AGENT_PRESETS: dict[str, dict[str, Any]] = {
    "gemma4": {
        "gemma_base_url": "http://127.0.0.1:8080/v1",
        "gemma_model": "gemma-4-E2B-it",
        "system_prompt": SYSTEM_PROMPT,
        "temperature": 0.4,
        "top_p": 0.95,
    },
    "medgemma2": {
        "gemma_base_url": "http://127.0.0.1:8080/v1",
        "gemma_model": "medgemma-2-e4b-it",
        "system_prompt": MEDGEMMA2_SYSTEM_PROMPT,
        "temperature": 1.0,
        "top_p": 0.95,
    },
    "medgemma2-ollama": {
        "gemma_base_url": "http://127.0.0.1:11434/v1",
        "gemma_model": "medgemma2",
        "system_prompt": MEDGEMMA2_SYSTEM_PROMPT,
        "temperature": 1.0,
        "top_p": 0.95,
    },
    "medgemma2-26b-ollama": {
        "gemma_base_url": "http://127.0.0.1:11434/v1",
        "gemma_model": "medgemma2:26b",
        "system_prompt": MEDGEMMA2_SYSTEM_PROMPT,
        "temperature": 1.0,
        "top_p": 0.95,
    },
}


def build_user_content(user_prompt: str, image_path: str | Path | None = None) -> str | list[dict[str, Any]]:
    """Build OpenAI-compatible multimodal user content.

    Per Gemma 4 & MedGemma 2 best practices, image parts are placed BEFORE text.
    """
    if not image_path:
        return user_prompt

    p = Path(image_path)
    mime, _ = mimetypes.guess_type(str(p))
    mime = mime or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return [
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        {"type": "text", "text": user_prompt},
    ]


class Gemma4CellAgent:
    def __init__(
        self,
        gemma_base_url: str = "http://127.0.0.1:8080/v1",
        gemma_model: str = "gemma-4-E2B-it",
        cellgemma_url: str = "http://127.0.0.1:8420",
        system_prompt: str = SYSTEM_PROMPT,
        temperature: float = 0.4,
        top_p: float = 0.95,
        enable_thinking: bool = False,
    ) -> None:
        self.gemma_base_url = gemma_base_url.rstrip("/")
        self.gemma_model = gemma_model
        self.cellgemma_url = cellgemma_url.rstrip("/")
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking
        self.client = httpx.Client(timeout=240.0)

    def fetch_openai_tools(self) -> list[dict[str, Any]]:
        try:
            resp = self.client.get(f"{self.cellgemma_url}/agent/tool-schemas")
            resp.raise_for_status()
            schemas = resp.json()["tools"]
            return [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["parameters"],
                    },
                }
                for t in schemas
            ]
        except Exception:
            # Allow pure MedGemma 2 / Gemma 4 Q&A even if CellGemma server isn't started yet.
            return []

    def execute_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "predict_drug_perturbation":
            payload = {
                "dataset": args.get("dataset", "tahoe"),
                "perturbation_type": "small_molecule",
                "drug_name": args["drug_name"],
                "drug_smiles": args.get("drug_smiles"),
                "concentration": args.get("concentration", "0.5 uM"),
                "cell_idx": int(args.get("cell_idx", 0)),
                "top_n": 10,
            }
            r = self.client.post(f"{self.cellgemma_url}/predict", json=payload)
            r.raise_for_status()
            return r.json()

        if name == "predict_gene_knockdown":
            payload = {
                "dataset": args.get("dataset", "k562"),
                "perturbation_type": "crispr",
                "gene_symbols": args["gene_symbols"],
                "cell_idx": int(args.get("cell_idx", 0)),
                "top_n": 10,
            }
            r = self.client.post(f"{self.cellgemma_url}/predict", json=payload)
            r.raise_for_status()
            return r.json()

        if name == "predict_cytokine_response":
            payload = {
                "dataset": args.get("dataset", "parse"),
                "perturbation_type": "cytokine",
                "gene_symbols": args["gene_symbols"],
                "top_n": 10,
            }
            r = self.client.post(f"{self.cellgemma_url}/predict", json=payload)
            r.raise_for_status()
            return r.json()

        if name == "lookup_gene_knowledge":
            r = self.client.get(
                f"{self.cellgemma_url}/genes/search",
                params={"q": args["query"], "limit": 5},
            )
            r.raise_for_status()
            return r.json()

        if name == "list_cellgemma_datasets":
            r = self.client.get(f"{self.cellgemma_url}/datasets")
            r.raise_for_status()
            return r.json()

        return {"error": f"Unknown tool: {name}"}

    def ask(
        self,
        user_prompt: str,
        *,
        image_path: str | Path | None = None,
        max_turns: int = 6,
    ) -> str:
        tools = self.fetch_openai_tools()
        sys_prompt = self.system_prompt
        if self.enable_thinking and not sys_prompt.startswith("<|think|>"):
            sys_prompt = f"<|think|>\n{sys_prompt}"

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": build_user_content(user_prompt, image_path=image_path)},
        ]

        for _ in range(max_turns):
            req_body: dict[str, Any] = {
                "model": self.gemma_model,
                "messages": messages,
                "temperature": self.temperature,
                "top_p": self.top_p,
            }
            if tools:
                req_body["tools"] = tools
                req_body["tool_choice"] = "auto"

            resp = self.client.post(f"{self.gemma_base_url}/chat/completions", json=req_body)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
            msg = choice["message"]
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return str(msg.get("content") or "").strip()

            for tc in tool_calls:
                fn = tc["function"]
                fn_name = fn["name"]
                raw_args = fn.get("arguments", "{}")
                fn_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                print(f"  [Tool -> CellGemma] {fn_name}({json.dumps(fn_args, ensure_ascii=False)})")
                result = self.execute_tool(fn_name, fn_args)
                # Keep context compact for on-device Gemma 4 / MedGemma 2 edge window
                compact = _compact_tool_result(result)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", fn_name),
                        "name": fn_name,
                        "content": json.dumps(compact, ensure_ascii=False),
                    }
                )

        return "Elértem a maximális eszközhívási lépésszámot."


def _compact_tool_result(res: dict[str, Any]) -> dict[str, Any]:
    """Summarize CellGemma response so it fits comfortably inside Gemma 4 / MedGemma 2 edge context."""
    if "analysis" not in res:
        return res
    an = res["analysis"]
    return {
        "dataset": res.get("dataset"),
        "backend": res.get("stage1", {}).get("backend"),
        "is_mock": res.get("stage1", {}).get("is_mock"),
        "stats": an.get("stats"),
        "top_up": [
            {"gene": g["gene"], "lfc": g["predicted_lfc"]}
            for g in an.get("top_upregulated", [])[:6]
        ],
        "top_down": [
            {"gene": g["gene"], "lfc": g["predicted_lfc"]}
            for g in an.get("top_downregulated", [])[:6]
        ],
        "pathways": [
            {"pathway": p["pathway"], "dir": p["direction"], "mean_lfc": p["mean_lfc"]}
            for p in an.get("pathways", [])[:5]
        ],
    }


def main(argv_in: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gemma 4 / MedGemma 2 ↔ CellGemma lokális kutatói ügynök"
    )
    parser.add_argument(
        "--preset",
        choices=list(AGENT_PRESETS.keys()),
        default="gemma4",
        help="Előre beállított modell profil (pl. medgemma2, medgemma2-ollama, medgemma2-26b-ollama)",
    )
    parser.add_argument("--gemma-url", default=None, help="OpenAI-kompatibilis API alap URL felülbírálása")
    parser.add_argument("--gemma-model", default=None, help="Modell azonosító felülbírálása")
    parser.add_argument("--cellgemma-url", default="http://127.0.0.1:8420")
    parser.add_argument("--image", default=None, help="Opcionális kép útvonala (Vision bemenet)")
    parser.add_argument("--enable-thinking", action="store_true", help="Thinking Mode bekapcsolása")
    parser.add_argument("--ask", help="Egyszeri kérdés (ha üres, interaktív REPL indul)")
    args = parser.parse_args(argv_in)

    preset = AGENT_PRESETS[args.preset]
    agent = Gemma4CellAgent(
        gemma_base_url=args.gemma_url or preset["gemma_base_url"],
        gemma_model=args.gemma_model or preset["gemma_model"],
        cellgemma_url=args.cellgemma_url,
        system_prompt=preset["system_prompt"],
        temperature=preset["temperature"],
        top_p=preset["top_p"],
        enable_thinking=args.enable_thinking,
    )

    if args.ask:
        print(agent.ask(args.ask, image_path=args.image))
        return 0

    label = "MedGemma 2" if "medgemma" in args.preset else "Gemma 4"
    print(f"=== {label} ({agent.gemma_model} @ {agent.gemma_base_url}) ↔ CellGemma Ügynök (kilépés: exit) ===")
    while True:
        try:
            q = input("\nTe> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit", "kilepes"):
            break
        try:
            answer = agent.ask(q, image_path=args.image)
            print(f"\n{label}> {answer}")
        except Exception as exc:
            print(f"\n[Hiba] {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
