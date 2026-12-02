#!/usr/bin/env python3
"""Conversational Gemma 4 ↔ CellGemma-E4B Agent Loop.

Why this exists:
- CellGemma-E4B is intentionally NON-conversational (outputs ranked +GENE / -GENE + continuous LFC).
- Gemma 4 (running locally via LiteRT-LM OpenAI-compatible server) IS conversational and supports
  native tool calling.

This agent connects them: Gemma 4 autonomously invokes CellGemma tools on the local FastAPI
backend (http://127.0.0.1:8420), inspects the quantitative LFC & pathway enrichment results,
and explains the biological mechanism in Hungarian or English!
"""

from __future__ import annotations

import argparse
import json
import sys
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


class Gemma4CellAgent:
    def __init__(
        self,
        gemma_base_url: str = "http://127.0.0.1:8080/v1",
        gemma_model: str = "gemma-4-E2B-it",
        cellgemma_url: str = "http://127.0.0.1:8420",
    ) -> None:
        self.gemma_base_url = gemma_base_url.rstrip("/")
        self.gemma_model = gemma_model
        self.cellgemma_url = cellgemma_url.rstrip("/")
        self.client = httpx.Client(timeout=180.0)

    def fetch_openai_tools(self) -> list[dict[str, Any]]:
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
            r = self.client.get(f"{self.cellgemma_url}/genes/search", params={"q": args["query"], "limit": 5})
            r.raise_for_status()
            return r.json()

        if name == "list_cellgemma_datasets":
            r = self.client.get(f"{self.cellgemma_url}/datasets")
            r.raise_for_status()
            return r.json()

        return {"error": f"Unknown tool: {name}"}

    def ask(self, user_prompt: str, max_turns: int = 6) -> str:
        tools = self.fetch_openai_tools()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        for _ in range(max_turns):
            resp = self.client.post(
                f"{self.gemma_base_url}/chat/completions",
                json={
                    "model": self.gemma_model,
                    "messages": messages,
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0.4,
                },
            )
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
                # Keep context compact for on-device Gemma 4 window (4096 tokens)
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
    """Summarize CellGemma response so it fits comfortably inside Gemma 4's 4K edge context."""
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Gemma 4 ↔ CellGemma lokális kutatói ügynök")
    parser.add_argument("--gemma-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--gemma-model", default="gemma-4-E2B-it")
    parser.add_argument("--cellgemma-url", default="http://127.0.0.1:8420")
    parser.add_argument("--ask", help="Egyszeri kérdés (ha üres, interaktív REPL indul)")
    args = parser.parse_args()

    agent = Gemma4CellAgent(
        gemma_base_url=args.gemma_url,
        gemma_model=args.gemma_model,
        cellgemma_url=args.cellgemma_url,
    )

    if args.ask:
        print(agent.ask(args.ask))
        return 0

    print("=== Gemma 4 ↔ CellGemma Kutatói Ügynök (kilépés: exit) ===")
    while True:
        try:
            q = input("\nTe> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit", "kilepes"):
            break
        try:
            answer = agent.ask(q)
            print(f"\nGemma 4> {answer}")
        except Exception as exc:
            print(f"\n[Hiba] {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
