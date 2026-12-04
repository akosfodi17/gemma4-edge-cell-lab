"""Command-line interface for CellGemma-E4B & Gemma 4 Local Lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cellgemma_lab.config import DATASET_CATALOG, RuntimeConfig
from cellgemma_lab.hardware import detect_hardware
from cellgemma_lab.pipeline import CellGemmaPipeline, PerturbationRequest


def _cmd_doctor(args: argparse.Namespace) -> int:
    profile = detect_hardware()
    if args.json:
        print(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False))
    else:
        print("=== Gemma 4 + CellGemma Hardver & Rendszer Diagnosztika ===")
        print(f"OS / Arch        : {profile.os_name} {profile.os_version} ({profile.arch})")
        print(f"CPU magok        : {profile.cpu_cores}")
        print(f"RAM (össz/szabad): {profile.ram_total_gb:.1f} GB / {profile.ram_available_gb:.1f} GB")
        print(f"Szabad tárhely   : {profile.disk_free_gb:.1f} GB")
        if profile.gpus:
            for g in profile.gpus:
                print(f"GPU              : {g.vendor} {g.name} ({g.vram_gb:.1f} GB, {g.backend_hint})")
        else:
            print("GPU              : Nincs dedikált CUDA/Metal GPU észlelve")
        print(f"\nAjánlott Tier    : {profile.recommended_tier}")
        print(f"CellGemma backend: {profile.recommended_cellgemma_backend} ({profile.recommended_cellgemma_model})")
        print(f"Gemma 4 LiteRT   : {profile.recommended_gemma4_model} (backend: {profile.recommended_gemma4_backend})")
        print(
            f"MedGemma 2       : {profile.recommended_medgemma2_model} "
            f"(runtime: {profile.recommended_medgemma2_runtime})"
        )
        print(f"MedGemma 2 indít.: {profile.recommended_medgemma2_command}")
        print(f"EmbeddingGemma 2 : {profile.recommended_embedder}")
        print("\nEszközök:")
        for k, v in profile.tools.items():
            mark = "OK" if v else "--"
            print(f"  [{mark}] {k}")
        print("\nTanácsok:")
        for note in profile.notes_hu:
            print(f"  • {note}")

    if args.write_profile:
        out_path = Path(args.write_profile)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nProfil mentve: {out_path}")
    return 0


def _cmd_datasets(_: argparse.Namespace) -> int:
    print(f"{'ID':<12} {'Kategória':<16} {'Pearson Δ':<10} {'Leírás'}")
    print("-" * 88)
    for ds in DATASET_CATALOG.values():
        print(f"{ds.id:<12} {ds.category:<16} {ds.pearson_delta_unseen:<10.2f} {ds.display_name}")
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    cfg = RuntimeConfig.from_env()
    if args.backend:
        cfg.backend = args.backend
    pipe = CellGemmaPipeline(config=cfg)

    req = PerturbationRequest(
        dataset=args.dataset,
        perturbation_type=args.type,
        drug_name=args.drug,
        drug_smiles=args.smiles,
        concentration=args.concentration,
        gene_symbols=args.gene or [],
        clinical_treatment=args.clinical,
        cell_idx=args.cell_idx,
        top_n=args.top_n,
    )
    res = pipe.predict(req)
    res.pop("_lfc_vector", None)

    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Eredmény mentve: {args.output}")
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    print(f"\n=== CellGemma Predikció ({res['dataset_display']}) ===")
    print(f"Backend  : {res['stage1']['backend']} (mock={res['stage1']['is_mock']})")
    print(f"Decoder  : {res['stage2']['decoder_source']} | Control: {res['stage2']['control_source']}")
    print(f"Futásidő : {res['elapsed_ms']} ms")
    print(f"Perturbáció:\n{res['perturbation_text']}\n")

    print("Top felülszabályozott (+GENE, LFC):")
    for row in res["analysis"]["top_upregulated"][:8]:
        print(f"  +{row['gene']:<10} LFC={row['predicted_lfc']:+.3f}  expr={row['predicted_expr']:.3f}")

    print("\nTop alulszabályozott (-GENE, LFC):")
    for row in res["analysis"]["top_downregulated"][:8]:
        print(f"  -{row['gene']:<10} LFC={row['predicted_lfc']:+.3f}  expr={row['predicted_expr']:.3f}")

    print("\nFő érintett biológiai útvonalak:")
    for p in res["analysis"]["pathways"][:5]:
        print(f"  [{p['direction']:<9}] {p['pathway']} (mean LFC={p['mean_lfc']:+.3f})")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from cellgemma_lab.server import create_app

    cfg = RuntimeConfig.from_env()
    if args.backend:
        cfg.backend = args.backend
    cfg.host = args.host
    cfg.port = args.port
    app = create_app(config=cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cellgemma-lab",
        description="CellGemma-E4B & Gemma 4 Local Perturbation Lab CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Hardver- és szoftver-diagnosztika + profil ajánlás")
    p_doc.add_argument("--json", action="store_true", help="JSON kimenet")
    p_doc.add_argument("--write-profile", type=str, help="Profil JSON mentése fájlba")
    p_doc.set_defaults(func=_cmd_doctor)

    p_ds = sub.add_parser("datasets", help="Mind a 13 előtanított ExpressionDecoder listázása")
    p_ds.set_defaults(func=_cmd_datasets)

    p_pred = sub.add_parser("predict", help="Egysejtű perturbációs predikció futtatása")
    p_pred.add_argument("--dataset", default="tahoe", choices=sorted(DATASET_CATALOG.keys()))
    p_pred.add_argument(
        "--type",
        default="small_molecule",
        choices=["small_molecule", "crispr", "cytokine", "clinical"],
    )
    p_pred.add_argument("--drug", help="Gyógyszer neve (small_molecule)")
    p_pred.add_argument("--smiles", help="Gyógyszer SMILES szerkezete")
    p_pred.add_argument("--concentration", default="0.5 uM", help="Koncentráció mértékegységgel")
    p_pred.add_argument("--gene", action="append", help="Gén szimbólum (CRISPR/citokin; többször megadható kombinációhoz)")
    p_pred.add_argument("--clinical", help="Klinikai kezelés neve (clinical)")
    p_pred.add_argument("--cell-idx", type=int, default=0)
    p_pred.add_argument("--top-n", type=int, default=15)
    p_pred.add_argument("--backend", help="Backend felülbírálása (auto|transformers|transformers-4bit|openai|mlx|mock)")
    p_pred.add_argument("--json", action="store_true")
    p_pred.add_argument("--output", help="JSON riport mentése fájlba")
    p_pred.set_defaults(func=_cmd_predict)

    p_srv = sub.add_parser("serve", help="FastAPI szerver + webes labor indítása")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8420)
    p_srv.add_argument("--backend", help="Backend felülbírálása")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
