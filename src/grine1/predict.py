"""Command line prediction entry point."""

from __future__ import annotations

import argparse

from . import MODEL_NAME
from .data import load_stage, read_gene_panel, save_prediction
from .solver import SolverConfig, predict, predict_global_residual


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict Task 2 expression and 3D coordinates with Grine1")
    parser.add_argument("--setting", required=True, choices=("embryo_interp", "heart_interp", "heart_extrap"))
    parser.add_argument("--earlier", required=True, help="Earlier released .h5ad stage")
    parser.add_argument("--later", required=True, help="Later released .h5ad stage")
    parser.add_argument("--earlier-time", required=True, type=float, help="Numeric embryonic day, e.g. 7.25")
    parser.add_argument("--later-time", required=True, type=float)
    parser.add_argument("--target-time", required=True, type=float)
    parser.add_argument("--genes", required=True, help="Official ordered board .genes.txt panel")
    parser.add_argument("--output", required=True, help="Destination .h5ad")
    parser.add_argument("--max-cells", type=int, default=1500)
    parser.add_argument("--geometry-weight", type=float, default=0.65)
    parser.add_argument("--entropy", type=float, default=0.05)
    parser.add_argument("--method", choices=("joint_ot", "global_residual"), default="joint_ot")
    parser.add_argument("--residual-strength", type=float, default=0.0, help="Global-residual gate in [0, 1]")
    parser.add_argument("--z-spacing", type=float, default=14.0, help="Target section spacing; use 0 to disable rescaling")
    parser.add_argument("--extrapolation-damping", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--extrapolate", action="store_true", help="Project velocity forward from the later stage")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.setting == "heart_extrap" and not args.extrapolate:
        raise SystemExit("heart_extrap requires --extrapolate")
    if args.setting != "heart_extrap" and args.extrapolate:
        raise SystemExit("--extrapolate is only valid for heart_extrap")
    genes = read_gene_panel(args.genes)
    earlier = load_stage(args.earlier, args.earlier_time, genes)
    later = load_stage(args.later, args.later_time, genes)
    config = SolverConfig(
        geometry_weight=args.geometry_weight,
        entropy=args.entropy,
        z_spacing=args.z_spacing if args.z_spacing > 0 else None,
        extrapolation_damping=args.extrapolation_damping,
        seed=args.seed,
    )
    if args.method == "global_residual":
        expression, coordinates = predict_global_residual(
            earlier,
            later,
            args.target_time,
            strength=args.residual_strength,
            z_spacing=config.z_spacing,
        )
    else:
        expression, coordinates = predict(
            earlier,
            later,
            args.target_time,
            config=config,
            max_cells=args.max_cells,
            extrapolate=args.extrapolate,
        )
    save_prediction(
        args.output,
        expression,
        coordinates,
        genes,
        model=MODEL_NAME,
        setting=args.setting,
        target_time=args.target_time,
        max_cells=args.max_cells,
        selection_seed=args.seed,
    )
    print(f"Wrote {min(len(expression), args.max_cells):,} cells x {len(genes)} genes to {args.output}")


if __name__ == "__main__":
    main()

