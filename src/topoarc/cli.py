from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="s-radiomics")
    subparsers = parser.add_subparsers(dest="command", required=True)

    radiomics_parser = subparsers.add_parser("radiomics")
    radiomics_parser.add_argument("--images", required=True)
    radiomics_parser.add_argument("--masks", required=True)
    radiomics_parser.add_argument("--output", required=True)
    radiomics_parser.add_argument("--yaml", required=True)
    radiomics_parser.add_argument("--name", default="LARC.csv")

    hessian_parser = subparsers.add_parser("hessian")
    hessian_parser.add_argument("--images", required=True)
    hessian_parser.add_argument("--masks", required=True)
    hessian_parser.add_argument("--output", required=True)

    topology_parser = subparsers.add_parser("topology")
    topology_parser.add_argument("--input", required=True)
    topology_parser.add_argument("--output", required=True)
    topology_parser.add_argument("--pattern", default="*.nii.gz")

    cv_parser = subparsers.add_parser("fivefold")
    cv_parser.add_argument("--train-csv", required=True)
    cv_parser.add_argument("--output-model", default="best_model.joblib")
    cv_parser.add_argument("--output-csv", default="five_fold_results.csv")
    cv_parser.add_argument("--target-col", default="PCR")
    cv_parser.add_argument("--id-col", default="ID")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "radiomics":
        from .radiomics import extract_radiomics_batch

        extract_radiomics_batch(args.images, args.masks, args.output, args.yaml, output_name=args.name)
    elif args.command == "hessian":
        from .hessian import extract_features_batch

        extract_features_batch(args.images, args.masks, args.output)
    elif args.command == "topology":
        from .topology import process_folder

        process_folder(args.input, args.output, file_pattern=args.pattern)
    elif args.command == "fivefold":
        from .modeling import run_five_fold_cv

        run_five_fold_cv(
            train_csv=args.train_csv,
            output_model=args.output_model,
            output_csv=args.output_csv,
            target_col=args.target_col,
            id_col=args.id_col,
        )
