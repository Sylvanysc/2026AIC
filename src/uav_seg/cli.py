"""Unified command-line interface for the tested competition workflow."""

import argparse
from collections.abc import Sequence

from .dataset import validate_test_data, validate_training_data
from .predict import predict_directory, predict_directory_tta
from .split import make_split, validate_split
from .submission import package_submission, validate_submission
from .train import run_training


def _add_size(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--size",
        nargs=2,
        type=int,
        default=(1024, 1024),
        metavar=("WIDTH", "HEIGHT"),
    )


def _smoke_iterations(value: str) -> int:
    iterations = int(value)
    if not 5 <= iterations <= 20:
        raise argparse.ArgumentTypeError("smoke iterations must be between 5 and 20")
    return iterations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="uav-seg")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-data")
    validate.add_argument("train_root")
    validate.add_argument("test_dir")
    _add_size(validate)

    validate_shared = commands.add_parser("validate-split")
    validate_shared.add_argument("data_root")
    validate_shared.add_argument("split_dir")
    validate_shared.add_argument("--groups-file")

    split = commands.add_parser("make-split")
    split.add_argument("data_root")
    split.add_argument("output_dir")
    split.add_argument("--val-ratio", type=float, default=0.15)
    split.add_argument("--seed", type=int, default=2026)
    split.add_argument("--allow-ungrouped", action="store_true")

    train = commands.add_parser("train")
    train.add_argument("config")
    train.add_argument("--work-dir")
    train.add_argument("--resume", action="store_true", default=None)
    train.add_argument("--smoke-iters", type=_smoke_iterations)

    predict = commands.add_parser("predict")
    predict.add_argument("config")
    predict.add_argument("checkpoint")
    predict.add_argument("image_dir")
    predict.add_argument("output_dir")
    predict.add_argument("--device", default="cuda:0")

    predict_tta = commands.add_parser("predict-tta")
    predict_tta.add_argument("config")
    predict_tta.add_argument("checkpoint")
    predict_tta.add_argument("image_dir")
    predict_tta.add_argument("output_dir")
    predict_tta.add_argument("--device", default="cuda:0")

    check = commands.add_parser("validate-submission")
    check.add_argument("test_dir")
    check.add_argument("prediction_dir")
    _add_size(check)

    package = commands.add_parser("package")
    package.add_argument("test_dir")
    package.add_argument("prediction_dir")
    package.add_argument("output_zip")
    _add_size(package)
    return parser


def _dispatch(args: argparse.Namespace) -> object:
    size = tuple(args.size) if hasattr(args, "size") else None
    if args.command == "validate-data":
        train = validate_training_data(args.train_root, size)
        test = validate_test_data(args.test_dir, size)
        return {"train": train.image_count, "test": test.image_count}
    if args.command == "make-split":
        if not args.allow_ungrouped:
            raise ValueError(
                "ungrouped split is provisional; pass --allow-ungrouped to acknowledge"
            )
        return make_split(args.data_root, args.output_dir, args.val_ratio, args.seed)
    if args.command == "validate-split":
        return validate_split(
            args.data_root,
            args.split_dir,
            groups_file=args.groups_file,
        )
    if args.command == "train":
        if args.smoke_iters is not None and args.work_dir is None:
            raise ValueError("--work-dir is required for a smoke run")
        options = {
            key: value
            for key, value in {"work_dir": args.work_dir, "resume": args.resume}.items()
            if value is not None
        }
        if args.smoke_iters is not None:
            options.update(
                {
                    "train_cfg.max_iters": args.smoke_iters,
                    "train_cfg.val_interval": args.smoke_iters,
                    "default_hooks.checkpoint.interval": args.smoke_iters,
                }
            )
        return run_training(args.config, options)
    if args.command == "predict":
        return predict_directory(
            args.config,
            args.checkpoint,
            args.image_dir,
            args.output_dir,
            device=args.device,
        )
    if args.command == "predict-tta":
        return predict_directory_tta(
            args.config,
            args.checkpoint,
            args.image_dir,
            args.output_dir,
            device=args.device,
        )
    if args.command == "validate-submission":
        return validate_submission(args.test_dir, args.prediction_dir, size)
    return package_submission(args.test_dir, args.prediction_dir, args.output_zip, size)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = _dispatch(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(result)
    return 0
