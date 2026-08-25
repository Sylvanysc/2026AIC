"""Unified command-line interface for the tested competition workflow."""

import argparse
from collections.abc import Sequence

from .dataset import validate_test_data, validate_training_data
from .predict import predict_directory
from .split import make_split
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aic-uav")
    commands = parser.add_subparsers(dest="command", required=True)

    validate = commands.add_parser("validate-data")
    validate.add_argument("train_root")
    validate.add_argument("test_dir")
    _add_size(validate)

    split = commands.add_parser("make-split")
    split.add_argument("data_root")
    split.add_argument("output_dir")
    split.add_argument("--val-ratio", type=float, default=0.15)
    split.add_argument("--seed", type=int, default=2026)

    train = commands.add_parser("train")
    train.add_argument("config")
    train.add_argument("--work-dir")
    train.add_argument("--resume", action="store_true", default=None)

    predict = commands.add_parser("predict")
    predict.add_argument("config")
    predict.add_argument("checkpoint")
    predict.add_argument("image_dir")
    predict.add_argument("output_dir")
    predict.add_argument("--device", default="cuda:0")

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
        return make_split(args.data_root, args.output_dir, args.val_ratio, args.seed)
    if args.command == "train":
        options = {
            key: value
            for key, value in {"work_dir": args.work_dir, "resume": args.resume}.items()
            if value is not None
        }
        return run_training(args.config, options)
    if args.command == "predict":
        return predict_directory(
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
