"""Command line: ``dfdetect extract|train|eval|fuse``.

Overrides apply in this order: dataclass defaults, YAML (``--config``, or
``configs/default.yaml`` when it is in the working directory), environment
variables (``DFD_DATA_ROOT``, ``DFD_MODELS_DIR``, ``DFD_OUTPUT_ROOT``,
``DFD_EPOCHS``, and the other ``DFD_*`` path variables), then flags.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dfdetect.config import load_config

_EXTRACT_HELP = {
    "faces": "Face crops for the spatial stream (needs the extract extra).",
    "rings": "Background rings with the face masked out (needs the extract extra).",
    "flow": "Optical-flow magnitude images for the temporal stream.",
}
_TRAIN_HELP = {
    "spatial": "EfficientNet-B0 on face crops.",
    "temporal": "ResNet-18 on optical-flow images.",
    "ring": "ResNet-18 on background rings.",
}


def main(argv: list[str] | None = None) -> None:
    """Entry point for the ``dfdetect`` script and ``python -m dfdetect``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, cli=_cli_overrides(args))
        _dispatch(args, cfg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dfdetect",
        description=(
            "Train and evaluate the three-stream deepfake detector "
            "(spatial, temporal, background). The DeepFakeDetection dataset "
            "is not included; point DFD_REAL_DIR and DFD_FAKE_DIR at a copy you obtained."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    extract = commands.add_parser("extract", help="Build image folders from videos.")
    extract_targets = extract.add_subparsers(dest="target", required=True)
    for name, help_text in _EXTRACT_HELP.items():
        target = extract_targets.add_parser(name, help=help_text)
        _add_common(target)
        target.add_argument(
            "--force",
            action="store_true",
            help="Re-extract rings or flow even when the output folder already has images.",
        )

    train = commands.add_parser("train", help="Train one stream.")
    train_streams = train.add_subparsers(dest="stream", required=True)
    for name, help_text in _TRAIN_HELP.items():
        stream = train_streams.add_parser(name, help=help_text)
        _add_common(stream)

    evaluate = commands.add_parser("eval", help="Frame-level test metrics for one stream.")
    eval_streams = evaluate.add_subparsers(dest="stream", required=True)
    for name, help_text in _TRAIN_HELP.items():
        stream = eval_streams.add_parser(name, help=help_text)
        _add_common(stream)

    fuse = commands.add_parser(
        "fuse",
        help=(
            "Video-level triple late fusion (mean frame probability per stream, "
            "weights tuned on validation F1)."
        ),
    )
    _add_common(fuse)
    return parser


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML settings. Defaults to configs/default.yaml when that file exists.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs (default 5).")
    parser.add_argument("--batch-size", type=int, default=None, dest="batch_size")
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="AdamW learning rate (default 1e-4).",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None, dest="num_workers")
    parser.add_argument("--data-root", type=Path, default=None, dest="data_root")
    parser.add_argument("--temporal-dir", type=Path, default=None, dest="temporal_dir")
    parser.add_argument("--bg-dir", type=Path, default=None, dest="bg_dir")
    parser.add_argument("--real-dir", type=Path, default=None, dest="real_dir")
    parser.add_argument("--fake-dir", type=Path, default=None, dest="fake_dir")
    parser.add_argument("--models-dir", type=Path, default=None, dest="models_dir")
    parser.add_argument("--output-root", type=Path, default=None, dest="output_root")
    parser.add_argument(
        "--pretrained",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="ImageNet initialisation. Default on. --no-pretrained skips the weight download.",
    )


def _cli_overrides(args: argparse.Namespace) -> dict:
    keys = (
        "epochs",
        "batch_size",
        "lr",
        "seed",
        "num_workers",
        "data_root",
        "temporal_dir",
        "bg_dir",
        "real_dir",
        "fake_dir",
        "models_dir",
        "output_root",
        "pretrained",
    )
    return {key: getattr(args, key) for key in keys if getattr(args, key, None) is not None}


def _dispatch(args: argparse.Namespace, cfg) -> None:
    if args.command == "extract":
        from dfdetect.data.extract import extract_stream

        extract_stream(cfg, args.target, force=bool(args.force))
        return
    if args.command == "train":
        from dfdetect.train.loop import train_stream

        train_stream(cfg, args.stream)
        return
    if args.command == "eval":
        from dfdetect.eval.run import evaluate_stream

        evaluate_stream(cfg, args.stream)
        return
    if args.command == "fuse":
        from dfdetect.eval.fusion import fuse

        fuse(cfg)
        return
    raise ValueError(f"Unknown command {args.command!r}.")
