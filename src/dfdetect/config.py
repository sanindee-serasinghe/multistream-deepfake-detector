"""Run configuration: dataclass defaults, YAML, environment, then CLI flags.

Defaults are the evaluated run: seed 42, 5 epochs, 1 fps, 200 videos per
class, 224 crops, batch 32, AdamW learning rate 1e-4. Later layers override
earlier ones, and a blank environment variable does not count as set.

``DFD_EPOCHS`` sets ``epochs`` for whichever command is running. The legacy
scripts only read that variable in the spatial trainer; temporal and ring
were fixed at 5. All three evaluated runs used 5, so one field matches
those results. Set ``--epochs`` on a single command to train one stream
for a different count.
"""

from __future__ import annotations

import os
import random
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

from dfdetect.streams import Stream, get_stream

DEFAULT_CONFIG_NAME = Path("configs") / "default.yaml"

_ENV_FIELDS = {
    "DFD_DATA_ROOT": "data_root",
    "DFD_OUTPUT_ROOT": "output_root",
    "DFD_MODELS_DIR": "models_dir",
    "DFD_REAL_DIR": "real_dir",
    "DFD_FAKE_DIR": "fake_dir",
    "DFD_TEMPORAL_DIR": "temporal_dir",
    "DFD_BG_DIR": "bg_dir",
    "DFD_EPOCHS": "epochs",
}

_PATH_FIELDS = {
    "data_root",
    "output_root",
    "models_dir",
    "real_dir",
    "fake_dir",
    "temporal_dir",
    "bg_dir",
}
_INT_FIELDS = {
    "seed",
    "epochs",
    "batch_size",
    "img_size",
    "resize_size",
    "num_workers",
    "max_videos_per_class",
}
_FLOAT_FIELDS = {"lr", "fps_sample", "ring_scale", "face_mask_scale"}
_BOOL_FIELDS = {"force_reextract_bg", "force_reextract_flow", "pretrained"}


def _field_names() -> set[str]:
    return {item.name for item in fields(Config)}


@dataclass
class Config:
    """Paths and hyperparameters for extract, train, eval, and fuse."""

    seed: int = 42
    epochs: int = 5
    batch_size: int = 32
    lr: float = 1e-4
    fps_sample: float = 1.0
    img_size: int = 224
    resize_size: int = 256
    max_videos_per_class: int | None = 200
    split_ratio: tuple[float, float, float] = (0.70, 0.15, 0.15)
    ring_scale: float = 1.6
    face_mask_scale: float = 1.05
    force_reextract_bg: bool = False
    force_reextract_flow: bool = False
    pretrained: bool = True
    num_workers: int = 2
    data_root: Path = Path("./data")
    temporal_dir: Path = Path("./data_temporal")
    bg_dir: Path = Path("./data_bg_ring")
    real_dir: Path = Path("./raw/DFD_original_sequences")
    fake_dir: Path = Path("./raw/DFD_manipulated_sequences/DFD_manipulated_sequences")
    models_dir: Path = Path("./models")
    output_root: Path = Path("./outputs")

    def output_dir(self, legacy_name: str) -> Path:
        """Where one legacy script wrote metrics.

        ``outputs`` follows ``output_root``. Any other historical name
        (``outputs_temporal``, and so on) stays a relative directory when
        ``output_root`` is the default ``./outputs``. Set ``output_root``
        and those folders become subdirectories of it.
        """
        if legacy_name == "outputs":
            return self.output_root
        if os.path.normpath(self.output_root) == os.path.normpath("./outputs"):
            return Path(legacy_name)
        return self.output_root / legacy_name

    def image_root(self, stream: str | Stream) -> Path:
        spec = stream if isinstance(stream, Stream) else get_stream(stream)
        if spec.name == "spatial":
            return self.data_root
        if spec.name == "temporal":
            return self.temporal_dir
        return self.bg_dir

    def split_dir(self, stream: str | Stream, split: str) -> Path:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {split!r}. Expected train, val, or test.")
        return self.image_root(stream) / split

    def checkpoint_path(self, stream: str | Stream) -> Path:
        spec = stream if isinstance(stream, Stream) else get_stream(stream)
        return self.models_dir / spec.checkpoint_name


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch the way ``legacy/src/config.py`` does."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device() -> Any:
    """CUDA when this process can see a GPU, otherwise CPU."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(
    path: Path | None = None,
    *,
    cli: Mapping[str, Any] | None = None,
    use_default_file: bool = True,
) -> Config:
    """Build a config: defaults, then YAML, then env vars, then CLI flags.

    ``path`` is the YAML file from ``--config``. When it is omitted and
    ``use_default_file`` is set, ``configs/default.yaml`` is read if that
    file exists in the working directory. A missing explicit path is an
    error. Unknown YAML keys are an error.
    """
    raw: dict[str, Any] = {}
    chosen = path
    if chosen is None and use_default_file and DEFAULT_CONFIG_NAME.is_file():
        chosen = DEFAULT_CONFIG_NAME
    if path is not None and not Path(path).is_file():
        raise FileNotFoundError(
            f"Config file not found: {path}. Pass --config with a YAML file, "
            "or run from the repository root so configs/default.yaml is visible."
        )
    if chosen is not None:
        loaded = yaml.safe_load(Path(chosen).read_text(encoding="utf-8"))
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Config file must be a mapping of settings: {chosen}")
        unknown = sorted(set(loaded) - _field_names())
        if unknown:
            raise ValueError(
                "Unknown config keys: "
                + ", ".join(unknown)
                + ". See configs/default.yaml for the supported names."
            )
        raw.update(loaded)

    for env_name, field_name in _ENV_FIELDS.items():
        value = os.environ.get(env_name, "").strip()
        if value:
            raw[field_name] = value

    if cli:
        for key, value in cli.items():
            if value is not None:
                raw[key] = value

    return Config(**_normalize(raw))


def _normalize(raw: Mapping[str, Any]) -> dict[str, Any]:
    known = _field_names()
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError("Unknown config keys: " + ", ".join(unknown))
    out: dict[str, Any] = {}
    for key, value in raw.items():
        out[key] = _coerce(key, value)
    _validate(out)
    return out


def _coerce(key: str, value: Any) -> Any:
    if key in _PATH_FIELDS:
        return Path(str(value)).expanduser()
    if key == "max_videos_per_class":
        if value is None or value == "":
            return None
        return _as_int(key, value)
    if key in _INT_FIELDS:
        return _as_int(key, value)
    if key in _FLOAT_FIELDS:
        try:
            return float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be a number, got {value!r}.") from exc
    if key in _BOOL_FIELDS:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"1", "true", "yes", "on"}:
                return True
            if lowered in {"0", "false", "no", "off"}:
                return False
        raise ValueError(f"{key} must be true or false, got {value!r}.")
    if key == "split_ratio":
        if isinstance(value, str):
            parts = [part.strip() for part in value.split(",")]
        else:
            try:
                parts = list(value)
            except TypeError as exc:
                raise ValueError(f"split_ratio must be three numbers, got {value!r}.") from exc
        if len(parts) != 3:
            raise ValueError(f"split_ratio must be three numbers, got {value!r}.")
        try:
            return (float(parts[0]), float(parts[1]), float(parts[2]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"split_ratio must be three numbers, got {value!r}.") from exc
    return value


def _as_int(key: str, value: Any) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{key} must be an integer, got {value!r}.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{key} must be an integer, got {value!r}.")
        return int(value)
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer, got {value!r}.") from exc
    if not number.is_integer():
        raise ValueError(f"{key} must be an integer, got {value!r}.")
    return int(number)


def _validate(values: Mapping[str, Any]) -> None:
    if "epochs" in values and values["epochs"] < 1:
        raise ValueError("epochs must be at least 1.")
    if "batch_size" in values and values["batch_size"] < 1:
        raise ValueError("batch_size must be at least 1.")
    if "img_size" in values and values["img_size"] < 1:
        raise ValueError("img_size must be at least 1.")
    if "resize_size" in values and values["resize_size"] < 1:
        raise ValueError("resize_size must be at least 1.")
    if "num_workers" in values and values["num_workers"] < 0:
        raise ValueError("num_workers must be 0 or greater.")
    if "seed" in values and values["seed"] < 0:
        raise ValueError("seed must be 0 or greater.")
    if "lr" in values and values["lr"] <= 0:
        raise ValueError("lr must be positive.")
    if "fps_sample" in values and values["fps_sample"] <= 0:
        raise ValueError("fps_sample must be positive.")
    if (
        "max_videos_per_class" in values
        and values["max_videos_per_class"] is not None
        and values["max_videos_per_class"] < 0
    ):
        raise ValueError("max_videos_per_class must be 0 or greater, or null for no cap.")
    if "split_ratio" in values:
        ratio = values["split_ratio"]
        if any(part < 0 for part in ratio):
            raise ValueError(f"split_ratio values must be non-negative, got {ratio}.")
