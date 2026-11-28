"""CPU smoke test of the dfdetect command. No pretrained download, no dataset.

A few 16x16 JPEGs stand in for face crops. One epoch of EfficientNet-B0
with ``--no-pretrained`` must finish quickly and write a checkpoint the
eval command can score.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
_ENV_KEYS = (
    "DFD_DATA_ROOT",
    "DFD_OUTPUT_ROOT",
    "DFD_MODELS_DIR",
    "DFD_REAL_DIR",
    "DFD_FAKE_DIR",
    "DFD_TEMPORAL_DIR",
    "DFD_BG_DIR",
    "DFD_EPOCHS",
)


def _jpeg(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color).save(path, quality=95)


def _dataset(root: Path) -> None:
    colors = {"real": (0, 180, 0), "fake": (180, 0, 0)}
    plan = {
        "train": {"real": ("a_f000000.jpg", "a_f000001.jpg"), "fake": ("b_f000000.jpg", "b_f000001.jpg")},
        "val": {"real": ("c_f000000.jpg",), "fake": ("d_f000000.jpg",)},
        "test": {"real": ("e_f000000.jpg",), "fake": ("f_f000000.jpg",)},
    }
    for split, labels in plan.items():
        for label, names in labels.items():
            for name in names:
                _jpeg(root / split / label / "faces" / name, colors[label])


def _command() -> tuple[list[str], dict[str, str]]:
    env = os.environ.copy()
    for key in _ENV_KEYS:
        env.pop(key, None)
    env["MPLBACKEND"] = "Agg"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    script = shutil.which("dfdetect")
    if script:
        return [script], env
    env["PYTHONPATH"] = str(_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return [sys.executable, "-m", "dfdetect"], env


def _run(argv: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        argv,
        cwd=_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"{argv} failed with {completed.returncode}\n{completed.stdout}\n{completed.stderr}"
        )
    return completed


def test_train_and_eval_spatial_on_synthetic_images(tmp_path: Path) -> None:
    data = tmp_path / "data"
    models = tmp_path / "models"
    outputs = tmp_path / "outputs"
    _dataset(data)
    config = tmp_path / "smoke.yaml"
    config.write_text(
        "\n".join(
            [
                f"data_root: {data}",
                f"models_dir: {models}",
                f"output_root: {outputs}",
                "epochs: 1",
                "batch_size: 2",
                "num_workers: 0",
                "pretrained: false",
                "lr: 0.0001",
                "seed: 42",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    command, env = _command()
    _run(command + ["train", "spatial", "--config", str(config), "--epochs", "1", "--no-pretrained"], env)
    checkpoint = models / "baseline_best.pt"
    assert checkpoint.is_file()
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert loaded["backbone"] == "efficientnet_b0"
    assert loaded["epoch"] == 1
    assert "model_state_dict" in loaded
    assert loaded["best_val_f1"] >= 0

    _run(command + ["eval", "spatial", "--config", str(config)], env)
    metrics_path = outputs / "metrics.json"
    assert metrics_path.is_file()
    assert (outputs / "confusion_matrix.png").is_file()
    assert (outputs / "roc_curve.png").is_file()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["num_samples"] == 2
    assert set(metrics) >= {"accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"}
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_console_script_points_at_cli_main() -> None:
    text = (_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dfdetect = "dfdetect.cli:main"' in text
    script = shutil.which("dfdetect")
    if script is None:
        pytest.skip("dfdetect is not installed in this environment")
    completed = subprocess.run([script, "--help"], check=False, capture_output=True, text=True, timeout=30)
    assert completed.returncode == 0
    assert "fuse" in completed.stdout
