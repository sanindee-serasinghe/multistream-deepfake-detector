"""Defaults and environment overrides for legacy/src/config.py."""

from __future__ import annotations

import importlib
import os
import sys

import pytest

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


def _norm(path: object) -> str:
    return os.path.normpath(os.fspath(path))


def _load(monkeypatch: pytest.MonkeyPatch, **env: str):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    sys.modules.pop("config", None)
    return importlib.import_module("config")


def test_defaults_are_relative(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _load(monkeypatch)

    assert _norm(cfg.OUT_DATA_DIR) == _norm("./data")
    assert _norm(cfg.OUT_TEMPORAL_DIR) == _norm("./data_temporal")
    assert _norm(cfg.OUT_BG_DIR) == _norm("./data_bg_ring")
    assert _norm(cfg.REAL_DIR) == _norm("./raw/DFD_original_sequences")
    assert _norm(cfg.FAKE_DIR) == _norm(
        "./raw/DFD_manipulated_sequences/DFD_manipulated_sequences"
    )
    assert _norm(cfg.MODELS_DIR) == _norm("./models")
    assert _norm(cfg.OUTPUT_ROOT) == _norm("./outputs")
    assert cfg.EPOCHS == 5

    assert _norm(cfg.TRAIN_DIR) == _norm("./data/train")
    assert _norm(cfg.VAL_DIR) == _norm("./data/val")
    assert _norm(cfg.TEST_DIR) == _norm("./data/test")
    assert _norm(cfg.TEMPORAL_TRAIN_DIR) == _norm("./data_temporal/train")
    assert _norm(cfg.BG_TEST_DIR) == _norm("./data_bg_ring/test")
    assert _norm(cfg.output_dir("outputs")) == _norm("./outputs")
    assert _norm(cfg.output_dir("outputs_temporal")) == _norm("outputs_temporal")

    for value in (
        cfg.REAL_DIR,
        cfg.FAKE_DIR,
        cfg.OUT_DATA_DIR,
        cfg.OUT_TEMPORAL_DIR,
        cfg.OUT_BG_DIR,
        cfg.TRAIN_DIR,
    ):
        assert "/content" not in value
        assert "MyDrive" not in value
        assert not os.path.isabs(value)


def test_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    data = tmp_path / "crops"
    models = tmp_path / "weights"
    outputs = tmp_path / "runs"
    cfg = _load(
        monkeypatch,
        DFD_DATA_ROOT=str(data),
        DFD_MODELS_DIR=str(models),
        DFD_OUTPUT_ROOT=str(outputs),
        DFD_REAL_DIR=str(tmp_path / "real"),
        DFD_FAKE_DIR=str(tmp_path / "fake"),
        DFD_TEMPORAL_DIR=str(tmp_path / "flow"),
        DFD_BG_DIR=str(tmp_path / "rings"),
        DFD_EPOCHS="7",
    )

    assert _norm(cfg.OUT_DATA_DIR) == _norm(data)
    assert _norm(cfg.TRAIN_DIR) == _norm(data / "train")
    assert _norm(cfg.REAL_DIR) == _norm(tmp_path / "real")
    assert _norm(cfg.FAKE_DIR) == _norm(tmp_path / "fake")
    assert _norm(cfg.OUT_TEMPORAL_DIR) == _norm(tmp_path / "flow")
    assert _norm(cfg.TEMPORAL_VAL_DIR) == _norm(tmp_path / "flow" / "val")
    assert _norm(cfg.OUT_BG_DIR) == _norm(tmp_path / "rings")
    assert _norm(cfg.BG_TRAIN_DIR) == _norm(tmp_path / "rings" / "train")
    assert _norm(cfg.MODELS_DIR) == _norm(models)
    assert _norm(cfg.OUTPUT_ROOT) == _norm(outputs)
    assert _norm(cfg.output_dir("outputs")) == _norm(outputs)
    assert _norm(cfg.output_dir("outputs_temporal")) == _norm(outputs / "outputs_temporal")
    assert cfg.EPOCHS == 7


def test_blank_env_uses_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _load(monkeypatch, DFD_DATA_ROOT="  ", DFD_EPOCHS="", DFD_MODELS_DIR=" ")

    assert _norm(cfg.OUT_DATA_DIR) == _norm("./data")
    assert _norm(cfg.MODELS_DIR) == _norm("./models")
    assert cfg.EPOCHS == 5
