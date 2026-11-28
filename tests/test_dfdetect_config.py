"""Defaults, YAML, environment, and CLI precedence for dfdetect config."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from dfdetect.cli import main
from dfdetect.config import Config, load_config

_ROOT = Path(__file__).resolve().parents[1]


def test_defaults_match_the_evaluated_run() -> None:
    cfg = Config()

    assert cfg.seed == 42
    assert cfg.epochs == 5
    assert cfg.batch_size == 32
    assert cfg.lr == pytest.approx(1e-4)
    assert cfg.fps_sample == 1
    assert cfg.img_size == 224
    assert cfg.resize_size == 256
    assert cfg.max_videos_per_class == 200
    assert cfg.split_ratio == (0.70, 0.15, 0.15)
    assert cfg.ring_scale == pytest.approx(1.6)
    assert cfg.face_mask_scale == pytest.approx(1.05)
    assert cfg.pretrained is True
    assert os.path.normpath(cfg.data_root) == os.path.normpath("./data")
    assert os.path.normpath(cfg.temporal_dir) == os.path.normpath("./data_temporal")
    assert os.path.normpath(cfg.bg_dir) == os.path.normpath("./data_bg_ring")
    assert os.path.normpath(cfg.models_dir) == os.path.normpath("./models")
    assert os.path.normpath(cfg.output_dir("outputs")) == os.path.normpath("./outputs")
    assert os.path.normpath(cfg.output_dir("outputs_temporal")) == os.path.normpath("outputs_temporal")
    assert cfg.checkpoint_path("spatial").name == "baseline_best.pt"
    assert cfg.checkpoint_path("temporal").name == "temporal_best.pt"
    assert cfg.checkpoint_path("ring").name == "bg_ring_best.pt"


def test_output_dir_nests_when_the_root_is_not_the_default(tmp_path: Path) -> None:
    cfg = Config(output_root=tmp_path)
    assert cfg.output_dir("outputs") == tmp_path
    assert cfg.output_dir("outputs_fusion_triple") == tmp_path / "outputs_fusion_triple"


def test_default_yaml_matches_dataclass_defaults() -> None:
    cfg = load_config(_ROOT / "configs" / "default.yaml")
    plain = Config()

    assert cfg.seed == plain.seed
    assert cfg.epochs == plain.epochs
    assert cfg.batch_size == plain.batch_size
    assert cfg.lr == pytest.approx(plain.lr)
    assert cfg.fps_sample == plain.fps_sample
    assert cfg.img_size == plain.img_size
    assert cfg.max_videos_per_class == plain.max_videos_per_class
    assert cfg.split_ratio == plain.split_ratio
    assert cfg.pretrained is True
    assert os.path.normpath(cfg.real_dir) == os.path.normpath(plain.real_dir)
    assert os.path.normpath(cfg.fake_dir) == os.path.normpath(plain.fake_dir)


def test_env_overrides_yaml_and_cli_overrides_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("DFD_EPOCHS", raising=False)
    monkeypatch.delenv("DFD_DATA_ROOT", raising=False)
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text("epochs: 9\ndata_root: ./from-yaml\npretrained: true\n", encoding="utf-8")

    from_yaml = load_config(yaml_path)
    assert from_yaml.epochs == 9
    assert os.path.normpath(from_yaml.data_root) == os.path.normpath("./from-yaml")

    monkeypatch.setenv("DFD_EPOCHS", "4")
    monkeypatch.setenv("DFD_DATA_ROOT", str(tmp_path / "from-env"))
    from_env = load_config(yaml_path)
    assert from_env.epochs == 4
    assert from_env.data_root == tmp_path / "from-env"

    from_cli = load_config(yaml_path, cli={"epochs": 1, "pretrained": False})
    assert from_cli.epochs == 1
    assert from_cli.data_root == tmp_path / "from-env"
    assert from_cli.pretrained is False


def test_blank_env_does_not_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DFD_EPOCHS", "   ")
    monkeypatch.setenv("DFD_MODELS_DIR", " ")
    cfg = load_config(use_default_file=False)
    assert cfg.epochs == 5
    assert os.path.normpath(cfg.models_dir) == os.path.normpath("./models")


def test_unknown_key_and_missing_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("epochs: 2\nnot_a_setting: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not_a_setting"):
        load_config(bad)
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(tmp_path / "missing.yaml")


def test_help_lists_the_four_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for name in ("extract", "train", "eval", "fuse"):
        assert name in out

    for argv in (
        ["extract", "--help"],
        ["extract", "faces", "--help"],
        ["train", "spatial", "--help"],
        ["eval", "temporal", "--help"],
        ["fuse", "--help"],
    ):
        with pytest.raises(SystemExit) as exc:
            main(argv)
        assert exc.value.code == 0


def test_missing_video_dir_is_a_clear_error(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "extract",
                "flow",
                "--real-dir",
                str(tmp_path / "no-such-real"),
                "--fake-dir",
                str(tmp_path / "no-such-fake"),
            ]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "does not exist" in err
    assert "DFD_REAL_DIR" in err


def test_missing_image_folder_is_a_clear_error(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "train",
                "spatial",
                "--epochs",
                "1",
                "--no-pretrained",
                "--num-workers",
                "0",
                "--data-root",
                str(tmp_path / "crops"),
            ]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "not found" in err
    assert "dfdetect extract faces" in err
