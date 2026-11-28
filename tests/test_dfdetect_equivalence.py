"""The package matches legacy/src on synthetic inputs.

Not covered here, and not claimed: bit-exact training loss (ImageNet init,
dropout, and dataloader workers), BlazeFace boxes versus the Colab
mediapipe 0.10.14 graph, the two-stream fusion in eval_fusion_late.py, and
the video-level temporal classifier in eval_temporal_video_level.py /
eval_fusion_triple_video_temporal.py. Those two fusion scripts have no
dfdetect command. Actor overlap between a fake and its source real video
is also untested, same as the legacy split tests.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from dfdetect.config import Config
from dfdetect.data.ids import normalize_video_id as package_video_id
from dfdetect.data.ids import split_videos as package_split
from dfdetect.data.transforms import eval_transforms as package_eval_tfms
from dfdetect.data.transforms import train_transforms as package_train_tfms
from dfdetect.eval.aggregate import infer_video_scores as package_aggregate
from dfdetect.eval.fusion import fuse_three as package_fuse
from dfdetect.eval.fusion import tune_weights as package_tune
from dfdetect.eval.fusion import weight_grid as package_grid
from dfdetect.eval.metrics import compute_metrics as package_metrics
from dfdetect.models.checkpoint import load_checkpoint as package_load
from dfdetect.models.checkpoint import load_weights
from dfdetect.models.factory import build_model


def _names(split_map: dict[str, list[Path]]) -> dict[str, list[str]]:
    return {split: [path.name for path in group] for split, group in split_map.items()}


def test_split_matches_legacy_for_the_same_seed_and_list() -> None:
    from data_utils import split_videos as legacy_split

    videos = [Path(f"clip_{i:03d}.mp4") for i in range(50)]
    videos += [Path(f"{i:02d}__kitchen_pan.mp4") for i in range(17)]
    for seed, cap in ((42, 200), (42, 10), (7, None), (42, 0)):
        left = _names(legacy_split(videos, seed=seed, max_videos=cap))
        right = _names(package_split(videos, seed=seed, max_videos=cap))
        assert left == right


def test_video_ids_match_legacy() -> None:
    from data_utils import normalize_video_id as legacy_video_id

    names = [
        "vid_2024_f000001",
        "vid_2024_f000001.jpg",
        "15_07__walking_down_indoor_hall_disgust__NYPO7U50_f001056.jpg",
        "01__kitchen_pan_000120.jpg",
        "01__kitchen_pan_f000120.JPG",
        "01__kitchen_pan_00120",
        "clip_f12",
        "abc_f000001_tail",
        "/tmp/crops/01__kitchen_pan_f000120.png",
    ]
    for name in names:
        assert package_video_id(name) == legacy_video_id(name)


def test_metrics_match_legacy() -> None:
    from metrics import compute_metrics as legacy_metrics

    cases = [
        (np.array([0, 0, 1, 1, 1, 0]), np.array([0.1, 0.6, 0.7, 0.2, 0.9, 0.4])),
        (np.array([0, 1, 0, 1]), np.array([0.1, 0.5, 0.49, 1.0])),
        (np.array([1, 1, 1]), np.array([0.2, 0.8, 0.6])),
        (np.array([0, 0]), np.array([0.2, 0.8])),
    ]
    for labels, probs in cases:
        assert package_metrics(labels, probs) == legacy_metrics(labels, probs)
        assert package_metrics(labels, probs, count_key="num_samples", cm_labels=None) == legacy_metrics(
            labels, probs, count_key="num_samples", cm_labels=None
        )


def test_transforms_match_legacy() -> None:
    from data_utils import eval_transforms as legacy_eval
    from data_utils import train_transforms as legacy_train

    image = Image.fromarray(np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3), "RGB")
    assert [type(step).__name__ for step in package_eval_tfms().transforms] == [
        type(step).__name__ for step in legacy_eval().transforms
    ]
    assert [type(step).__name__ for step in package_train_tfms().transforms] == [
        type(step).__name__ for step in legacy_train().transforms
    ]

    torch.manual_seed(0)
    left = legacy_eval()(image)
    torch.manual_seed(0)
    right = package_eval_tfms()(image)
    assert left.shape == right.shape == (3, 224, 224)
    assert torch.equal(left, right)

    torch.manual_seed(1)
    left = legacy_train()(image)
    torch.manual_seed(1)
    right = package_train_tfms()(image)
    assert torch.equal(left, right)


def test_output_dir_matches_legacy(tmp_path: Path) -> None:
    import config as legacy

    saved = legacy.OUTPUT_ROOT
    try:
        legacy.OUTPUT_ROOT = Path("./outputs")
        cfg = Config()
        for name in ("outputs", "outputs_temporal", "outputs_fusion_triple"):
            assert os.path.normpath(cfg.output_dir(name)) == os.path.normpath(legacy.output_dir(name))
        legacy.OUTPUT_ROOT = tmp_path
        cfg = Config(output_root=tmp_path)
        assert cfg.output_dir("outputs_bg_ring") == legacy.output_dir("outputs_bg_ring")
    finally:
        legacy.OUTPUT_ROOT = saved


def _jpg(folder: Path, name: str, color: tuple[int, int, int]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(folder / name)


def test_dataset_extensions_match_legacy_loaders(tmp_path: Path) -> None:
    from data_utils import IMAGE_EXTENSIONS
    from data_utils import ImageFolderDataset as LegacyDataset

    from dfdetect.data.dataset import ImageFolderDataset

    faces = tmp_path / "train"
    for label in ("real", "fake"):
        folder = faces / label / "faces"
        _jpg(folder, "clip_f000000.jpg", (0, 255, 0))
        _jpg(folder, "clip_f000001.png", (255, 0, 0))
    identity = transforms.ToTensor()
    legacy = LegacyDataset(
        faces,
        identity,
        subdir="faces",
        extensions=set(IMAGE_EXTENSIONS),
        empty_message="empty",
    )
    ours = ImageFolderDataset(faces, identity, "faces", for_training=True, empty_message="empty")
    assert [path.name for path, _ in legacy.samples] == [path.name for path, _ in ours.samples]

    legacy_jpg = LegacyDataset(faces, identity, subdir="faces", empty_message="empty")
    ours_jpg = ImageFolderDataset(
        faces,
        identity,
        "faces",
        for_training=False,
        extensions=None,
        empty_message="empty",
    )
    assert len(legacy_jpg) == len(ours_jpg) == 2


class _Scripted(nn.Module):
    def __init__(self, logits: torch.Tensor) -> None:
        super().__init__()
        self.logits = logits
        self.index = 0

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        count = images.shape[0]
        chunk = self.logits[self.index : self.index + count]
        self.index += count
        return chunk.view(count, 1)


def test_video_aggregation_matches_legacy(tmp_path: Path) -> None:
    from data_utils import ImageFolderDataset as LegacyDataset
    from eval_fusion_triple import infer_video_scores as legacy_aggregate

    from dfdetect.data.dataset import ImageFolderDataset

    root = tmp_path / "val"
    _jpg(root / "real" / "faces", "clipA_f000000.jpg", (10, 20, 30))
    _jpg(root / "real" / "faces", "clipA_f000001.jpg", (40, 50, 60))
    _jpg(root / "fake" / "faces", "clipB_000000.jpg", (70, 80, 90))
    _jpg(root / "fake" / "faces", "other_000001.jpg", (1, 2, 3))
    identity = transforms.ToTensor()
    legacy_ds = LegacyDataset(root, identity, subdir="faces", empty_message="empty", with_video_id=True)
    our_ds = ImageFolderDataset(
        root,
        identity,
        "faces",
        for_training=False,
        with_video_id=True,
        extensions=None,
        empty_message="empty",
    )
    assert [sample[0].name for sample in legacy_ds.samples] == [sample[0].name for sample in our_ds.samples]

    logits = torch.tensor([0.0, 2.0, -1.0, 0.5], dtype=torch.float32)
    legacy_loader = DataLoader(legacy_ds, batch_size=2, shuffle=False)
    our_loader = DataLoader(our_ds, batch_size=2, shuffle=False)
    device = torch.device("cpu")
    legacy_scores = legacy_aggregate(_Scripted(logits.clone()), legacy_loader, device)
    our_scores = package_aggregate(_Scripted(logits.clone()), our_loader, device)

    assert set(legacy_scores) == set(our_scores)
    manual: dict[str, list[float]] = {}
    manual_labels: dict[str, int] = {}
    probs = torch.sigmoid(logits).tolist()
    for prob, sample in zip(probs, our_ds.samples):
        video_id = sample[2]
        manual.setdefault(video_id, []).append(prob)
        manual_labels.setdefault(video_id, sample[1])
    for video_id, score in our_scores.items():
        assert score.label == legacy_scores[video_id].label == manual_labels[video_id]
        expected = float(np.mean(manual[video_id]))
        assert score.prob == pytest.approx(expected)
        assert legacy_scores[video_id].prob == pytest.approx(expected)


def _score_table() -> dict[str, dict[str, tuple[float, int]]]:
    return {
        "val": {
            "spatial": {"v1": (0.40, 1), "v2": (0.45, 1), "v3": (0.60, 0), "v4": (0.55, 0), "skip": (0.9, 1)},
            "temporal": {"v1": (0.90, 1), "v2": (0.85, 1), "v3": (0.10, 0), "v4": (0.15, 0), "skip": (0.9, 0)},
            "ring": {"v1": (0.40, 1), "v2": (0.40, 1), "v3": (0.55, 0), "v4": (0.50, 0), "skip": (0.9, 1)},
        },
        "test": {
            "spatial": {"t1": (0.20, 1), "t2": (0.70, 0), "alone": (0.4, 1)},
            "temporal": {"t1": (0.80, 1), "t2": (0.20, 0)},
            "ring": {"t1": (0.30, 1), "t2": (0.60, 0), "alone": (0.4, 1)},
        },
    }


def _as_scores(table: dict[str, tuple[float, int]], cls):
    return {video_id: cls(prob=prob, label=label) for video_id, (prob, label) in table.items()}


def test_fusion_weights_and_scores_match_legacy() -> None:
    from eval_fusion_triple import VideoScore as LegacyScore
    from eval_fusion_triple import fuse_three_streams as legacy_fuse
    from eval_fusion_triple import tune_weights as legacy_tune
    from eval_fusion_triple import _weight_grid as legacy_grid

    from dfdetect.eval.aggregate import VideoScore

    assert [tuple(float(part) for part in weights) for weights in package_grid()] == [
        tuple(float(part) for part in weights) for weights in legacy_grid()
    ]
    table = _score_table()
    legacy_weights, legacy_metrics = legacy_tune(
        _as_scores(table["val"]["spatial"], LegacyScore),
        _as_scores(table["val"]["temporal"], LegacyScore),
        _as_scores(table["val"]["ring"], LegacyScore),
    )
    our_weights, our_metrics = package_tune(
        _as_scores(table["val"]["spatial"], VideoScore),
        _as_scores(table["val"]["temporal"], VideoScore),
        _as_scores(table["val"]["ring"], VideoScore),
    )
    assert tuple(float(part) for part in our_weights) == tuple(float(part) for part in legacy_weights)
    assert our_metrics == legacy_metrics

    legacy_labels, legacy_probs, legacy_ids = legacy_fuse(
        _as_scores(table["test"]["spatial"], LegacyScore),
        _as_scores(table["test"]["temporal"], LegacyScore),
        _as_scores(table["test"]["ring"], LegacyScore),
        *legacy_weights,
    )
    our_labels, our_probs, our_ids = package_fuse(
        _as_scores(table["test"]["spatial"], VideoScore),
        _as_scores(table["test"]["temporal"], VideoScore),
        _as_scores(table["test"]["ring"], VideoScore),
        *our_weights,
    )
    assert our_ids == legacy_ids == ["t1", "t2"]
    assert np.array_equal(our_labels, legacy_labels)
    assert np.allclose(our_probs, legacy_probs)


def _params(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def test_architectures_match_legacy_builders_without_pretrained_weights() -> None:
    import timm
    from torchvision import models

    legacy_eff = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
    spatial = build_model("spatial", pretrained=False)
    assert _params(spatial) == _params(legacy_eff)
    sample = torch.zeros(2, 3, 224, 224)
    with torch.no_grad():
        assert tuple(spatial(sample).shape) == tuple(legacy_eff(sample).shape) == (2, 1)

    legacy_resnet = models.resnet18(weights=None)
    legacy_resnet.fc = nn.Linear(legacy_resnet.fc.in_features, 1)
    temporal = build_model("temporal", pretrained=False)
    ring = build_model("ring", pretrained=False)
    assert _params(temporal) == _params(ring) == _params(legacy_resnet)
    with torch.no_grad():
        assert tuple(temporal(sample).shape) == (2, 1)
        assert tuple(ring(sample).shape) == (2, 1)


def test_checkpoint_load_matches_legacy_and_is_strict(tmp_path: Path) -> None:
    from checkpoint import load_checkpoint as legacy_load

    payload = {
        "model_state_dict": {"weight": torch.arange(4, dtype=torch.float32).view(2, 2)},
        "best_val_f1": 0.25,
        "epoch": 3,
        "backbone": "efficientnet_b0",
    }
    path = tmp_path / "wrapped.pt"
    torch.save(payload, path)
    left = legacy_load(path, "cpu")
    right = package_load(path, "cpu")
    assert left["epoch"] == right["epoch"] == 3
    assert left["backbone"] == right["backbone"]
    assert torch.equal(left["model_state_dict"]["weight"], right["model_state_dict"]["weight"])

    model = build_model("ring", pretrained=False)
    ckpt = tmp_path / "ring.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "best_val_f1": 0.0, "epoch": 1, "arch": "resnet18"},
        ckpt,
    )
    fresh = build_model("ring", pretrained=False)
    load_weights(fresh, ckpt, "cpu")
    for key, value in model.state_dict().items():
        assert torch.equal(value, fresh.state_dict()[key])

    broken = dict(model.state_dict())
    broken.pop(next(iter(broken)))
    bad = tmp_path / "bad.pt"
    torch.save({"model_state_dict": broken}, bad)
    with pytest.raises(RuntimeError):
        load_weights(build_model("ring", pretrained=False), bad, "cpu")


def _box_pairs():
    from dfdetect.data import face as package_face
    import face_detector as legacy_face

    specs = [
        {"score": 0.9, "relative": (0.1, 0.2, 0.3, 0.4)},
        {"score": 0.4, "relative": (-0.1, 0.05, 0.25, 0.2)},
        {"score": 0.7, "pixels": (10, 12, 30, 28)},
        {"score": 0.8, "pixels": (-5, -3, 20, 16)},
        {"score": 0.2, "pixels": (70, 60, 40, 30)},
    ]
    pairs = []
    for spec in specs:
        pairs.append((legacy_face.FaceBox(**spec), package_face.FaceBox(**spec)))
    return legacy_face, package_face, pairs


def test_face_geometry_matches_legacy() -> None:
    pytest.importorskip("cv2")
    legacy_face, package_face, pairs = _box_pairs()
    assert package_face.MODEL_SHA256 == legacy_face.MODEL_SHA256
    assert package_face.MODEL_URL == legacy_face.MODEL_URL
    assert package_face.IMG_SIZE == legacy_face.IMG_SIZE == 224
    assert package_face.RING_SCALE == legacy_face.RING_SCALE
    assert package_face.MASK_SCALE == legacy_face.MASK_SCALE

    frame_w, frame_h = 100, 80
    frame = np.arange(frame_h * frame_w * 3, dtype=np.uint8).reshape(frame_h, frame_w, 3)
    for legacy_box, package_box in pairs:
        assert legacy_face.face_crop_rectangle(legacy_box, frame_w, frame_h) == package_face.face_crop_rectangle(
            package_box, frame_w, frame_h
        )
        assert legacy_face.ring_face_rectangle(legacy_box, frame_w, frame_h) == package_face.ring_face_rectangle(
            package_box, frame_w, frame_h
        )
        left = legacy_face.ring_layout(legacy_box, frame_w, frame_h)
        right = package_face.ring_layout(package_box, frame_w, frame_h)
        if left is None or right is None:
            assert left is None and right is None
        else:
            assert (left.face, left.ring, left.mask) == (right.face, right.ring, right.mask)
        left_crop = legacy_face.crop_face_bgr(frame, legacy_box)
        right_crop = package_face.crop_face_bgr(frame, package_box)
        if left_crop is None or right_crop is None:
            assert left_crop is None and right_crop is None
        else:
            assert np.array_equal(left_crop, right_crop)
        left_ring = legacy_face.render_background_ring(frame, legacy_box)
        right_ring = package_face.render_background_ring(frame, package_box)
        if left_ring is None or right_ring is None:
            assert left_ring is None and right_ring is None
        else:
            assert np.array_equal(left_ring, right_ring)

    legacy_boxes = [pair[0] for pair in pairs]
    package_boxes = [pair[1] for pair in pairs]
    left_choice = legacy_face.select_crop_face(legacy_boxes)
    right_choice = package_face.select_crop_face(package_boxes)
    assert left_choice.score == right_choice.score
    left_ring_choice = legacy_face.select_ring_face(legacy_boxes, frame_w, frame_h)
    right_ring_choice = package_face.select_ring_face(package_boxes, frame_w, frame_h)
    assert left_ring_choice.score == right_ring_choice.score
    assert left_ring_choice.pixels == right_ring_choice.pixels


class _Detector:
    def __init__(self, box) -> None:
        self.box = box

    def detect(self, frame_bgr: np.ndarray):
        del frame_bgr
        return [self.box]


def _write_video(path: Path, frames: list[np.ndarray]) -> None:
    import cv2

    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not open an MJPG writer")
    for frame in frames:
        writer.write(frame)
    writer.release()


def _read_dir(folder: Path) -> dict[str, np.ndarray]:
    import cv2

    return {path.name: cv2.imread(str(path), cv2.IMREAD_UNCHANGED) for path in sorted(folder.glob("*.jpg"))}


def test_extractors_match_legacy_on_a_synthetic_video(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    import extract_bg_ring as legacy_ring
    import extract_faces as legacy_faces
    import extract_temporal as legacy_flow

    from dfdetect.data.extract import Counters, process_face_video, process_flow_video, process_ring_video
    from dfdetect.data.face import FaceBox

    saved = {
        legacy_faces: (legacy_faces.IMG_SIZE, legacy_faces.FPS_SAMPLE),
        legacy_ring: (legacy_ring.IMG_SIZE, legacy_ring.FPS_SAMPLE),
        legacy_flow: (legacy_flow.IMG_SIZE, legacy_flow.FPS_SAMPLE),
    }
    legacy_faces.IMG_SIZE = legacy_ring.IMG_SIZE = legacy_flow.IMG_SIZE = 32
    legacy_faces.FPS_SAMPLE = legacy_ring.FPS_SAMPLE = legacy_flow.FPS_SAMPLE = 10_000
    try:
        frames = []
        for index in range(4):
            frame = np.zeros((40, 40, 3), dtype=np.uint8)
            frame[:, index * 4 : index * 4 + 8, 1] = 255
            frames.append(frame)
        video = tmp_path / "clip.avi"
        _write_video(video, frames)
        cfg = Config(img_size=32, fps_sample=10_000)

        import face_detector as legacy_face

        box_kwargs = {"score": 0.95, "pixels": (8, 6, 18, 16)}
        for process, legacy_process, legacy_box_type in (
            (process_face_video, legacy_faces.process_video, legacy_face.FaceBox),
            (process_ring_video, legacy_ring.process_video, legacy_face.FaceBox),
        ):
            left_dir = tmp_path / process.__name__ / "legacy"
            right_dir = tmp_path / process.__name__ / "package"
            left_dir.mkdir(parents=True)
            right_dir.mkdir(parents=True)
            legacy_counters = legacy_process.__globals__["Counters"]()
            legacy_process(video, left_dir, _Detector(legacy_box_type(**box_kwargs)), legacy_counters)
            process(video, right_dir, _Detector(FaceBox(**box_kwargs)), Counters(), cfg)
            left = _read_dir(left_dir)
            right = _read_dir(right_dir)
            assert set(left) == set(right)
            assert left
            for name in left:
                assert np.array_equal(left[name], right[name])

        left_dir = tmp_path / "flow" / "legacy"
        right_dir = tmp_path / "flow" / "package"
        left_dir.mkdir(parents=True)
        right_dir.mkdir(parents=True)
        legacy_flow.process_video(video, left_dir, legacy_flow.Counters())
        process_flow_video(video, right_dir, Counters(), cfg)
        left = _read_dir(left_dir)
        right = _read_dir(right_dir)
        assert set(left) == set(right)
        assert left
        for name in left:
            assert np.array_equal(left[name], right[name])
    finally:
        for module, (img_size, fps_sample) in saved.items():
            module.IMG_SIZE = img_size
            module.FPS_SAMPLE = fps_sample
