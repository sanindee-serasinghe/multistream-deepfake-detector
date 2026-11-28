"""Video-level split integrity. Synthetic ids only; no dataset.

The check is that one video id is not placed in two splits. It does not
check actor or scene overlap between a fake and the real video it was
made from.
"""

from __future__ import annotations

from pathlib import Path

from config import MAX_VIDEOS_PER_CLASS, SEED, SPLIT_RATIO
from data_utils import IMAGE_EXTENSIONS, ImageFolderDataset, normalize_video_id, split_videos


def _names(split_map: dict[str, list[Path]]) -> dict[str, list[str]]:
    return {split: [path.name for path in group] for split, group in split_map.items()}


def _counts(split_map: dict[str, list[Path]]) -> tuple[int, int, int]:
    return (len(split_map["train"]), len(split_map["val"]), len(split_map["test"]))


def _expected_counts(n: int, ratio: tuple[float, float, float] = (0.70, 0.15, 0.15)) -> tuple[int, int, int]:
    n_train = int(n * ratio[0])
    n_val = int(n * ratio[1])
    return n_train, n_val, n - n_train - n_val


def _video_ids(split_map: dict[str, list[Path]]) -> dict[str, set[str]]:
    """Frame names from each video, parsed the way the eval loaders parse them."""
    found = {split: set() for split in ("train", "val", "test")}
    for split, videos in split_map.items():
        for video in videos:
            frames = (
                f"{video.stem}_f000000.jpg",
                f"{video.stem}_f001056.jpg",
                f"{video.stem}_000120.jpg",
            )
            for frame in frames:
                found[split].add(normalize_video_id(frame))
    return found


def test_disjoint_deterministic_and_frames_follow_the_video() -> None:
    videos = [Path(f"{i:02d}__kitchen_pan.mp4") for i in range(30)]
    videos += [Path(f"{i:02d}_07__walking_down_indoor_hall_disgust__NYPO7U50.mp4") for i in range(30)]

    first = split_videos(videos, seed=42, max_videos=None)
    second = split_videos(videos, seed=42, max_videos=None)
    assert _names(first) == _names(second)

    other = split_videos(videos, seed=1, max_videos=None)
    assert _names(first)["train"] != _names(other)["train"]

    by_split = _video_ids(first)
    assert by_split["train"].isdisjoint(by_split["val"])
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["val"].isdisjoint(by_split["test"])
    assert len(by_split["train"] | by_split["val"] | by_split["test"]) == len(videos)
    assert _counts(first) == _expected_counts(len(videos))


def test_each_class_is_split_on_its_own() -> None:
    real = [Path(f"real/{i:02d}__kitchen_pan.mp4") for i in range(20)]
    fake = [Path(f"fake/{i:02d}_03__kitchen_pan__ABCD{i:04d}.mp4") for i in range(40)]

    real_split = split_videos(real, seed=42, max_videos=None)
    fake_split = split_videos(fake, seed=42, max_videos=None)

    assert _counts(real_split) == (14, 3, 3)
    assert _counts(fake_split) == (28, 6, 6)
    assert _video_ids(real_split)["train"].isdisjoint(_video_ids(fake_split)["train"])
    # Both classes are present in train, in the ratio of their own cuts.
    assert len(real_split["train"]) > 0
    assert len(fake_split["train"]) > 0
    assert len(fake_split["train"]) / len(real_split["train"]) == 2


def test_cap_applies_per_class_after_the_shuffle() -> None:
    real = [Path(f"{i:02d}__exit_phone_room.mp4") for i in range(10)]
    fake = [Path(f"{i:02d}_04__exit_phone_room__ZZZZZZZZ.mp4") for i in range(40)]

    real_split = split_videos(real, seed=42, max_videos=None)
    fake_split = split_videos(fake, seed=42, max_videos=10)

    assert _counts(real_split) == _expected_counts(10)
    assert sum(_counts(fake_split)) == 10
    assert _counts(fake_split) == _expected_counts(10)
    assert _video_ids(fake_split)["train"].isdisjoint(_video_ids(fake_split)["test"])


def test_default_seed_ratio_and_cap_match_config() -> None:
    videos = [Path(f"{i:03d}__podium_speech_happy.mp4") for i in range(250)]
    default = split_videos(videos)
    explicit = split_videos(
        videos,
        seed=SEED,
        max_videos=MAX_VIDEOS_PER_CLASS,
        split_ratio=SPLIT_RATIO,
    )
    assert _names(default) == _names(explicit)
    assert sum(_counts(default)) == MAX_VIDEOS_PER_CLASS
    assert _counts(default) == _expected_counts(MAX_VIDEOS_PER_CLASS, SPLIT_RATIO)


def test_small_lists_drop_nothing_and_stay_disjoint() -> None:
    for n in (0, 1, 2):
        videos = [Path(f"{i:02d}__meeting_serious.mp4") for i in range(n)]
        split_map = split_videos(videos, seed=42, max_videos=None)
        assert _counts(split_map) == _expected_counts(n)
        by_split = _video_ids(split_map)
        assert by_split["train"].isdisjoint(by_split["val"])
        assert by_split["train"].isdisjoint(by_split["test"])
        assert by_split["val"].isdisjoint(by_split["test"])
        assert sum(len(ids) for ids in by_split.values()) == n


def test_input_list_is_not_shuffled_in_place() -> None:
    videos = [Path(f"{i:02d}__hugging_happy.mp4") for i in range(15)]
    original = [path.name for path in videos]
    split_videos(videos, seed=42, max_videos=None)
    assert [path.name for path in videos] == original


def test_image_folder_groups_frames_by_video_id(tmp_path: Path) -> None:
    real = tmp_path / "train" / "real" / "faces"
    fake = tmp_path / "train" / "fake" / "faces"
    real.mkdir(parents=True)
    fake.mkdir(parents=True)
    for name in (
        "01__kitchen_pan_f000001.jpg",
        "01__kitchen_pan_f000002.jpg",
        "02__kitchen_still_f000001.png",
    ):
        (real / name).write_bytes(b"")
    (fake / "01_02__kitchen_pan__YVGY8LOK_f000003.jpg").write_bytes(b"")

    dataset = ImageFolderDataset(
        tmp_path / "train",
        transform=None,
        subdir="faces",
        extensions=IMAGE_EXTENSIONS,
        empty_message="empty",
        with_video_id=True,
    )
    ids = {sample[2] for sample in dataset.samples}
    assert ids == {
        "01__kitchen_pan",
        "01_02__kitchen_pan__YVGY8LOK",
        "02__kitchen_still",
    }
    # ``*.jpg`` only, which is what the fusion loaders use.
    jpg_only = ImageFolderDataset(
        tmp_path / "train",
        transform=None,
        subdir="faces",
        empty_message="empty",
        with_video_id=True,
    )
    jpg_ids = {sample[2] for sample in jpg_only.samples}
    assert "02__kitchen_still" not in jpg_ids
    assert "01__kitchen_pan" in jpg_ids
