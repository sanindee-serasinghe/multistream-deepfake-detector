"""Video-id parsing. No dataset and no model weights."""

from __future__ import annotations

from data_utils import normalize_video_id


def test_keeps_digits_that_belong_to_the_video_name() -> None:
    # The old ``_\\d+$`` pass reduced this to "vid".
    assert normalize_video_id("vid_2024_f000001") == "vid_2024"
    assert normalize_video_id("vid_2024_f000001.jpg") == "vid_2024"
    assert normalize_video_id("vid_2024") == "vid_2024"


def test_dfd_fake_and_real_names() -> None:
    fake = "15_07__walking_down_indoor_hall_disgust__NYPO7U50"
    real = "01__kitchen_pan"
    assert normalize_video_id(f"{fake}_f001056.jpg") == fake
    assert normalize_video_id(f"{real}_f000120.jpg") == real


def test_temporal_and_background_frame_index() -> None:
    # Those extractors save ``{video}_{index:06d}.jpg``, with no ``_f``.
    fake = "15_07__walking_down_indoor_hall_disgust__NYPO7U50"
    real = "01__kitchen_pan"
    assert normalize_video_id(f"{real}_000120.jpg") == real
    assert normalize_video_id(f"{fake}_000042.jpg") == fake
    assert normalize_video_id(f"{real}_f000120.jpg") == normalize_video_id(f"{real}_000120.jpg")


def test_strips_image_extension_only() -> None:
    assert normalize_video_id("01__kitchen_pan_f000120.JPG") == "01__kitchen_pan"
    assert normalize_video_id("01__kitchen_pan_f000120.jpeg") == "01__kitchen_pan"
    assert normalize_video_id("01__kitchen_pan_f000120.png") == "01__kitchen_pan"
    assert normalize_video_id("/tmp/crops/01__kitchen_pan_f000120.jpg") == "01__kitchen_pan"


def test_does_not_strip_a_shorter_numeric_tail() -> None:
    assert normalize_video_id("01__kitchen_pan_00120") == "01__kitchen_pan_00120"
    assert normalize_video_id("clip_f12") == "clip"
    assert normalize_video_id("abc_f000001_tail") == "abc_f000001_tail"


def test_already_normalized_id_is_unchanged() -> None:
    video_id = "15_07__walking_down_indoor_hall_disgust__NYPO7U50"
    assert normalize_video_id(video_id) == video_id
    assert normalize_video_id(normalize_video_id(video_id + "_f001056.jpg")) == video_id


def test_distinct_videos_stay_distinct() -> None:
    left = normalize_video_id("01__kitchen_pan_f000001.jpg")
    right = normalize_video_id("02__kitchen_pan_f000001.jpg")
    fake = normalize_video_id("01_02__kitchen_pan__JZUXXFRB_f000001.jpg")
    assert len({left, right, fake}) == 3
