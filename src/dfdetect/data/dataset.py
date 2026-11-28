"""One image-folder dataset for faces, rings, and optical-flow images.

Layout is ``{split}/{real|fake}/{subdir}``. ``stream`` selects the subdir
and which extensions that stream's legacy loader accepted.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from dfdetect.streams import Stream, get_stream

_UNSET = object()


class ImageFolderDataset(Dataset):
    """Images for one stream and one split.

    ``for_training`` selects the extension set used by the matching train
    script. Frame-level eval passes ``for_training=False``. Fusion passes
    ``extensions=None``, because ``eval_fusion_triple.py`` globs ``*.jpg``
    for every stream, including faces. ``with_video_id`` adds the video id
    parsed from the filename.
    """

    def __init__(
        self,
        split_dir: str | Path,
        transform,
        stream: str | Stream,
        *,
        for_training: bool,
        with_video_id: bool = False,
        extensions: frozenset[str] | None | object = _UNSET,
        empty_message: str | None = None,
    ) -> None:
        self.spec = stream if isinstance(stream, Stream) else get_stream(stream)
        self.transform = transform
        self.with_video_id = with_video_id
        self.samples: list[tuple] = []
        chosen = self.spec.extensions(for_training=for_training) if extensions is _UNSET else extensions
        video_id_of = None
        if with_video_id:
            from dfdetect.data.ids import normalize_video_id

            video_id_of = normalize_video_id

        for class_name, label in [("real", 0), ("fake", 1)]:
            class_dir = Path(split_dir) / class_name / self.spec.subdir
            if not class_dir.exists():
                continue
            if chosen is None:
                image_paths = sorted(class_dir.rglob("*.jpg"))
            else:
                image_paths = sorted(
                    path for path in class_dir.rglob("*") if path.suffix.lower() in chosen
                )
            for path in image_paths:
                if video_id_of is not None:
                    self.samples.append((path, label, video_id_of(path.name)))
                else:
                    self.samples.append((path, label))

        if len(self.samples) == 0:
            message = empty_message or (
                f"No images found under {split_dir} ({self.spec.subdir}). "
                f"Run `dfdetect extract {self.spec.extract}` first."
            )
            raise RuntimeError(message)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        path, label = sample[0], sample[1]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        tensor_label = torch.tensor(float(label), dtype=torch.float32)
        if self.with_video_id:
            return image, tensor_label, sample[2]
        return image, tensor_label
