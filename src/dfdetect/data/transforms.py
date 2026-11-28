"""Image transforms shared by training and evaluation.

Train is ``RandomResizedCrop`` then ``RandomHorizontalFlip``. Validation
and test are ``Resize(256)`` then ``CenterCrop``. Both end in ImageNet
normalisation. Those are the compositions in ``legacy/src/data_utils.py``.
"""

from __future__ import annotations

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train_transforms(image_size: int = 224) -> transforms.Compose:
    """Random crop and flip used by every training loader."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transforms(image_size: int = 224, resize_size: int = 256) -> transforms.Compose:
    """Resize and centre crop used by every validation and test loader.

    ``resize_size`` is 256 in the evaluated run. ``image_size`` is the crop,
    224. The legacy helper always resized to 256 and cropped to ``IMG_SIZE``.
    """
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
