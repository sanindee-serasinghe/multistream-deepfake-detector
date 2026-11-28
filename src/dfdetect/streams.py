"""Names that tie a CLI stream to the legacy folders, checkpoints, and plots.

``spatial`` / ``faces``, ``temporal`` / ``flow``, and ``ring`` / ``rings`` are
the same three models the legacy scripts trained. Folder names stay
``faces``, ``diffs``, and ``rings`` so an extracted tree from either entry
point loads in the other.
"""

from __future__ import annotations

from dataclasses import dataclass


IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})


@dataclass(frozen=True)
class Stream:
    """One evaluated stream.

    ``train_extensions`` and ``eval_extensions`` of ``None`` mean the
    historical ``*.jpg`` glob (case-sensitive). Face crops accept jpeg and
    png as well, in training and in frame-level eval. Optical-flow training
    does too; optical-flow eval and both ring loaders stay on ``*.jpg``
    only, which is what those legacy scripts globbed.
    """

    name: str
    extract: str
    subdir: str
    train_extensions: frozenset[str] | None
    eval_extensions: frozenset[str] | None
    checkpoint_name: str
    arch_field: str
    arch_value: str
    output_dirname: str
    cm_title: str
    roc_title: str
    loss_title: str | None = None
    acc_title: str | None = None

    def extensions(self, *, for_training: bool) -> frozenset[str] | None:
        return self.train_extensions if for_training else self.eval_extensions


STREAMS: dict[str, Stream] = {
    "spatial": Stream(
        name="spatial",
        extract="faces",
        subdir="faces",
        train_extensions=IMAGE_EXTENSIONS,
        eval_extensions=IMAGE_EXTENSIONS,
        checkpoint_name="baseline_best.pt",
        arch_field="backbone",
        arch_value="efficientnet_b0",
        output_dirname="outputs",
        cm_title="Confusion Matrix",
        roc_title="ROC Curve",
    ),
    "temporal": Stream(
        name="temporal",
        extract="flow",
        subdir="diffs",
        train_extensions=IMAGE_EXTENSIONS,
        eval_extensions=None,
        checkpoint_name="temporal_best.pt",
        arch_field="arch",
        arch_value="resnet18",
        output_dirname="outputs_temporal",
        cm_title="Temporal Confusion Matrix",
        roc_title="Temporal ROC Curve",
        loss_title="Temporal Training Loss",
        acc_title="Temporal Training Accuracy",
    ),
    "ring": Stream(
        name="ring",
        extract="rings",
        subdir="rings",
        train_extensions=None,
        eval_extensions=None,
        checkpoint_name="bg_ring_best.pt",
        arch_field="arch",
        arch_value="resnet18",
        output_dirname="outputs_bg_ring",
        cm_title="BG Ring Confusion Matrix",
        roc_title="BG Ring ROC Curve",
        loss_title="BG Ring Training Loss",
        acc_title="BG Ring Training Accuracy",
    ),
}

_BY_EXTRACT = {spec.extract: spec for spec in STREAMS.values()}


def get_stream(name: str) -> Stream:
    """Resolve a train/eval name (``spatial``) or an extract name (``faces``)."""
    if name in STREAMS:
        return STREAMS[name]
    if name in _BY_EXTRACT:
        return _BY_EXTRACT[name]
    known = ", ".join(("spatial", "temporal", "ring", "faces", "rings", "flow"))
    raise ValueError(f"Unknown stream {name!r}. Expected one of: {known}.")
