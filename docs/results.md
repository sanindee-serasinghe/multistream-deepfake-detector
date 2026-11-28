# Results

Sanindee Serasinghe, BSc Computer Science (First Class), APIIT / Staffordshire
University, 2026.

The accuracy, F1, ROC-AUC, and related rates below are copied from the
original Colab run. This repository did not rerun training or evaluation,
and it does not contain the dataset or the weights. The Wilson interval is
computed here from the reported 58/60. The same record is in
[`results/metrics.json`](../results/metrics.json). What the numbers do not
show is in [`docs/limitations.md`](limitations.md).

**96.7% video-level accuracy (58/60) on a 60-video held-out DFD test subset.**

That line is the final triple fusion on the test split: accuracy 0.9667,
precision 0.9667, recall 0.9667, F1 0.9667, ROC-AUC 0.9622, on 60 videos.
The scripts print rates to four decimal places. On 60 videos, 0.9667 is
58/60. 57/60 prints as 0.9500 and 59/60 prints as 0.9833.

The 95% Wilson confidence interval for 58/60 is 88.6% to 99.1%
(0.8864 to 0.9908). The calculation is below.

## Setup

The reported experiment uses the DeepFakeDetection (DFD) dataset only.
Videos are scored. There is no audio. Frames are sampled at 1 frame per
second. Each class is capped at 200 videos. The split is by video, 70% /
15% / 15%, seed 42, drawn separately for real and for fake. Training ran
for 5 epochs. The saved checkpoint for each stream is the epoch with the
highest validation F1. The decision threshold is 0.5, and the positive
class is fake.

The extraction log for that cap reports, per class, 140 train videos,
30 validation videos, and 30 test videos. That is 280 / 60 / 60 videos.
Face-crop extraction saved 13,411 frames and skipped 362 frames with no
face, across 400 videos. The background-ring extraction saved the same
13,411 frames and skipped the same 362. Temporal extraction processed 399
videos, saved 13,373 flow-magnitude frames, and skipped 1 video. Validation
and test still contain 60 videos each, so the skipped video is in the
training portion.

Image counts used by the loaders:

| Stream | Train images | Validation images | Test images |
| --- | ---: | ---: | ---: |
| Spatial (face crops) | 9,378 | 2,055 | 1,978 |
| Temporal (flow magnitude) | 9,358 | 2,041 | 1,974 |
| Background ring | 9,378 | 2,055 | 1,978 |

The temporal test loader reports 1,046 real frames and 928 fake frames
(1,974 in total). 9,378 + 2,055 + 1,978 = 13,411, and
9,358 + 2,041 + 1,974 = 13,373.

Each stream is an image classifier:

| Stream | Input | Classifier |
| --- | --- | --- |
| Spatial | Face crop | EfficientNet-B0 |
| Temporal | Optical-flow magnitude image | ResNet-18 |
| Background | Ring around the face, face region masked out | ResNet-18 |

## Per-stream and fused results

Rates in this table are the four-decimal figures the evaluation scripts
printed. "n" is frames for a frame-level row and videos for a video-level
row. A cell that says "not available" was not printed.

| System | Level | Split | n | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial | frame | test | 1,978 | 0.8610 | 0.8478 | 0.8648 | 0.8562 | 0.9258 |
| Spatial | frame | validation, selected epoch | 2,055 | 0.8754 | not available | not available | 0.8733 | not available |
| Temporal | frame | test | 1,974 | 0.5122 | 0.4844 | 0.5851 | 0.5300 | 0.5142 |
| Temporal | frame | validation, selected epoch | 2,041 | 0.5056 | not available | not available | 0.5022 | not available |
| Temporal, video head | video | test | 60 | 0.5167 | 0.5263 | 0.3333 | 0.4082 | 0.5244 |
| Background ring | frame | test | 1,978 | 0.5157 | 0.4949 | 0.5639 | 0.5271 | 0.5205 |
| Background ring | frame | validation, selected epoch | 2,055 | 0.4526 | not available | not available | 0.4338 | not available |
| Late fusion, spatial weight 0.9 | video | validation | 60 | 0.9000 | 0.8333 | 1.0000 | 0.9091 | 0.9911 |
| Late fusion, spatial weight 0.9 | video | test | 60 | 0.9667 | 0.9667 | 0.9667 | 0.9667 | 0.9644 |
| Triple fusion, weights 0.80 / 0.00 / 0.20 | video | validation | 60 | 0.9000 | 0.8333 | 1.0000 | 0.9091 | 0.9767 |
| Triple fusion, weights 0.80 / 0.00 / 0.20 | video | test | 60 | 0.9667 | 0.9667 | 0.9667 | 0.9667 | 0.9633 |
| Final fusion, weights 0.20 / 0.80 / 0.00 | video | validation | 60 | 0.9167 | 0.8571 | 1.0000 | 0.9231 | 0.9956 |
| Final fusion, weights 0.20 / 0.80 / 0.00 | video | test | 60 | 0.9667 | 0.9667 | 0.9667 | 0.9667 | 0.9622 |

The final row is the headline. Its three weights are spatial, temporal, and
background, in that order.

A spatial-only video-level accuracy was not printed. A background-ring
video-level accuracy was not printed.

The spatial frame-level metrics file was printed in full for this protocol.
A later repeat of extraction, training, and test evaluation printed the same
four-decimal test line and did not print the file again. Unrounded values
from the printed file:

| Measure | Value |
| --- | ---: |
| Accuracy | 0.8609706774519716 |
| Precision | 0.8478260869565217 |
| Recall | 0.8648363252375924 |
| F1 | 0.8562467328802927 |
| ROC-AUC | 0.9257899518311438 |
| Test frames | 1,978 |

Confusion matrix for that spatial test, rows true label, columns predicted
label, order real then fake:

|  | Predicted real | Predicted fake |
| --- | ---: | ---: |
| True real | 884 | 147 |
| True fake | 128 | 819 |

884 + 147 = 1,031 real frames. 128 + 819 = 947 fake frames.

Confusion-matrix counts for the temporal stream, the background stream, and
the fusion runs were written to files during the Colab session and were not
printed. They are not available here. For the three test fusions, accuracy,
precision, and recall were all printed as 0.9667 on 60 videos, and the test
split is 30 real and 30 fake. The only counts with those rates are 29 real
videos predicted real, 1 real video predicted fake, 1 fake video predicted
real, and 29 fake videos predicted fake.

## Where the gain comes from

The temporal stream on its own is near chance: frame-level test accuracy
0.5122, and video-level test accuracy 0.5167 after a further linear
classifier. The background ring on its own is near chance: frame-level test
accuracy 0.5157.

The spatial stream at frame level is accuracy 0.8610 and ROC-AUC 0.9258.
Once scores are averaged per video, the test accuracy is 0.9667. That
accuracy is the same for three different validation-tuned weightings:

- Spatial and temporal means only, spatial weight 0.9 (temporal weight 0.1).
  Test ROC-AUC 0.9644.
- Mean of all three frame-level streams, weights spatial 0.80, temporal
  0.00, background 0.20. Test ROC-AUC 0.9633.
- The reported fusion, weights spatial 0.20, temporal 0.80, background
  0.00. Test ROC-AUC 0.9622.

Test accuracy stays 0.9667 for the frame-mean fusion, whose temporal weight
is 0.00, and for the reported fusion, whose temporal weight is 0.80. Those
two runs do not use the same temporal score: the reported one uses the
validation-fitted video head, and the background weight differs as well.
What they share is the number of correct test videos. The reported vector
won because its validation F1 was 0.9231, against 0.9091 for the other two.
That validation F1 is optimistic. The temporal score in the reported fusion
comes from a linear classifier fitted for 50 epochs on the same validation
videos, using the mean, standard deviation, and max of the frame
probabilities. The test ROC-AUC of the reported fusion, 0.9622, is the
lowest of the three. Most of the gain from the frame-level spatial accuracy
of 0.8610 to the video-level accuracy of 0.9667 is the averaging of the
spatial model over the frames of each video.

## How the fusion weights were chosen

Weights were chosen on the validation split only, by F1 at threshold 0.5.
A tie keeps the earlier candidate.

The two-stream fusion searches a spatial weight α from 0.0 to 1.0 in steps
of 0.1. The video score is α times the mean spatial probability plus
(1 − α) times the mean temporal probability. The selected α is 0.9.

The three-stream mean fusion searches weights in steps of 0.1 that sum to
1. Each stream contributes the mean of its frame probabilities. The
selected weights are spatial 0.80, temporal 0.00, background 0.20.

The reported fusion uses the same 0.1 grid. Spatial and background still
contribute mean frame probabilities. The temporal contribution is the
validation-fitted video score described above, not the mean frame
probability. The selected weights are spatial 0.20, temporal 0.80,
background 0.00. The test split is then scored once with those weights.

## Wilson interval for 58/60

The interval is the Wilson score interval for a binomial proportion, with
no continuity correction. Let p = 58/60 and n = 60. Let z be the
standard-normal quantile for a two-sided 95% interval,
z = Φ⁻¹(0.975) ≈ 1.959963984540054, from
`statistics.NormalDist().inv_cdf(0.975)`. Then

```text
denom  = 1 + z² / n
centre = (p + z² / (2n)) / denom
half   = z × sqrt( p(1 − p) / n + z² / (4n²) ) / denom
interval = centre ± half
```

The result is 0.886362257256914 to 0.9908106807438021. Rounded for
display, that is 88.6% to 99.1% (0.8864 to 0.9908). One more correct or
incorrect video moves the accuracy by 1/60, which is 1.67 percentage
points to two decimal places, so the interval is wide because the test
set has 60 videos. The helper that evaluates this formula is
`wilson_interval` in `src/dfdetect/eval/metrics.py`.

## Training, selected epoch

Five epochs were run for each stream. The row marked selected is the
checkpoint that was kept (highest validation F1). Precision, recall, and
ROC-AUC were not printed during training.

Spatial, 9,378 train images and 2,055 validation images:

| Epoch | Train loss | Train acc. | Val loss | Val acc. | Val F1 | Kept |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.8389 | 0.7889 | 0.5515 | 0.8521 | 0.8501 | |
| 2 | 0.4162 | 0.8670 | 0.4433 | 0.8779 | 0.8687 | |
| 3 | 0.3070 | 0.8930 | 0.5034 | 0.8725 | 0.8706 | |
| 4 | 0.2481 | 0.9062 | 0.5198 | 0.8740 | 0.8711 | |
| 5 | 0.1949 | 0.9227 | 0.5651 | 0.8754 | 0.8733 | yes |

Temporal, 9,358 train images and 2,041 validation images:

| Epoch | Train loss | Train acc. | Val loss | Val acc. | Val F1 | Kept |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.6160 | 0.6511 | 1.1398 | 0.5492 | 0.2698 | |
| 2 | 0.5252 | 0.7181 | 1.0203 | 0.4846 | 0.4251 | |
| 3 | 0.4824 | 0.7471 | 1.4104 | 0.4757 | 0.5019 | |
| 4 | 0.4448 | 0.7667 | 1.2105 | 0.5022 | 0.4448 | |
| 5 | 0.4214 | 0.7777 | 1.3521 | 0.5056 | 0.5022 | yes |

Background ring, 9,378 train images and 2,055 validation images. Epoch 4
has a higher validation accuracy (0.5421) and a lower validation F1
(0.3830), so the kept checkpoint is epoch 2.

| Epoch | Train loss | Train acc. | Val loss | Val acc. | Val F1 | Kept |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 0.6543 | 0.6135 | 1.0470 | 0.4136 | 0.4113 | |
| 2 | 0.6111 | 0.6550 | 0.9409 | 0.4526 | 0.4338 | yes |
| 3 | 0.5708 | 0.6872 | 1.2582 | 0.4998 | 0.3591 | |
| 4 | 0.5590 | 0.6915 | 1.1422 | 0.5421 | 0.3830 | |
| 5 | 0.5342 | 0.7074 | 1.2383 | 0.4822 | 0.3778 | |

## Other runs in the same notebook

These are not the reported protocol.

A 10-video-per-class smoke run, 10 epochs, split 7 / 1 / 2 per class
(20 videos, 674 face frames saved), scored frame-level test accuracy
0.3676, precision 0.3800, recall 0.6129, F1 0.4691, ROC-AUC 0.2947, on
68 frames. Best validation F1 during that training was 0.6522.

A separate spatial-only run raised the cap. The extraction log reports
real videos 254 / 54 / 55 and fake videos 350 / 75 / 75 (863 videos
processed, 28,232 frames saved, 707 frames skipped). Training used 19,932
train images and 4,212 validation images for 5 epochs, and the best
validation F1 was 0.9317. The frame-level test metrics file prints:

| Measure | Value |
| --- | ---: |
| Accuracy | 0.8977495107632094 |
| Precision | 0.8721174004192872 |
| Recall | 0.9484724122207022 |
| F1 | 0.9086937527304499 |
| ROC-AUC | 0.9707572787966509 |
| Test frames | 4,088 |

Confusion matrix, same real/fake order as above:

|  | Predicted real | Predicted fake |
| --- | ---: | ---: |
| True real | 1,590 | 305 |
| True fake | 113 | 2,080 |

The printed four-decimal test line for that run is accuracy 0.8977,
precision 0.8721, recall 0.9485, F1 0.9087, ROC-AUC 0.9708. That run was
not fused. It is a larger spatial frame-level result under a different
cap, not a replacement for the 60-video video-level figure.

## Figures that were not in the notebook output

- Full-precision floats for the temporal, background, and fusion metrics.
  Those logs printed four decimal places only. The two spatial metrics
  files above are the exception.
- Confusion-matrix counts for temporal, background, and fusion, apart from
  the one-and-one error pattern implied by the printed fusion rates.
- Spatial-only video-level accuracy, precision, recall, F1, and ROC-AUC.
- Background-ring video-level accuracy, precision, recall, F1, and ROC-AUC.
- Precision, recall, and ROC-AUC on the training validation logs.
- Any result on a dataset other than DFD.
- Any result from a second seed or a second split of the 200-video cap.
