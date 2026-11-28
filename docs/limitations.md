# Limitations

These limits apply to the numbers in [`docs/results.md`](results.md).

96.7% video-level accuracy (58/60) on a 60-video held-out DFD test subset.

The printed test rates for that fusion are accuracy 0.9667, F1 0.9667, and ROC-AUC 0.9622.
The 95% Wilson interval for 58/60 is 88.6% to 99.1% (0.8864 to 0.9908).
That headline is one split of 60 videos.

## The test is small, and it is one split

The test set is 30 real videos and 30 fake videos from a single 70/15/15
split, seed 42, of a 200-video-per-class cap. There is no second seed and
no cross-validation. One video changes the accuracy by 1/60.

The dataset is DeepFakeDetection (DFD) only. There is no cross-dataset
test, so the number says nothing about other generators.

## Actor and scene can cross the split

In DFD, a manipulated clip is made from an original clip of the same actor
and scene. This project splits real videos and fake videos independently.
A fake in the test set can share its actor and scene with the source real
video in the training set, and the other way around. The split does not
control for that. The background-ring stream sees the scene with the face
masked out, so it is particularly exposed to scene identity. Whether that
overlap raised the reported accuracy was not measured.

## The test set was scored more than once

Each fusion script chooses its weights on the validation set and then
scores the test set. The notebook ran that test score for the two-stream
fusion, again for the three-stream mean fusion, and again for the final
video-level temporal fusion, while the fusion method was still changing.
Single-stream test evaluations were also printed during development. The
weights of any one script were not fit on the test videos. The test set
was still consulted repeatedly, so the final choice of fusion was not
made with a sealed test set.

The temporal score inside the final fusion is a linear classifier on three
features of the frame probabilities (mean, standard deviation, and max).
That classifier is fitted on the validation videos, and the fusion weights
are then chosen on those same validation videos. The validation F1 of the
final fusion (0.9231) is therefore higher than a clean hold-out would be.
The test videos are not used to fit that classifier.

## "Temporal" is a still image of motion

The temporal stream is a 2D ResNet-18 on an optical-flow magnitude image
between frames sampled one second apart. It is not a sequence model. After
that network, the final fusion uses a linear classifier on summary
statistics of its frame scores. Averaging those scores, or passing them
through that linear layer, does not turn the stream into a model of order
in time.

## A fresh extraction can differ

The Colab run that produced these numbers used MediaPipe 0.10.14
(`mp.solutions` face detection). The extractor in this repository uses the
current MediaPipe Tasks face detector, because 0.10.14 has no wheel on
newer Python. The same video and the same seed can yield different crops.
A rerun on re-extracted frames can disagree with the table in
`docs/results.md` for that reason alone.

## The Streamlit demo is a different pipeline

`legacy/demo/app.py` should not be read as the evaluated model. It detects
faces with an OpenCV Haar cascade. It resizes each crop straight to 224×224,
while evaluation resizes to 256 and then centre-crops to 224. Its decision
rule is hand-written: a confident face score is used alone, and a
borderline score is blended as 0.8 face and 0.2 background, with an
optional temporal term of 0.1. For that temporal term it builds an RGB
absolute difference of frames. The evaluated temporal model was trained on
optical-flow magnitude images, so that demo input is outside the training
distribution of the temporal checkpoint.

## A score is not a finding about a person

A probability from this detector is an indicative score on a short research
clip. It is not evidence about a real person, and it is not a basis for an
accusation. The model can be evaded, and the error rate on this 60-video
subset does not transfer to a new source of video.

## What would make this stronger

- A split grouped by actor, so a fake and the real video it was made from
  cannot land in different splits.
- A cross-dataset test, for example Celeb-DF or FaceForensics++ (FF++),
  with the model left unchanged after the DFD run.
- More than one seed, and more than one split, with the test score
  reported for each.
- A temporal model that actually reads a sequence, in place of a 2D
  network on a single flow-magnitude image.
