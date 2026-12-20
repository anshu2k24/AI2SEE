# Changelog

## Stage 2

- Saved the frozen four-clip run before changing the index.
- Added overlapping tiles, movement-centred views and whole-frame scoring for spatial comparisons.
- Added regression checks, side-by-side evidence, timings and a review of all 13 predictions.

## Stage 1

- Added timestamp-based frame sampling and CLIP search over a persistent index.
- Recorded the initial CPU run and investigated Q05 with three wording changes.
- Compared FP16 on an RTX 3050 against CPU FP32. Selected the GPU run for the saved results after confirming that all top frames matched.
