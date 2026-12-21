# Changelog

## Stage 4

- Grouped retrieval code, tests, benchmarks and documentation. Added a narrated walkthrough and charts from the measured runs.
- Added before/after constraints, subject and location checks, and temporal scoring of brief interactions.
- Combined text encoding for ranking and verification. Added a synchronized benchmark with a separate-call control.
- Saved [measurements and failure analyses](docs/REPORT.md), all 24 answers and the updated evidence sheet.

## Stage 3

- Saved all 20 predictions from the submitted Stage 2 code before changing search.
- Added rejection for weak scores, inconsistent locations and conflicting colours. The index and CLI are unchanged.
- Recorded both rejection runs, including the lost matches and the regression check. Rejected candidates are labelled on the evidence sheet.

## Stage 2

- Saved the frozen four-clip run before changing the index.
- Added overlapping tiles, movement-centred views and whole-frame scoring for spatial comparisons.
- Added regression checks, side-by-side evidence, timings and a review of all 13 predictions.

## Stage 1

- Added timestamp-based frame sampling and CLIP search over a persistent index.
- Recorded the initial CPU run and investigated Q05 with three wording changes.
- Compared FP16 on an RTX 3050 against CPU FP32. Selected the GPU run for the saved results after confirming that all top frames matched.
