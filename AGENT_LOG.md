# Verification log

## Stage 1

**Instruction.** Build a compact CLIP baseline that indexes the clips once, fits a 6 GB GPU and supports search in a fresh process.

**Check.** Codex sampled each supplied clip at 2 Hz and checked all 120 returned times against the expected half-second grid. For a separate variable-rate MP4 with a one-second starting offset, the input times were 1.00, 1.06, 1.47, 1.54, 1.82, 2.29, 2.80 and 3.30 seconds. The sampler returned 0.00, 0.54, 1.29, 1.80 and 2.30 seconds.

**Decision.** Use presentation timestamps relative to the first displayed frame. Preserve each sample's actual time when frames arrive between target boundaries.

**Independent scoring check.** A separate NumPy cosine calculation on the CPU index reproduced the five output rows within 0.00001 in score. Manual inspection of the contact sheet showed the same bus frame for Q02 and Q05. The query variants in the README were evaluated separately. The baseline keeps the original question and the resulting miss.

**Fresh-process check.** Indexed the same clips with IDs `room-7` and `west lot` in a directory containing a space. Moved that input directory, then invoked search with a new JSON file and a nested output path. “Rows of seats in a room indoors” returned `room-7` at 7 s. “A big white passenger bus in a parking lot.” returned `west lot` at 19.5 s. The persisted index was sufficient to produce both the results and the sheet.

## Stage 2

Asked Codex to freeze the old pipeline, inspect a miss in the original videos and measure one change. The original V4 frame at 52.5 s and a V1 frame at 4 s show different bags. That prompted a crop experiment with the model and sample times held fixed.
