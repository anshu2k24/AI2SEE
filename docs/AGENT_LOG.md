# Verification log

## Stage 1

**Instruction.** Build a compact CLIP baseline that indexes the clips once, fits a 6 GB GPU and supports search in a fresh process.

**Check.** Codex sampled each supplied clip at 2 Hz and checked all 120 returned times against the expected half-second grid. For a separate variable-rate MP4 with a one-second starting offset, the input times were 1.00, 1.06, 1.47, 1.54, 1.82, 2.29, 2.80 and 3.30 seconds. The sampler returned 0.00, 0.54, 1.29, 1.80 and 2.30 seconds.

**Decision.** Use presentation timestamps relative to the first displayed frame. Preserve each sample's actual time when frames arrive between target boundaries.

**Independent scoring check.** A separate NumPy cosine calculation on the CPU index reproduced the five output rows within 0.00001 in score. Manual inspection of the contact sheet showed the same bus frame for Q02 and Q05. The query variants in the [Stage 1 README](https://github.com/anshu2k24/AI2SEE/blob/bb164494018b330b88816fd5e8f74e90b7adf2e5/README.md) were evaluated separately. The baseline keeps the original question and the resulting miss.

**Fresh-process check.** Indexed the same clips with IDs `room-7` and `west lot` in a directory containing a space. Moved that input directory, then invoked search with a new JSON file and a nested output path. “Rows of seats in a room indoors” returned `room-7` at 7 s. “A big white passenger bus in a parking lot.” returned `west lot` at 19.5 s. The persisted index was sufficient to produce both the results and the sheet.

## Stage 2

Asked Codex to freeze the old pipeline, inspect a miss in the original videos and measure one change. The original V4 frame at 52.5 s and a V1 frame at 4 s show different bags. That prompted a crop experiment with the model and sample times held fixed.

**Review.** Codex compared the same 13 questions across 480 samples. The motion crop helped on the bag and chair actions but dropped the reference chairs for Q10. I kept full-frame ranking for explicit left/right comparisons. A separate NumPy check recovered all 26 selected rows and matched the saved scores to within 0.00001. The unit tests cover tile ownership, clip boundaries and preserving context for spatial comparisons.

**Remaining miss.** The original V3 footage shows the person reaching toward the drinks around 43–46 s. At the returned 56.5 s they are standing near another person. The summary records Q12 as a miss.

**Replay.** Ran search in a fresh process on the RTX 3050 using the saved index and cached weights offline. Both the 13 answers and the labelled contact sheet matched the original files byte for byte.

## Stage 3

**Instruction.** Save the submitted search on all 20 queries before adding rejection. Keep the evaluation separate from threshold selection.

**Check.** Codex reused the four-clip index with the unmodified Stage 2 search. Q01–Q13 match the previous JSON entries exactly. The baseline necessarily returns 20 frames. On the RTX 3050 it averaged 4.76 ms per warm query.

**Split.** Use Q02, Q03, Q05, Q06, Q07 and Q11 as known positives, plus six [constructed negatives](../results/stage3/negatives.json) based on the four scenes. Compare absolute score, relative score and checks for contradictory details. Prefer retaining the six genuine examples, then rejecting more false matches. Keep Q14–Q20 out of model selection. Their wording is known and the cameras are shared, so this tests new queries on familiar footage.

**Decision before evaluation.** Keep a 0.23 score floor, a 0.02 clip gap and a 0.01 colour gap. On both CPU and GPU, five constructed negatives were rejected and all six known matches were kept. The standardised peak only rejected N3, which the clip check already caught. Codex added tests for evidence split across clips, colour changes on a fixed view and excluding reference events from the extra prompts.

**First evaluation.** The [first rule](../results/stage3/first/answers.json) rejected all four absent requests, but it also discarded three clear earlier matches (Q01, Q04 and Q08). The highest similarity to an isolated phrase anywhere in another clip can be misleading. A complete scene and a small tile currently get equal say in that comparison.

**Regression check planned before the follow-up.** Keep the score and colour tests. Compare four ways of scoring a phrase on a frame, using only the 13 earlier queries for regression checks and N1–N6 for false matches. Try the strongest view, the Stage 2 scene/tile mix, equal weighting, and the whole scene alone. For each, round the largest positive clip gap up to the next hundredth, with 0.02 as the minimum. Require all 13 earlier requests to survive, then prefer the most rejected constructed negatives. Break ties in the order listed. Q14–Q20 are excluded from this calculation. Their first results have now been seen, so the follow-up is a replay.

**Regression result.** Both devices chose the Stage 2 scene/tile mix. At margins of 0.05, 0.04, 0.04 and 0.04 the four variants rejected 3, 4, 4 and 3 constructed negatives respectively. All retained Q01–Q13. The second variant wins the tie. I kept this choice for the replay.

**Verification.** Codex checked the sign, the drink table and the exchange at original resolution. At 51.5 s the seller and customer reach across the table. At 52 s the customer's hand is back, so Q19 is a timing miss. The GPU replay produced identical JSON and JPEG bytes. With the same stored vectors, a CPU run reversed all questions, changed every query ID and clip ID, and loaded the index from a path with a space. All 20 statuses and all accepted timestamps and remapped clip IDs agreed.

## Stage 4

**Role.** Codex implemented the changes, ran the experiments and tests, inspected frames and drafted this report. The candidate reviews the pull request and handles the assessment submission.

**Instruction.** Preserve Stage 3 across the 24 public requests. Check the order of the events in the footage before designing the ranking rule.

**Observation.** The [unchanged search](../results/stage4/stage3.json) reproduced Q01–Q20. In V2 at 35.5 s the apparent pedestrian is riding a bicycle. In V4 the customer bends at 27 s and stands with the bag at 36 s, but the leading “After” leaves the old verifier with an empty subject. In V3 at 56.5 s the walker has reached the other person. At 52 s the walker is still crossing the open floor.

**Plan.** Separate the target and reference, keep both in one clip and return the target time. Compare repeated search with identical ranking and verification on both sides of the speed experiment.

**Temporal check.** The first ordered run returned V2 at 48.5 and 19.5 s, V4 at 39 s and V3 at 50 s for Q21–Q24. Codex checked the full-resolution frames and adjacent samples. The walker in V2 is now on foot. The bus obscures the lift. The bag has moved from the floor to the customer's shoulder. The second walker in the gym is still in motion. Tests reverse the order and isolate clip boundaries, including a single-frame clip.

**Earlier misses.** A moving subject now has to agree at the chosen time, which rejected Q14. Giving a short location phrase its own score recovered the waiting-room sign. For brief reaches I tested raw motion, contrast against a standing description, and change within the most relevant tile. The last approach, using adjacent frames to locate contact, moved Q12 to V3 at 44.5 s and Q19 to V4 at 51.5 s. The tile and temporal weights were explored on these public examples. This is development evidence on fixed cameras.

**Speed experiment.** Codex suggested batching the target, references and verification phrases. Both modes encode the same texts on every request. After one warm-up pass, the single batch cut median latency from 5.93 to 3.64 ms. All 24 decisions and selected timestamps agreed. The largest absolute change in a returned score was 0.000189. The normal search command reproduced the batched answers exactly.

**Independent check.** The new index was byte-identical to the existing one. On CPU with the same image vectors, different video names, reversed order and different query IDs, all 24 decisions and times matched the GPU run. Two new phrasings placing a bus before a cyclist found the passing bus at 18 and 16 s. These checks used the same four clips.

**Documentation check.** After moving the code into packages, Codex compared all 12 original function bodies, ran 15 tests and replayed the queries on CPU. A fresh GPU build reproduced the saved answers and contact sheet byte for byte. The Q22 plot uses the target and reference scores before masking. The estimated cyclist boundary is 31 s, about three seconds after the first visible appearance. The demo uses an illustration and a synthetic voice.
