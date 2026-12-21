# When a plausible frame is wrong

I ran the [submitted Stage 2 code](https://github.com/anshu2k24/AI2SEE/tree/aca75c291d33eb420c46da98dc763a2862869414) on [all 20 questions](baseline/queries.json) before changing search. The ranking stays fixed. The new decision is whether to return the winner.

[Baseline answers](baseline/answers.json) · [Baseline frames](baseline/contact_sheet.jpg) · [First rule](first/answers.json) · [Final answers](https://github.com/anshu2k24/AI2SEE/blob/57055289444926222b57748af3c157689029604c/answers.json) · [Final frames](https://github.com/anshu2k24/AI2SEE/blob/57055289444926222b57748af3c157689029604c/contact_sheet.jpg)

## Manual review

I counted a positive as correct only when the requested evidence was visible at the returned time. For an absent request, only `NOT_FOUND` counts. The first rule rejected all four absent requests but also lost three good frames. The final rule recovered those three at the cost of accepting Q14.

| Run | Absent rejected | Genuine rejected | Correct visible matches | Correct overall |
| --- | ---: | ---: | ---: | ---: |
| Stage 2 | 0/4 | 0/16 | 13/16 | 13/20 |
| First rule | 4/4 | 3/16 | 10/16 | 14/20 |
| Final | 3/4 | 0/16 | 13/16 | 16/20 |

“Kept” means the exact baseline clip, time and score were returned. “Rejected” means the JSON contains only the ID and `NOT_FOUND`.

| Query | Baseline clip @ seconds | First | Final | What I checked |
| --- | --- | --- | --- | --- |
| Q01 | V1 @ 28.5 | Rejected | Kept | Waiting room with multiple benches |
| Q02 | V2 @ 20 | Kept | Kept | White bus passing the parked vehicles |
| Q03 | V2 @ 38 | Kept | Kept | Cyclist near the right edge |
| Q04 | V1 @ 17 | Rejected | Kept | Person seated on the pink bench by the window |
| Q05 | V2 @ 54 | Kept | Kept | Pedestrian moving left after the vehicles pass |
| Q06 | V1 @ 28.5 | Kept | Kept | Camouflage bag on the back bench |
| Q07 | V2 @ 28 | Kept | Kept | Small red hydrant on the grass |
| Q08 | V3 @ 12.5 | Rejected | Kept | Metal drink dispensers beside the bleachers |
| Q09 | V4 @ 58.5 | Kept | Kept | Orange packets on the table |
| Q10 | V3 @ 10 | Kept | Kept | Person in red left of the chairs |
| Q11 | V4 @ 27 | Kept | Kept | Person bending over the bag |
| Q12 | V3 @ 56.5 | Kept | Kept | **Late.** The reach is visible at 44–45 s |
| Q13 | V4 @ 9 | Kept | Kept | Rising between 8.5 and 9.5 s |
| Q14 | V3 @ 50.5 | Rejected | Kept | **Absent.** The cyclist is outside in V2. Only walkers cross the gym |
| Q15 | V4 @ 30 | Kept | Kept | **Wrong clip.** The sign stands at the far left of V1, visible at 6 s |
| Q16 | V2 @ 24 | Rejected | Rejected | **Absent.** The passing bus is white, visible at 20 s |
| Q17 | V1 @ 34.5 | Kept | Kept | Light handbag beside the seated person in a light top |
| Q18 | V4 @ 52.5 | Rejected | Rejected | **Absent.** No bright yellow motorcycle helmet in the hallway |
| Q19 | V4 @ 52 | Kept | Kept | **Late.** The customer reaches at 51–51.5 s and has withdrawn their hand at 52 s |
| Q20 | V1 @ 6 | Rejected | Rejected | **Absent.** No red bicycle beside the pink bench |

## Calibration and separate evaluation

I used Q02, Q03, Q05, Q06, Q07 and Q11 as positive examples and wrote [six additional negatives](negatives.json). The six change a colour, location or object in familiar scenes. They are excluded from the 20-query totals.

| Initial calibration | Genuine kept | Absent rejected |
| --- | ---: | ---: |
| Score ≥ 0.23 | 6/6 | 0/6 |
| Peak ≥ 1.5 standard deviations above the frame mean | 6/6 | 1/6 |
| Score and clip check | 6/6 | 3/6 |
| Score, clip and colour checks | 6/6 | 5/6 |

I rounded down from the lowest genuine score (0.2365) and standardised peak (1.505). The peak test caught only N3, already caught by the clip check. For each phrase I initially took the best full frame or tile in each clip. The largest genuine gap between the best clip and the chosen clip was 0.0117. Three location conflicts had gaps of at least 0.0250. I chose 0.02. Alternative colours gained at most 0.0032 on the genuine items and at least 0.0136 on the wrong colours, so I chose 0.01. The invented horse rider still matched the cyclist.

**Separate evaluation on Q14–Q20.** I knew the question text and had seen the four scenes. I committed the [first rule](https://github.com/anshu2k24/AI2SEE/tree/bb68b3aa2c7e535a01a5842ed0ef009f092f3f8f) before scoring it on those seven. All seven presence decisions were correct. Only **5/7** answers were correct at frame level because Q15 and Q19 missed their targets. The other seven earlier queries outside calibration lost Q01, Q04 and Q08, leaving **3/7** correct at frame level. Q12 was already a miss.

## Recovering earlier matches

I recorded the [selection procedure](https://github.com/anshu2k24/AI2SEE/blob/8419be9e285df6552f8db6229722a3daa6117dc9/AGENT_LOG.md) before comparing four phrase scores. I used Q01–Q13 for the regression check and N1–N6 to break ties. Each margin rounds the largest earlier gap up to the next hundredth. The score floor and colour margin stay fixed.

| Phrase scoring | Largest earlier gap | Margin | Earlier retained | N1–N6 rejected |
| --- | ---: | ---: | ---: | ---: |
| Strongest single view | 0.04764 | 0.05 | 13/13 | 3/6 |
| One third scene, two thirds best tile | 0.03776 | 0.04 | 13/13 | 4/6 |
| Equal weights | 0.03606 | 0.04 | 13/13 | 4/6 |
| Scene alone | 0.03706 | 0.04 | 13/13 | 3/6 |

The Stage 2 weighting won the tie by the recorded order. On replay the seven newer queries gave **6/7** correct presence decisions and **4/7** correct frames or rejections. Q14's cyclist gap was 0.0336, below 0.04. The rule accepted the gym despite the cyclist being elsewhere. Q16 and Q18 failed the colour check. Q20 failed both checks. I had already seen the initial evaluation, so this replay is descriptive. These figures cover four familiar videos.

## Cost and limitations

The four-clip index was unchanged (480 samples, 36,440,446 bytes). On the RTX 3050 with cached FP16 CLIP weights the baseline averaged 4.76 ms per warm query. The final run averaged 17.01 ms and a repeat averaged 17.67 ms. Peak PyTorch search allocation rose from 321.4 to 322.2 MiB. Search encodes the extra phrases in one additional text batch per candidate above the floor. Times exclude model setup and writing the sheet.

The English phrase split can miss attributes. A colour preference only signals conflicting evidence. It cannot establish that a helmet exists. Agreement within a clip also allows objects seen at different moments to appear related. The rule can reject a candidate but cannot recover a better timestamp.
