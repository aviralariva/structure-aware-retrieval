# Held-out set Y01–Y15 (107 points): 3 OpenRouter Inkling passes, 2026-12-23

Setup: code frozen as or_src_frozen_cont (only the scorer's manual_check flag was added). Notes and repair off. Tables in reads, read-first and the cut-off continuation on. k=128, inference-net/nvfp4, ZDR, 4 workers, --max-usd 2 per pass. reasoning.max_tokens is accepted but not enforced (a cap of 150 still produced about 1.7k thinking tokens), so the answer call used answer_thinking_cap=0 (effort=medium) with the continuation.
Runs: reports/eval/20261223-or-hold-r1, -r2, -r3.

## Points per question (as scored)
| | Y01 | Y02 | Y03 | Y04 | Y05 | Y06 | Y07 | Y08 | Y09 | Y10 | Y11 | Y12 | Y13 | Y14 | Y15 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| max | 6 | 7 | 7 | 7 | 5 | 8 | 7 | 7 | 7 | 8 | 8 | 8 | 8 | 7 | 7 | 107 |
| r1 | 6 | 7 | 5 | 7 | 1 | 8 | 7 | 6 | 4 | 8 | 7 | 8 | 8 | 7 | 7 | 96 |
| r2 | 6 | 7 | 6 | 7 | 4 | 8 | 7 | 5 | 5 | 8 | 7 | 8 | 7 | 6 | 7 | 98 |
| r3 | 6 | 7 | 5 | 7 | 4 | 8 | 7 | 6 | 4 | 7 | 7 | 8 | 8 | 7 | 7 | 98 |

As scored: mean 97.3/107 (91%), range 96–98. Old hard set, same agent: 79–82%.
Hand-judged: 103/100/103, mean 102 (95%). Each pass has one borderline point (Y09.1) not counted. Old set (tables pass) judged with the same strictness: 72 → 73/88 (83%), 73/86 (85%) without its 2 known unfair points.

## Is the new set easier? Points split by whether the fact is in the paper's abstract or summary
| | in abstract/summary | only deeper in the paper |
|---|---|---|
| new set: share of points | 50/107 (47%) | 57/107 |
| new r1 / r2 / r3 | 92% / 86% / 90% | 87% / 96% / 92% |
| old set: share of points | 24/88 (27%) | 64/88 |
| old tables / opt1 / opt2 / opt3 | 100% / 100% / 95% / 95% | 75% / 76% / 73% / 75% |
Yes. The new set has almost twice the share of abstract facts, and its deeper facts are also found far more often (87–96% vs 73–76%). The 91% shows the new set is easier; it does not show the agent improved.

## Loss stages (as scored, 3 passes, 29 lost points)
left out of the answer 15, never opened 10, never in the hits 4. Many of these are scorer misses (see below). Of the genuine losses: 3 never opened (Y05.5, ClimODE Table 1) and the rest left out.

## Table-only facts (11 points × 3 passes)
As scored 27/33; by hand 30/33. Only Y05.5 (parameter counts, ClimODE Table 1) is really missed, in all three passes: the agent read Table 7 but not Table 1 and wrote "the evidence does not give exact parameter numbers".

## Cut-offs: none in 400 calls; no continuation call was needed.

## Hand check of the two "not reported" points: correct in all six answers
- Y06.8 r1 "The table does not list GenCast or AIFS." r3 also lists the model rows it does have.
- Y12.8 r1 "North Indian Ocean results in GenCast? No." r3 "The GenCast paper's tropical cyclone evaluation is global … with no mention of the north Indian Ocean."

## Citation check (scored points with numbers)
For 200 of 209 numbers the cited [E#] passage contains the number. In the other 9, the number is right and present in another evidence item, but the cite points to a neighbouring item, e.g. the HyDE abstract instead of its table (Y04 r2) or WB2 Table 1 instead of NeuralGCM Table G6 (Y06 r3). About 120 number sentences carry their cite only at the end of the paragraph.

## Scoring problems (listed, not changed; as-scored totals above are the official ones)
- Y05.1–Y05.4: "Z500" in the point makes the scorer demand a literal "500"; the r1 answer had all the values but wrote "z". Y05.1 also scored through a loophole: the bracket "(direct)" became an alternative on its own.
- Y09.7: point requires "69,000"; answers give the exact 69,678 and 91.3% novel (missed in 3/3).
- Y03.1, Y03.6, Y09.3, Y11.4 (r3), Y14.5 (r2): the content is right but the wording falls below the 60% keyword overlap ("new epitopes" vs "novel"; "over 1 M" vs "1.01 M").
- Y09.1 (borderline): answers give "768 Gb from 42 cattle" plus the Hi-C sample, not "over 800 Gb from 43".
- False hit: Y15.5 r2 scored through the bracket "(LPS+)" although the answer does not say M1 ≠ classically activated. Y13.8, Y15.2 and Y15.3 also scored through " or " or bracket alternatives, but a strict re-score agrees they are right.
Fix for later, if Avi agrees: remove "Z500" and brackets from points, write 69,000 as "69" plus "91", and add "new" as an alternative for "novel".

## Most common real failures
1. A finding given as numbers without its conclusion. Y08.2, 3/3: "placenta — only 6/810 ASVs classified as non-contaminant", but not that there is little evidence of a placenta microbiome.
2. "Not in the evidence" claimed for a fact in an unopened table. Y05.5, 3/3: "the evidence does not give exact parameter numbers for ClimODE or ClimaX".
3. Half of a two-part fact dropped. Y11.4: non-negativity given, energy conservation missing (r1, r2). Y10.4 r3: no dry-static-stability offset. Y13.2 r2: no "six malignancies".

## Cost and time
| pass | cost | input tokens | output tokens | calls | summed question time |
|---|---|---|---|---|---|
| r1 | $0.141 | 1.76M | 200k | 134 | 1498 s |
| r2 | $0.133 | 1.67M | 192k | 132 | 1260 s |
| r3 | $0.139 | 1.77M | 194k | 134 | 1258 s |
Total $0.41 (+$0.001 for the cap check).

## Against the old-set conclusions
Nothing contradicts them. Notes stay unnecessary, tables in reads work (30/33 table-only facts by hand), and no cut-offs occurred. Losses are still mostly points left out of the answer, plus one unopened table. The higher score comes from an easier set and should not be read as progress.
