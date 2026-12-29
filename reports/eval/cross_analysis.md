# Cross-analysis: 3 OpenRouter passes + local inkling (hard set X10–X21)

Per-point table: `reports/eval/cross_analysis_points.tsv` (run, case, point, first stage lost, overlap, in hits, read,
unfair). Script: `scripts/cross_analysis.py` (re-scores the saved runs with the current scorer, κ/hyphen fix included).

Runs: or1 = `20261223-or-all` (before the number hint and the (E6) citation fix); or2/or3 = `-r2`/`-r3` (same code,
true repeats); local = `20261223-inkling-final` + X10 (`inkling-smoke`, older code) + X16 (`inkling-x16-check`);
local X12 was cut off by the answer cap bug; local X18–X21 still running when this was written.
All: inkling-2-mini, OpenRouter pinned to inference-net/nvfp4, zero data retention.

## Totals

| run | points | without X16 p2,p5 | also without X11 p1, X20 p5 | per-question time (sum) | cost |
|---|---|---|---|---|---|
| or1 | 67/88 | 67/86 | 67/84 | 1247 s | $0.125 |
| or2 | 73/88 | 72/86 | 72/84 | 1133 s | $0.112 |
| or3 | 68/88 | 67/86 | 67/84 | 1067 s | $0.106 |
| mean OR | 69.3/88 (79%) | 68.7/86 | 68.7/84 (82%) | | |
| baselines | 38/88, 41/88 | | | | |

## Per question (OpenRouter mean, range; local)

| q | n | OR mean | range | local |
|---|---|---|---|---|
| X10 | 7 | 5.67 | 5–6 | 7 (older code) |
| X11 | 7 | 5.33 | 4–6 | 6 |
| X12 | 9 | 7.67 | 7–8 | 1 (cut off) |
| X13 | 7 | 6.33 | 6–7 | 7 |
| X14 | 6 | 4.33 | 3–5 | 3 |
| X15 | 8 | 4.67 | 4–5 | 7 |
| X16 | 7 | 5.00 | 3–6 | 6 |
| X17 | 8 | 8.00 | 8–8 | 8 |
| X18 | 8 | 6.33 | 6–7 | running |
| X19 | 7 | 6.00 | 6–6 | running |
| X20 | 7 | 3.33 | 3–4 | running |
| X21 | 7 | 6.67 | 6–7 | running |

Points across the 3 OpenRouter passes: 58 found every time, 18 sometimes, 12 never.

## Where points are lost (first stage)

| stage | or1 | or2 | or3 | local (8 q) |
|---|---|---|---|---|
| 1 never in search hits | 0 | 0 | 0 | 0 |
| 2 in hits, not opened | 14 | 12 | 16 | 5 |
| 3 read, cut before the answer | 0 | 0 | 0 | 0 |
| 4 in evidence, left out of the answer | 7 (3 near) | 3 (1 near) | 4 (1 near) | 9 (incl. X12's 8) |

Unopened gold passages (47 cases): median rank 35; 20 at rank ≤ 20, 15 at 21–60, 12 above 60. The exact gold passage
was in the hits in 24; its snippet showed the fact in 9.

## After the reading changes (2026-12-23, OpenRouter copy, code frozen in scratchpad `or_src_frozen_opt`)

Changes (each switchable in `config/searchfirst_v2.yaml`): `read_abstracts` (abstract of every named paper before the
first analysis; papers with no abstract node get their first passage), `read_before_search` + `dry_searches: 2`,
`snippets_are_leads` (values without [E#] are marked unread in the run log; a `done` on them is sent back once, with
their sections opened by code). Prompt (analyse, tools mode) gained: "Snippets are leads, not evidence: a value you saw
only in a snippet must be read (open its section) before you give it in `found` with its [E#], or say done. When
snippets bear on a missing item, read those sections before searching again; search only for what no shown snippet
covers."

| run | points | fair (86) | evidence tok/q | rounds/q | time (sum) | calls | cost |
|---|---|---|---|---|---|---|---|
| or1 / or2 / or3 | 67 / 73 / 68 | 67 / 72 / 67 | 7536 / 8828 / 7257 | 5.2 / 5.3 / 4.8 | 1247 / 1133 / 1067 s | 120 / 113 / 100 | $0.125 / 0.112 / 0.106 |
| opt1 / opt2 / opt3 | 73 / 70 / 71 | 72 / 70 / 71 | 8644 / 7828 / 7134 | 4.6 / 4.7 / 4.8 | 819 / 810 / 922 s | 88 / 89 / 108 | $0.101 / 0.101 / 0.105 |

Mean 71.3 vs 69.3 (vs 70.5 for or2/or3, the same code minus these changes). Loss stages: not opened 14/12/16 -> 9/12/11;
left out 7/3/4 -> 6/6/6. Rule firing in 36 runs: abstracts 36, snippet values marked 23, done sent back 1, dry search
turned into a read 1 - the gain comes mostly from the abstracts and the prompt wording.

Per question, old mean -> new mean: X10 5.67->5.00, X11 5.33->4.67, X12 7.67->8.33, X13 6.33->6.33, X14 4.33->3.67,
X15 4.67->6.67, X16 5.00->5.33, X17 8->8, X18 6.33->6.67, X19 6.00->6.33, X20 3.33->4.00, X21 6.67->6.33.

Easy 38: 29 pass / 8 partial / 0 fail (re-scored) -> 32 / 4 / 1. Up: B01, B02, C03, F03. Down: F04 partial->fail
(the answer no longer says "outperforms Gopher"; 1.4T tokens missed both times), I01 pass->partial (the answer
describes the figure but does not name "Figure 1"). Both are answer wording, not reading.

Citations: every [E#] in all 36 hard answers names a real evidence item; no parenthesised citations; easy 38/38
citations ok, none removed. All calls served by InferenceNet; no errors or retries.

Local inkling, complete: X18 6, X19 6, X20 4, X21 7 -> 68/88 with X12 at 1 (cap bug; repeat running).
