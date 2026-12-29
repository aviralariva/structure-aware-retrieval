# Tool usage: quick mode vs the full agent (saved runs only)

Written 28 Dec 2026. I used only saved runs: no model calls and no code changes.

## Data and caveats

- **81 questions** in four sets:

  | Set | Questions | Full-agent run | Quick run |
  |---|---|---|---|
  | X | 12 | `20261223-or-tab-x` | `20261228-or-quick-x` |
  | Y | 15 | `20261223-or-tab-y` | `20261228-or-quick-y` |
  | easy | 38 | `20261223-or-tab-easy` | `20261228-or-quick-easy` |
  | Z/L | 16 | `20261228-or-chains-full` | `20261228-or-chains-quick` |

  - Z02 crashed at the planning step, so it has no rounds. That leaves 80 questions in the round statistics.
- **Same settings in both modes:** the v2 agent, round cap 6, budget 12k, thinking 4000, effort medium.
- **Provider and date differ for X, Y and easy:**
  - Their full-agent runs used the InferenceNet provider (23 Dec).
  - Their quick runs used Inferact (28 Dec).
  - Z/L used Inferact for both.
  - The same model weights were served both times, but some of the difference may come from the provider.
- **Scores:**
  - Z/L: my hand marks.
  - X, Y and easy: the scorer's point recall. Easy has no point list, so I used its must-include rate.
  - The scorer can give a false pass (L01 quick) and miss partly correct answers. So a 0.05–0.15 difference on a single question is noise.
- **Useful evidence:** evidence the final answer cites.
  - Evidence the agent kept from search results (rather than read) is counted in the round where it was kept.
  - I did not mark each round against the scored points separately. The scorer's per-point evidence link (`in_evidence`) only exists for X and Y.

## How the tools work

- **The tools are Python functions in the same process, working on the store.** They are read-only, and there is no MCP server.
  - Code: `src/sar/agent/searchfirst_v2.py`, `explore`, around line 940; `searchfirst_tools.py`.
- **The model doesn't use native function calling.**
  - Each round, the analyse step returns JSON in its text (`json_mode=prompt`) with `found`, `missing`, `done` and a list of `actions` (`read`, `search`, `outline`, `neighbors`, `done`).
  - Our graph code checks the ids and runs the actions.
  - The searches are run by the graph itself, from the plan, from `queries` and from the recheck.
- **The tools themselves are almost free:**
  - all searches: 37 s in total
  - reads: about 0 s, except reads of sections too long to show whole, which go through a summary call
- **The time goes to model calls:**
  - analyse: 2,598 s
  - final answer: 1,971 s
  - summaries of long sections: 1,215 s
  - plan: 283 s

  These add up to most of the 6,105 s total.
- **So using fewer tools only saves anything if it means fewer rounds or smaller prompts.** Each analyse round averages 10.8 s and 19.7k prompt tokens (881 output tokens).

## 1. Groups

| Group | Questions | Full-agent score | Full: rounds, calls, seconds | Quick: seconds | Full: USD per question |
|---|---|---|---|---|---|
| quick ≥ full (within 0.05) | 49 (easy 30, X 7, Y 7, Z/L 5) | about the same as quick | 4.0, 4.9, 84 s | 11 s | 0.0084 |
| full better (by ≥ 0.15) | 25 (Z/L 8, Y 7, easy 6, X 4) | | 5.1, 6.4, 63 s | 13 s | 0.0127 |
| both weak (< 0.5) | 5 (L01, Z02, Z11, F04, S01) | | 5.2, 6.5, 64 s | 23 s | 0.0101 |
| close (in between) | 2 (X16, Y12) | | | | |

Mean score per set:

| Set | Full | Quick |
|---|---|---|
| X | 0.83 | 0.73 |
| Y | 0.90 | 0.75 |
| easy | 0.89 | 0.86 |
| Z/L | 0.74 | 0.50 |

- **Group 1 (quick ≥ full):** quick mode gets the same score about **8 times faster** (11 s vs 84 s).
- **Group 2 (full better):** the questions where the full agent is clearly needed. These are all of the long chains (L02–L04, Z04, Z07, Z08, Z10), plus Y03, Y04, Y05, Y09, Y13, Y14, X13, X14, X18, X21, and easy B03, B04, D01, I04, X02, Z01.

## 2. Group 1: the trails side by side

- **Quick:** one search, then the answer from the hits it cites.
- **Full agent:** the evidence it gathered round by round. The useful rounds are those that added evidence the final answer cites.

Means over the 49 questions:
- The last useful evidence came in **round 2.1**.
- After that came **1.9 more rounds**, with 1.2 tool calls, **17.8 s** and **41k analyse prompt tokens** per question.
- In 32 of 49, all cited evidence came in rounds 1–2.
- The other big cost is the final answer: on average it takes as long as all the rounds together (see section 4).

| Set | Q | Full | Quick | Quick: cited hits, s | Full: rounds, calls, s | Rounds adding cited evidence | Last useful round | After it: rounds, calls, s |
|---|---|---|---|---|---|---|---|---|
| X | X10 | 0.71 | 0.86 | 14, 10 | 4, 4, 122 | 1,2 | 2 | 2, 1, 23 |
| X | X11 | 0.57 | 0.57 | 8, 8 | 6, 8, 81 | 1,4 | 4 | 2, 2, 22 |
| X | X12 | 0.89 | 0.89 | 27, 19 | 6, 14, 250 | 1,2,3,4,6 | 6 | 0, 0, 0 |
| X | X15 | 0.75 | 0.75 | 14, 7 | 6, 7, 69 | 1,2,3 | 3 | 3, 2, 27 |
| X | X17 | 1.0 | 1.0 | 18, 13 | 5, 7, 112 | 1,2,3 | 3 | 2, 1, 34 |
| X | X19 | 1.0 | 1.0 | 22, 20 | 5, 6, 96 | 1,2,3 | 3 | 2, 1, 26 |
| X | X20 | 0.57 | 0.71 | 10, 5 | 3, 3, 32 | 1 | 1 | 2, 1, 13 |
| Y | Y02 | 1.0 | 1.0 | 8, 5 | 3, 3, 33 | 1 | 1 | 2, 1, 14 |
| Y | Y06 | 1.0 | 1.0 | 7, 5 | 3, 4, 32 | 1 | 1 | 2, 2, 10 |
| Y | Y07 | 1.0 | 1.0 | 17, 39 | 3, 5, 90 | 1,2 | 2 | 1, 1, 17 |
| Y | Y08 | 0.71 | 1.0 | 9, 14 | 6, 10, 386 | 1,2,3,4 | 4 | 2, 2, 15 |
| Y | Y10 | 0.75 | 0.75 | 14, 7 | 3, 5, 58 | 1,2 | 2 | 1, 0, 11 |
| Y | Y11 | 0.88 | 1.0 | 14, 12 | 3, 4, 78 | 1 | 1 | 2, 1, 20 |
| Y | Y15 | 1.0 | 1.0 | 12, 15 | 4, 6, 125 | 1,2 | 2 | 2, 1, 40 |
| easy | A01 | 1.0 | 1.0 | 5, 5 | 3, 3, 20 | 1 | 1 | 2, 1, 9 |
| easy | A02 | 1.0 | 1.0 | 4, 7 | 5, 6, 159 | 1,2 | 2 | 3, 2, 27 |
| easy | A03 | 1.0 | 1.0 | 3, 4 | 5, 6, 42 | 4 | 4 | 1, 0, 9 |
| easy | A04 | 1.0 | 1.0 | 28, 21 | 4, 4, 50 | 1 | 1 | 3, 2, 28 |
| easy | B01 | 1.0 | 1.0 | 7, 7 | 4, 4, 39 | 1,2 | 2 | 2, 1, 12 |
| easy | B02 | 0.5 | 1.0 | 3, 3 | 5, 5, 28 | 1,2,3 | 3 | 2, 1, 9 |
| easy | C01 | 1.0 | 1.0 | 11, 11 | 3, 3, 56 | 1 | 1 | 2, 1, 21 |
| easy | C02 | 1.0 | 1.0 | 8, 8 | 3, 3, 46 | 1 | 1 | 2, 1, 16 |
| easy | C03 | 1.0 | 1.0 | 27, 17 | 5, 6, 108 | 1,2,3 | 3 | 2, 1, 34 |
| easy | C04 | 1.0 | 1.0 | 5, 4 | 3, 3, 38 | 1 | 1 | 2, 1, 17 |
| easy | D02 | 1.0 | 1.0 | 11, 9 | 4, 4, 112 | 1,2 | 2 | 2, 1, 19 |
| easy | D03 | 1.0 | 1.0 | 3, 4 | 2, 3, 26 | 1 | 1 | 1, 1, 10 |
| easy | D04 | 1.0 | 1.0 | 6, 10 | 4, 4, 60 | 1,2 | 2 | 2, 1, 21 |
| easy | F01 | 1.0 | 1.0 | 3, 2 | 4, 4, 37 | 1,2 | 2 | 2, 1, 16 |
| easy | F02 | 1.0 | 1.0 | 4, 2 | 3, 3, 29 | 1 | 1 | 2, 1, 14 |
| easy | F03 | 1.0 | 1.0 | 7, 6 | 4, 4, 105 | 1 | 1 | 3, 2, 35 |
| easy | F05 | 0.67 | 0.67 | 8, 6 | 3, 3, 76 | 1 | 1 | 2, 1, 16 |
| easy | I01 | 1.0 | 1.0 | 6, 6 | 2, 3, 28 | 1 | 1 | 1, 1, 10 |
| easy | I02 | 1.0 | 1.0 | 5, 7 | 3, 3, 32 | 1 | 1 | 2, 1, 17 |
| easy | I03 | 1.0 | 1.0 | 2, 6 | 3, 3, 28 | 1 | 1 | 2, 1, 11 |
| easy | M01 | 0.67 | 1.0 | 9, 10 | 6, 7, 45 | 1 | 1 | 5, 5, 30 |
| easy | M02 | 1.0 | 1.0 | 15, 16 | 5, 6, 116 | 1,2,3 | 3 | 2, 1, 31 |
| easy | N01 | 1.0 | 1.0 | 10, 9 | 1, 1, 13 | - | 0 | 1, 1, 7 |
| easy | N02 | 1.0 | 1.0 | 3, 4 | 6, 5, 33 | 5 | 5 | 1, 0, 3 |
| easy | S02 | 0.5 | 1.0 | 5, 6 | 4, 7, 192 | 1,2 | 2 | 2, 3, 10 |
| easy | S03 | 1.0 | 1.0 | 4, 3 | 3, 3, 24 | 1 | 1 | 2, 1, 12 |
| easy | W01 | 1.0 | 1.0 | 16, 23 | 5, 5, 521 | 1,3 | 3 | 2, 0, 88 |
| easy | W02 | 0.75 | 1.0 | 12, 12 | 2, 2, 24 | 1 | 1 | 1, 0, 7 |
| easy | W03 | 1.0 | 1.0 | 11, 34 | 4, 5, 272 | 1,2,3 | 3 | 1, 0, 12 |
| easy | X01 | 0.67 | 0.67 | 11, 15 | 4, 4, 51 | 1,2 | 2 | 2, 1, 17 |
| ZL | Z03 | 0.8 | 0.8 | 3, 5 | 5, 6, 30 | 1,3 | 3 | 2, 1, 5 |
| ZL | Z05 | 1.0 | 1.0 | 3, 7 | 3, 4, 21 | 1 | 1 | 2, 1, 12 |
| ZL | Z06 | 0.5 | 0.5 | 3, 50 | 6, 9, 35 | 1,5 | 5 | 1, 1, 4 |
| ZL | Z09 | 1.0 | 1.0 | 2, 7 | 5, 6, 23 | 1,3 | 3 | 2, 1, 9 |
| ZL | Z12 | 0.83 | 0.83 | 3, 3 | 6, 9, 27 | 4 | 4 | 2, 3, 5 |

**Why rounds come after the last useful one**
- The analyse step said `done` in 54 questions. In 42 of them, the graph ran more rounds anyway: a "recheck" round with a fresh search, followed by another analyse.
- Those recheck rounds almost never add cited evidence (see the stopping rules in section 5).

## 3. Where the full agent did worse than quick

The scorer has quick ahead by more than 0.05 on 9 questions: X10, X20, Y08, Y11, B02, M01, S02, W02 and L01. On each, the gap is one point. I looked at which points quick found and the full agent didn't:

- **The evidence was read, but the point was lost in the final answer (2):**
  - X10: ERA5 1979–2015.
  - Y08: decontam found no placenta microbiome.
  - Both points were in the full agent's evidence. Its long answers (15,000 output tokens on X10, then a continuation) left them out.
- **Read narrowly, and the wider hits were lost (4):**
  - X20: VirFinder AUROC.
  - Y08: 11 classifiers on 846 species.
  - Y11: energy conservation in the random forest.
  - M01: BGE M3 is also a 2024 paper.
  - In each case the full agent read 2–3 whole sections and kept no more than about 30 hits after round 1. Quick's answer is built from all 128 hit snippets, which cover more papers.
  - This is a trade-off: evidence goes deeper but gets narrower.
- **Wording only (3):** B02, S02 and W02. Quick's answer happened to use the expected keyword. L01's quick lead is a false pass by the scorer.
- **No case of a wrong turn:** after the first round, the extra rounds never led the agent away from evidence it already had. The losses come from narrowing (dropped hits) and from the answer step.

## 4. Tools and model calls

There are **zero `neighbors` calls in all 80 questions**, for any edge type.

Per tool, for group 1 (quick ≥ full, 49 questions) and group 2 (full better, 25):

| Tool / kind | G1: calls | G1: share with nothing new | G1: share cited | G1: average tokens | G2: calls | G2: share with nothing new | G2: share cited | G2: average tokens |
|---|---|---|---|---|---|---|---|---|
| search, plain (queries per call) | 38 (2.3) | – | – | – | 26 (2.2) | – | – | – |
| search, scoped to papers (queries per call) | 70 (2.8) | – | – | – | 44 (2.5) | – | – | – |
| read section | 261 | 5% | 88% | 1,034 | 137 | 2% | 85% | 1,131 |
| read table | 17 | 6% | 88% | 677 | 26 | **31%** | 65% | 789 |
| read figure | 10 | 40% | 60% | 49 | 3 | 33% | 67% | 33 |
| read passage | 10 | 20% | 70% | 356 | 0 | | | |
| read paper | 0 | | | | 1 | 0% | 100% | 337 |
| outline | 15 | | | | 15 | | | |
| neighbors (any edge) | **0** | | | | **0** | | | |

Notes on the table:
- **Search:** 0.15–0.24 s per call.
- **Repeats** over all 80 questions:
  - repeated outline of the same paper: 14 of 41 outline calls (34%)
  - re-read of an id already read: 19
  - read refused because it was already in the evidence: 15
  - identical query text: 0 of 488
- **Invalid ids: 4.** These were table or figure ids that don't exist or have the wrong form (`2401.18059:tab4` twice, `1506.04214:fig2`, `PMC5496738/tab1`).
- **Budget cut-offs: none.** No call was cut by the evidence budget (`over_budget` was empty in all 357 explore steps).
- **Outline:** 41 calls. In 22 cases the next round read a section of the same paper, and 19 of those sections were cited. So outline is useful about half the time, but it always costs a whole round to use.

**Long sections**
- Reading a section that's too long to show whole runs a summary call over it: 124 calls in only 8 questions (X12, Y08, Y15, S02, W01, W03, A02, Z07). They took **1,215 s, 20% of all the full agent's time**. W01 alone took 520 s, against 23 s for quick, at the same score.

**Model calls**

| Call | Prompt tokens (mean) | Output tokens (mean) | Seconds |
|---|---|---|---|
| plan | 1,644 | 462 | 3.5 per question |
| analyse | 19,667 | 881 | 10.8 per round, 357 rounds |
| final answer | | | 1,971 s in total (32% of all time); X10 used 15,000 output tokens before a continuation |

Group 1 and group 2 use the same tools in similar ways. Group 2 does a little more per question (6.4 calls vs 4.9) and reads more tables, and its table reads come back empty more often. The long chains need table reads and the later rounds, so the cuts below avoid rounds 3–6 of questions that are still finding things.

## 5. Stopping rules, simulated on the saved runs

Each rule only uses what was known at that point in the run. "At risk" means questions where the rule would have dropped evidence that the final answer cited. Points can't be recomputed without rerunning, so the at-risk count is an upper bound on the questions that could lose points.

The rules were tested on 80 questions, 357 rounds and 3,851 s of round time.

| Rule | Questions it stops early | Rounds saved | Seconds saved | Analyse prompt tokens saved | At risk |
|---|---|---|---|---|---|
| stop at the first `done` (no recheck) | 42 | 43 | 430 | 1.41M (20%) | **1** (B04: one cited section from round 3) |
| stop when the critique lists nothing missing | 42 | 45 | 443 | 1.44M | 1 (B04) |
| nothing missing after round 1 | 0 | 0 | 0 | 0 | 0 (round 1 always lists something missing) |
| stop after 2 rounds with no new evidence | 16 | 36 | 240 | 0.50M | 6 (A03, B03, N02, Z06, Z11, Z12) |
| stop after 1 round with no new evidence | 72 | 148 | 1,145 | 3.15M | 26, including L02, L03, L04, Z08, Y04 |
| cap at 5 rounds | 27 | 27 | 277 | 0.54M | 2 (X12, L03) |
| cap at 4 rounds | 39 | 66 | 569 | 1.45M | 10, including L02–L04 |
| cap at 3 rounds | 56 | 122 | 1,074 | 2.59M | 20 |

**A quick-first route** (start in quick mode, and run the full agent only if the quick answer says something is missing):
- The quick answer says something is missing in **59 of 81** questions, so the route would run both in most cases.
- Score: 68.8 vs 69.0 for the full agent alone, summed over questions.
- Time: 5,948 s vs 6,127 s, **only 3% saved**.
- It would lose two questions where quick wrongly claimed it had everything: I04 and easy Z01.
- With a perfect "is anything missing" signal, the 49 group-1 questions would take about 11 s instead of 84 s each. That would cut about 60% of the total time. **This is a guess:** the signal we have today is poor.

## 6. Proposals, ranked by saving and risk

Each is marked **fact** (measured on the saved runs) or **guess**. None is implemented.

1. **Stop at the first `done`, with no recheck round.**
   - What changes: when analyse says `done` and lists nothing missing, go straight to the answer. If a check is wanted, do it in the graph without a model call: for example, check that every sub-question has a `found` entry with an E-id.
   - Saving (fact): 43 rounds, 430 s (7% of all time), 1.4M analyse prompt tokens (20%), in 42 of 80 questions.
   - At risk (fact): B04, one cited section.
   - Test: rerun easy and Y in full mode, and compare points and seconds per question.
2. **Cap and focus the final answer.**
   - What changes: limit the answer's length and its thinking (`answer_thinking_cap` is 0 today), and give it a checklist of the asked items (the analyse `found` list) so points aren't dropped.
   - Saving (guess): a large part of the 1,971 s spent on answers; X10 alone used 15,000 output tokens. It would also fix the "lost in answer" cases (X10, Y08, Z07, Z12).
   - Risk: long multi-part answers (L02, L03) get cut off. Test with a cap of 2,000–4,000 tokens on X and Z/L.
3. **Replace long-section summaries with targeted passages.**
   - What changes: when a section is too long, return its best 2–3 passages for the missing item (by search within the section) and its table list, instead of summarising the whole section.
   - Saving: 1,215 s (20% of time, fact) in 8 questions; W01 and W03 would fall from 520 s and 272 s to the usual 40–60 s (guess).
   - Risk: a fact sitting outside the chosen passages. Test on those 8 questions.
4. **Have `read` return the paper's outline and table list.**
   - What changes: a read also returns the paper's section headings and table/figure ids. This makes the separate `outline` call unnecessary and stops the 4 made-up table ids.
   - Saving (fact): 41 outline calls, each costing a round before it is used; 14 were repeats.
   - Saving (guess): about 0.5 rounds per question in the questions that use outline; each round is about 11 s and 20k tokens.
   - Risk: longer read output, about 100–200 tokens per paper. Test on Z/L and Y, where outline is used most.
5. **Replace `neighbors` with automatic citation links.**
   - What changes: `neighbors` is never used (0 calls in 80 questions). Drop it from the tool list. When a read passage contains a citation marker and the passage has known cited papers, list those papers as leads automatically. This is a single "follow citation" mechanism instead of a tool the model has to choose.
   - Saving: a shorter tool menu in every analyse prompt (fact: small).
   - Gain (guess): L01's 6 points, and Z01's extra rounds.
   - Risk: low. Test on L01, Z01 and L04.
6. **Table cell lookup** (guess).
   - What changes: a tool that returns given rows and columns of a table, and that merges tables split on one page.
   - Where it helps: table reads in group 2 return nothing new 31% of the time, and the L03 split-table miss.
   - Saving: small in time, but it protects points on the long chains. Test on L03, Z03, X14 and Y03.
7. **Quick first, then continue only if something is missing.**
   - What changes: not worth doing with today's signal, since only 3% is saved (fact). It becomes worthwhile if the quick answer step also returns a short structured coverage list (sub-question → covered or not). Then a missing item, rather than any hedge, triggers the full agent.
   - Saving (guess): up to about 60% of time on sets like easy.
   - At risk (fact): I04 and easy Z01, where quick wrongly claimed it had everything. Test: add the coverage list to quick mode and replay all 81 questions.
8. **Do not cut:** search batching (already 2.2–2.8 queries per call, with no repeated query text), table reads, and rounds 3–6 of questions that are still finding cited evidence. A cap at 4 rounds would put L02–L04 at risk (fact).

Before any of these, the scores should be rechecked by hand for X, Y and easy. The scorer's 0.05–0.15 differences decide which group 1 or group 2 question falls into.
