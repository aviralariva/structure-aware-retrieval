# Agent v3: 7 changes, each with its own switch (28 Dec 2026)

- Config: `config/searchfirst_v3.yaml` (`base: searchfirst_v2.yaml`). v2 is unchanged and still the default.
- Run v3 with `scripts/run_eval_v2.py --agent v2 --config config/searchfirst_v3.yaml …`.
- To switch one change off, use `--set <switch>=false`.
- Tests: 151 pass, 6 of them new in `tests/test_searchfirst_v3.py`.
- Backups of the changed files were kept locally.

## The changes and their switches

| # | Change | Switch(es) |
|---|---|---|
| 1 | Stop when the agent says done; no recheck round | `stop_on_done` |
| 2 | `neighbors` removed from the model's tools. A read now lists the library papers its text cites | `model_tools`, `cite_leads`, `cite_leads_max` |
| 3 | `outline` merged into the first read of each paper: the paper's outline plus its table/figure ids | `read_outline`, `read_outline_max_tokens` |
| 4 | Paper ids or titles in a query become its scope. Missing items that name a paper become scoped searches (cleaned, no near-repeats) | `scope_from_text`, `missing_scoped` |
| 5 | Very long sections: an extract of the best passages and their neighbours, instead of a model summary | `long_extract` |
| 6 | If planning fails, search the question itself; smaller planning cap | `plan_fallback`, `plan_thinking_tokens` |
| 7 | Answer: a checklist of the asked parts, a shorter answer, and the wording "not found in the papers I read" | `answer_checklist`, `answer_brief`, `not_found_wording` |

- Tables split in two (L03) were **not** merged. That would mean changing ingest, which Avi asked me not to touch, so it stays a separate item.

## Inkling (OpenRouter, Inferact vLLM), v2 vs v3

Each row is one pass. One pass has about ±3 points of noise per set. Scores are the automatic scorer's means.

| Set | v2 score | v2 rounds | v2 tools | v2 s/q | v2 tok/q | v2 $ | v3 score | v3 rounds | v3 tools | v3 s/q | v3 tok/q | v3 $ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Z/L (16) | 0.72 | 5.0 | 6.3 | 41 | 109k | 0.28 | 0.73 | 4.6 | 7.2 | 21 | 91k | 0.22 |
| X (12) | 0.83 | 5.0 | 7.0 | 94 | 139k | 0.12* | 0.71 | 3.6 | 6.2 | 25 | 99k | 0.18 |
| Y (15) | 0.90 | 4.5 | 6.3 | 91 | 117k | 0.13* | 0.87 | 3.9 | 5.9 | 27 | 98k | 0.23 |
| easy (38) | 0.89 | 3.9 | 4.4 | 78 | 100k | 0.26* | 0.83 | 3.2 | 4.9 | 20 | 71k | 0.42 |

\* These v2 runs (23 Dec) used a cheaper Inkling provider, about $0.07 per million tokens against $0.16 now. Compare tokens per question, not dollars.

### Z/L marked by hand (weights from the question spec)

- Totals: v2 75/103, v3 **84/103**, quick 48/103.

| Q | v3 | Note |
|---|---|---|
| Z01 | 5/5 | |
| Z02 | 6/6 | v2 crashed; the planning fallback fixed it |
| Z03 | 5/5 | Kraken 1 ℓ=15 now correct |
| Z04 | 5/5 | |
| Z05 | 6/6 | |
| Z06 | 6/6 | v2 had 3; the search inside the review found the TCRdist description |
| Z07 | 5/6 | |
| Z08 | 5/5 | |
| Z09 | 5/5 | |
| Z10 | 5/5 | found 97.4% |
| Z11 | 2/6 | |
| Z12 | 4/6 | |
| L01 | 4/8 | v2 had 2 |
| L02 | 4/9 | v2 had 7 |
| L03 | 7/9 | |
| L04 | 10/11 | |

- **L01:** the citation leads took it from PreDiff to the HKO-7 paper (1706.03458) and showed ROVER as "[25]". It ran out of rounds one hop short.
- **L02:** missing items starting with "(c)" turned into noisy scoped searches such as "(c) 13B base NQ score 5-shot in". These were repeated and used up the rounds, so it never reached the Lost-in-the-Middle appendix. Fixed after that run: part labels and trailing words are now stripped, and near-repeat searches are skipped. L02 has not been rerun since the fix.

### What helped and what hurt (evidence)

**Helped**
- **Speed (changes 1, 5 and 3 together).** Seconds per question fell 2–4× on every set, and tokens fell 17–30%.
  - Long-section model summaries are gone. The few left are W03/S02, where the switch doesn't apply.
  - About one round fewer per question.
- **Planning fallback (6).** Z02 went from a crash to 6/6.
- **Citation leads (2).** L01 2 → 4: the leads named the cited library paper directly. `neighbors` had been called 0 times in 80 questions before.
- **Searching inside a paper (4).** Z06 went from 3 to 6 points.

**Hurt, and not explained yet**
- **Lower scores outside the chains:** X −0.12, Y −0.03, easy −0.06. The regressions are mostly items missed in questions that were otherwise right (X13, X14, X18, Y08, A01, I04).
  - In X14 v3 read the same tables as v2 but left out 4 of 6 numbers.
  - In X13 it read `2305.18290/s6` whole instead of s6.1–s6.4.
- **Test with v2's answer settings** (`answer_brief=false`, composer thinking 12000): X 0.73. So the shorter answers are at most a small part of the drop.
- **Test with stop at done off** (`stop_on_done=false`): X 0.63. X21 hit the spending limit and scored 0; without X21 it is 0.69. So the recheck is not what was missing.
- **Still untested:** `read_outline` and `long_extract`. The extract was used in X10 and X12 (X10's score fell with the long answer, X12's rose). The outline adds about 450 tokens per paper to the analyse prompt, and that might crowd out evidence. These were the next switches to test, but I stopped spending to stay under $2.
- **Noise caveat:** one pass on X is ±3 points per question set, i.e. about ±0.05 on the mean. The X drop is outside that; Y is not.

**Recommendation**
- For the 8100 service, keep v2 for full answers until `read_outline=false` and `long_extract=false` have been tested on X. That is about $0.20 per run.
- v3 is the better choice when speed matters, and for chain questions.

## Qwen

### Hosted Qwen3-VL-8B (Parasail bf16, zero data retention, no thinking)

- The smallest Qwen on OpenRouter. There is no 0.5B there.

| Run | Z by hand | Scorer mean (Z/L) | s/q | $ |
|---|---|---|---|---|
| v3 full | 42/66 | 0.41 | 27 | 0.23 |
| v3 quick | 23/66 | 0.39 | 8 | 0.05 |

- L01–L04 stopped at the spending limit in both runs, so they count as 0. The hand marks cover the 12 Z questions only.
- JSON: 46 of 46 analyse calls were valid, with no retries.
- Errors:
  - Z06: picked the wrong epitope and baseline.
  - Z09: called the MLP the most accurate model.
  - Z08: computed the factor by linear interpolation where it should have used the table.
  - Z11: right; the one Z question where it beat Inkling.
- **Roles it could fill:** planner, or analyse/JSON step. It is reliable at the format but weaker at picking the right numbers. It doesn't write the final answer well.

### Local qwen3.5:0.8b (Ollama)

- Download size: 1.2 GB (the card said 0.5–1 GB). 853M parameters, mxfp8.
- Native context 262,144. Capabilities: completion, vision, thinking, tools.
- qwen3:0.6b is not on this Mac. Ollama's page didn't show its limit. Its model card gives 32,768 native and about 40k in Ollama's build; I haven't verified this here.
- I derived `qwen3.5-0.8b-131k` with `PARAMETER num_ctx 131072`. Proof from `ollama ps` while it ran:
  `qwen3.5-0.8b-131k:latest  1.3 GB  100% GPU  131072`
  The embedding model stayed loaded next to it: `text-embedding-qwen3-embedding-0.6b  4.6 GB  100% GPU  32768`.
- Thinking was off (`reasoning_effort: none`). With thinking on, small models loop, and the smoke test was already slow.
- Remove later with `ollama rm qwen3.5-0.8b-131k qwen3.5:0.8b`.

| Run | Scorer mean (Z/L) | By hand | s/q | JSON retries |
|---|---|---|---|---|
| v3 full | 0.23 | about 8/103 | 52 | 49 of 119 plan/analyse calls |
| v3 quick | 0.29 | not marked | 23 | 0 (quick makes no JSON call) |

- **Invented ids:** "unknown id" notes in 23 call files (v3 full). Hosted 8B: 0.
- **Answers:** long "step-by-step" text that often restates the question. It picks wrong facts and invents numbers. Examples:
  - Z02: "7 calls".
  - Z04: "50 documents, 30%".
  - L04: Contriever's text used as if it were the TCR model's.
- **Roles it could fill:** none for this agent. At most it could rewrite search queries, and even that is not tested.
- **Y run (v3 full):** started at the end; results land in `reports/eval/20261228-local-q08-v3-y`.

## Spend for this task ($2 approved)

| Item | $ |
|---|---|
| Inkling v3 on Z/L | 0.22 |
| Inkling v3 on X | 0.18 |
| Inkling v3 on Y | 0.23 |
| Inkling v3 on easy | 0.42 |
| X test with v2 answer settings | 0.17 |
| X test with stop at done off | 0.22 |
| Qwen 8B smoke | 0.05 |
| Qwen 8B full | 0.23 |
| Qwen 8B quick | 0.05 |
| **Total** | **1.77** |

- The local runs cost nothing.
- I skipped the repeat passes of Z/L and Y to stay under $2.

## Run folders (all in `reports/eval/`)

- Inkling v3: `20261228-or-v3-chains`, `-x`, `-y`, `-easy`, `-x-longanswer`, `-x-recheck`
- Hosted Qwen 8B: `20261228-or-qwen8-smoke`, `-qwen8-v3-chains`, `-qwen8-quick-chains`
- Local 0.8B: `20261228-local-q08-smoke`, `-v3-chains`, `-quick-chains`, `-v3-y`
