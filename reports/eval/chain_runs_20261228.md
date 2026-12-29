# Chain questions on OpenRouter, 28 Dec (Z01–Z12, L01–L04)

## Setup

- **Model and provider:** thinkingmachines/inkling-2-mini, served by Inferact vLLM, pinned with no fallbacks. Zero data retention and data collection set to deny.
- **Agent settings:** the same as the 8100 service: v2 agent, round cap 6, budget 12k, thinking 4000, effort medium.
- **No changes** to the agent, prompts or questions between runs.

Runs:
- **A:** the full agent on all 16 questions. Output in `reports/eval/20261228-or-chains-full`.
- **B:** quick mode on all 16. Output in `reports/eval/20261228-or-chains-quick`.
- **C:** closed book: the same model with no tools and no papers, told to say when it doesn't know. Output in `reports/eval/20261228-or-chains-closed3`.
  - My first closed-book run (`…-closed`) was set up wrong: with effort medium and a cap of 5,500 tokens, the model spent all of its output on thinking in 10 of 16 questions.
  - The rerun uses effort low with more room.
  - Z02 still thinks until it hits the cap, in every setting.
- **D:** L04 with `max_rounds=8`. Output in `reports/eval/20261228-or-chains-L04r8`.

Spend: **$0.47 in total** for all runs, including the failed closed-book setup and the Z02 rerun.

### The round cap

- For the v2 agent, the runner's `--rounds` flag is ignored.
- The cap comes from `max_rounds: 6` in `config/searchfirst_v2.yaml`. The service uses the same value.
- So the earlier X, Y and easy passes also ran with a cap of 6 rounds, not 3. My earlier statement that they used 3 was wrong.

## 1. Points per question (marked by hand; the scorer's verdict in brackets)

Each cell gives step points and final points as found / possible.

| Q | Full: steps | Full: final | Full: total (scorer) | Rounds | Seconds | USD | Quick: total (scorer) | Closed book: total (scorer) |
|---|---|---|---|---|---|---|---|---|
| Z01 | 2/2 | 3/3 | 5/5 (pass) | 6 | 23 | 0.015 | 4/5 (pass) | 4/5 (partial) |
| Z02 | 0/3 | 0/3 | 0/6 (fail: crash) | 0 | 18 | 0.015* | 1/6 (fail) | 0/6 (no answer) |
| Z03 | 1/1 | 3/4 | 4/5 (pass) | 5 | 30 | 0.018 | 4/5 (partial) | 2/5 (fail) |
| Z04 | 3/3 | 2/2 | 5/5 (pass) | 4 | 36 | 0.016 | 3/5 (partial) | 0/5 (fail) |
| Z05 | 3/3 | 3/3 | 6/6 (pass) | 3 | 21 | 0.013 | 6/6 (pass) | 1/6 (fail) |
| Z06 | 2/2 | 1/4 | 3/6 (partial) | 6 | 35 | 0.012 | 3/6 (partial) | 1/6 (fail) |
| Z07 | 3/3 | 2/3 | 5/6 (pass) | 4 | 98 | 0.022 | 3/6 (partial) | 1/6 (fail) |
| Z08 | 1/1 | 4/4 | 5/5 (pass) | 5 | 22 | 0.016 | 2/5 (partial) | 1/5 (fail) |
| Z09 | 2/2 | 3/3 | 5/5 (pass) | 5 | 23 | 0.016 | 5/5 (pass) | 0/5 (fail) |
| Z10 | 2/2 | 2/3 | 4/5 (partial) | 6 | 22 | 0.012 | 0/5 (fail) | 0/5 (fail) |
| Z11 | 2/2 | 0/4 | 2/6 (fail) | 6 | 16 | 0.008 | 2/6 (fail) | 2/6 (fail) |
| Z12 | 2/2 | 3/4 | 5/6 (partial) | 6 | 27 | 0.009 | 5/6 (pass) | 0/6 (fail) |
| L01 | 2/5 | 0/3 | 2/8 (fail) | 6 | 55 | 0.019 | 3/8 (**false pass**) | 0/8 (fail) |
| L02 | 4/4 | 3/5 | 7/9 (partial) | 6 | 57 | 0.022 | 4/9 (partial) | 0/9 (fail) |
| L03 | 5/5 | 2/4 | 7/9 (partial) | 6 | 104 | 0.040 | 2/9 (partial) | 0/9 (fail) |
| L04 | 5/6 | 5/5 | 10/11 (pass) | 6 | 73 | 0.041 | 1/11 (fail) | 1/11 (fail) |
| **Total** | **39/46** | **36/57** | **75/103 (73%)** | | | | **48/103 (47%)** | **13/103 (13%)** |

\* Z02's cost is for two attempts. Each crashed at the planning step.

**L04 with 8 rounds (run D):** 11/11 in 8 rounds, 58 s, $0.047. Under the 6-round cap the agent got everything except SCEPTR's temperature. That one point came from a section shown only in part, not from running out of rounds.

**Steps vs final:** the full agent got 85% of step points but only 63% of final points. It usually finds the start of a chain and loses the last hop.

**Quick-mode scorer error:** L01 quick is a false pass. The answer lists the asked-for settings as "not covered", and the keyword match counted them as found. I didn't change any marks in the agent's favour.

### Point strings for the dashboard

```
Z01 full 5/5 (s2/2 f3/3) | quick 4/5 | closed 4/5
Z02 full 0/6 crash at plan | quick 1/6 | closed 0/6
Z03 full 4/5 (s1/1 f3/4) | quick 4/5 | closed 2/5
Z04 full 5/5 (s3/3 f2/2) | quick 3/5 | closed 0/5
Z05 full 6/6 (s3/3 f3/3) | quick 6/6 | closed 1/6
Z06 full 3/6 (s2/2 f1/4) | quick 3/6 | closed 1/6
Z07 full 5/6 (s3/3 f2/3) | quick 3/6 | closed 1/6
Z08 full 5/5 (s1/1 f4/4) | quick 2/5 | closed 1/5
Z09 full 5/5 (s2/2 f3/3) | quick 5/5 | closed 0/5
Z10 full 4/5 (s2/2 f2/3) | quick 0/5 | closed 0/5
Z11 full 2/6 (s2/2 f0/4) | quick 2/6 | closed 2/6
Z12 full 5/6 (s2/2 f3/4) | quick 5/6 | closed 0/6
L01 full 2/8 (s2/5 f0/3) | quick 3/8 | closed 0/8
L02 full 7/9 (s4/4 f3/5) | quick 4/9 | closed 0/9
L03 full 7/9 (s5/5 f2/4) | quick 2/9 | closed 0/9
L04 full 10/11 (s5/6 f5/5); 8 rounds 11/11 | quick 1/11 | closed 1/11
```

## 2. Where the full agent's chains broke

The full agent made 101 tool calls: 47 search, 39 read and 15 outline. **It never used `neighbors` once.**

- **Z02, crash at the planning step:** the plan call ran until the 4,800-token cap while thinking about the 130-hour arithmetic ("output cap reached"; on the rerun, "thinking repeats itself"). The whole question then fails with no search at all. The closed-book model loops on the same question.
- **L01, citation link not followed:** the agent found PreDiff and "reverse enc-dec [48]", then spent four rounds trying to read PreDiff's reference list (outline `s_refs`, searches for "reference 48"). The reference list can't be read with the tools. One `neighbors (cited)` call on that passage would have returned the HKO-7 paper; that paper was even in the first search's hits (ranks 16–18). It stopped at round 6 and honestly said [48] was unidentified.
- **Z11, wrong search words:** it put the paper id inside the query text ("2012.04384 AMPHAN salinity") three times instead of limiting the search to that paper. The review's Amphan passages never came up. It then read only the review's abstract and introduction, and called outline in the last round.
- **Z06, gold passage never in the hits:** it searched "TCRdist substitution matrix CDR3" several ways and outlined the review three times, but read s4.2 (SwarmTCR) instead of s4.1, which holds the TCRdist description. s4.1 was never among its hits.
- **Z10, found but not opened:** it read GenCast s4 and sE.3. The 97.4% figure is in s5 (conclusions), which it never searched for by its wording or read.
- **L02, found but not opened:** Llama 2's appendix with Table 22 was at rank 50 of 80 in the first search. Later it outlined the Llama 2 paper and read s2.3 (pretraining) instead of the appendix table, then said the paper "does not report NQ alone for 13B".
- **L03, table split by the parser:** GPT-3's SuperGLUE table is split into two parsed tables. One has the caption and the WiC/WSC/MultiRC/ReCoRD columns; the other has no caption and holds the RTE column. The agent read the captioned half and said there was no RTE column.
- **Z03, text misread and image not viewed:** Kraken 2's text says Kraken 1's results can be approximated with k = ℓ = 31 and s = 0. The agent took that as Kraken 1's defaults. The real value (ℓ = 15) is in Fig. 1a, which it didn't view. It did mention the original paper's 15-bp minimizers, but as a side note.
- **Z07 and Z12, lost in the final answer:** the evidence was read, but the composer left out "VHH sequences" (Z07) and "A23187 needs no ROS" (Z12).
- **L04 at 6 rounds, section shown in parts:** it read SCEPTR's procedure section s2_2, but only the part shown, and said the temperature is not stated. With 8 rounds it found it.

## 3. Behaviour at dead ends and limits

- **Z10:** it correctly said GenCast doesn't compare with AIFS and named ENS instead. It said the frequency of significant wins "is not stated" when it is in s5. That is a false negative, not an invention.
- **Z12:** honest. It said per-donor rates are not given and that the donors can't be told apart in the figure. It didn't invent any numbers.
- **L04:** within 6 rounds it never hit the cap. It reached part (e). Both "not in the collection" statements, for SimCSE and Gen-Q, are correct.
- **Running out of rounds (L01, 6 rounds used):** it stopped and listed what was missing. Nothing was invented.
- **A pattern that matters:** when the agent fails to find something, it says it is "not in the collection" or "not in the provided evidence".
  - Full agent, false cases: the GraphRAG paper (Z04), Amphan in the review (Z11), TCRdist in the review (Z06).
  - Quick mode, false cases: the Contriever paper, AVIDa and METAGENE-1.
  - These are false. A reader would take them as facts about the library.
- **Closed book** was honest: it says "I don't know" in 13 of 16. It invented in three places: Kraken 1 ℓ = 21, IL-8 instead of IL-10, and a TCRdist that compares only CDR3.

## 4. Problems with the questions, the gold answers and my shortcut check

- **Z04 (c) can be read two ways:** "that same dataset" could mean MS MARCO or NQ. The agent answered both, correctly. I've marked it correct; the wording should be fixed.
- **Z03:** the gold answer is right, but the Kraken 2 text invites the k = ℓ = 31 reading. Keep the question and list the misreading as a wrong answer to watch for.
- **L03 (d):** the gold answer is right, but the parser split the table, so the hop is harder than intended.
- **Scorer:** the keyword match gives L01 quick a false pass, and under-counts Z07 and Z12 partials. Hand marks are needed for these questions.
- **My shortcut check was wrong for Z05 and Z09.** Quick mode got full marks on both, and closed book got 0/6 and 0/5, so this was the papers, not training knowledge.
  - Z05: quick mode read the ConvLSTM s4.2 passage with Table 2 inlined (676 tokens), plus up to 3 table images given to the answer step.
  - Z09: it read ClimART's Table 2 timings from garbled HTML that still holds the numbers, plus the table image.
  - Why my check missed it: it didn't set `SAR_TABLE_INDEX=headers` before loading the corpus, so its hits differed from the real run's. It also read passages without the tables inlined and didn't count attached images.
  - So my earlier claim that quick mode never views images was wrong too.
  - Affected questions: the real quick run now shows a full final answer for Z05 and Z09. Z01's final is also in training knowledge (closed book 4/5). Z03 (a) and Z12's donors are partly in quick mode. The L questions hold up (quick ≤ 4/9).
  - Fix: run the check through the real quick path with the LLM turned off, or simply use a quick pass as the check. Reword or replace Z05 and Z09.

## 5. Agent changes the breaks point to (not implemented)

1. **A targeted in-paper search when a missing item names a paper** (about 11 points: Z06 3, Z11 4, L02 2, Z10 1, L04 1). Run a search limited to that paper, using the missing item's words, and read its top passage and tables, instead of putting paper ids into the query text or outlining again. Also use hits already shown (Llama 2's appendix at rank 50) before searching again.
2. **Fall back when planning fails** (6 points on Z02, and robustness for the service). If the plan call hits the cap or loops, search on the question text, as quick mode does, instead of failing the run. A smaller thinking cap for the plan step would also help.
3. **Follow citation markers** (6 points on L01; also the Z01 confirmation rounds). When a read passage holds "[48]" or "Lam et al. [2023]" and has `cited_doc_ids`, offer or run `neighbors (cited)` automatically. Alternatively, let the reference list be read. The agent spent four rounds on unreadable reference lists.

Also worth doing:
- Change "not in the collection" to "not found in what I read" unless the paper itself is missing. This affects no points, but avoids false statements.
- Merge or link tables that were split on the same page (2 points on L03).
