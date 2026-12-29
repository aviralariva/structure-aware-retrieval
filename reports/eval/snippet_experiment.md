# Does the needed text land inside the search snippet? (28 Dec 2026)

This was a read-only, local experiment. It made no OpenRouter calls and changed nothing in the agent, the index or the 8100 service.

- Script: `scripts/snippet_experiment.py`
- Per-sample rows: `rows.json` in the same folder
- Table and figure hits: `assets.json` in the same folder

## Method

**Samples**
- A sample is a gold chunk of an X, Y or Z/L question (taken from the evidence `chunk_ids`) that showed up as a hit in a saved search.
- Searches came from both the v2 and the v3 runs. Each run contributes each (question, chunk) pair once.
- That gives 281 samples: 147 distinct points from 38 questions, across 270 searches.
- Every gold chunk in the sample is longer than 420 characters, so every hit was cut.

**What counts as "visible"**
- For points with a number (182 samples), every key number of the point must appear in the snippet. Key numbers are the numbers in the gold quote that also occur in the chunk and, where possible, in the point itself.
- For other points (99 samples), at least 75% of the quote's content words must appear in the snippet.

**The variants**, all about 420 characters:

| Variant | How the snippet is chosen |
|---|---|
| a | The first 420 characters of the chunk |
| b | Today's method: sentences with the most rare query words. It matched the saved snippets in 60 of 60 checks. |
| c | Sentences ranked by meaning: cosine between the local Qwen3 embedding of each sentence and each query of that round, taking the maximum |
| d | b and c combined by reciprocal rank fusion |
| e | The best window of 2–3 consecutive sentences, scored as in d |
| f | Full text for the top 5 chunk hits of the search, today's snippet for the rest |

## Results: share of samples whose key text is visible

| Set | n | a: first 420 | b: today | c: meaning | d: both | e: window | f: top-5 full |
|---|---|---|---|---|---|---|---|
| X | 150 | 0.36 | 0.43 | 0.43 | 0.41 | 0.35 | 0.53 |
| Y | 94 | 0.37 | 0.51 | 0.60 | 0.62 | 0.48 | 0.62 |
| Z/L | 37 | 0.43 | 0.70 | 0.57 | 0.62 | 0.59 | 0.86 |
| **All** | 281 | 0.37 | **0.49** | 0.50 | 0.51 | 0.42 | **0.60** |
| Number points | 182 | 0.36 | 0.53 | 0.55 | 0.56 | 0.46 | 0.63 |
| Phrase points | 99 | 0.40 | 0.42 | 0.41 | 0.40 | 0.36 | 0.56 |

**Paired against today's snippet (b), with a sign test:**

| Variant | Wins | Losses | p |
|---|---|---|---|
| a: first 420 | 37 | 71 | 0.001 (clearly worse) |
| c: meaning | 45 | 43 | 0.92 (no difference) |
| d: both | 22 | 19 | 0.76 (no difference) |
| e: window | 30 | 50 | 0.03 (worse) |
| f: top-5 full | 30 | 0 | 0.000 (better by construction) |

**Noise.** Many samples repeat the same point, once from the v2 run and once from the v3 run, so the effective sample is closer to 147 points.
- The differences between b, c and d are within noise.
- The per-set swings, e.g. Y 0.51 → 0.60 with meaning and Z/L 0.70 → 0.57, come from small groups and pull in opposite directions.

**How the two kinds of ranking differ.** Word-based ranking and meaning-based ranking miss *different* chunks.
- One or more of b, c and d shows the key text in 65% of samples, against 49% for b alone. Showing the best word sentence and the best meaning sentence together would cover more, but it needs more characters.
- In 35% of samples, none of b, c or d shows the key text.

**Where the gold chunk ranks.**
- The median gold chunk is the 29th chunk hit of its search.
- Only 23% of gold chunks are in the top 5, and 47% are in the top 20.

### Typical wins and losses: meaning (c) vs today (b)

**Meaning wins:**
- X13, "1.3B PPO-ptx preferred to 175B GPT-3". Today's snippet picked a figure caption sharing the query words. Meaning picked the sentence that states the result.
- X11, CLIP "3x more compute efficient". Meaning picked the scaling sentence.

**Meaning loses:**
- X12, "default database requires 70 GB". Today's snippet found it through the rare words *memory* and *database*. Meaning preferred a general sentence about sensitivity.
- X10, "not observed within 200 km". Today's snippet found it through the exact words. Meaning chose a sentence on the same topic without the number.

**Pattern.** Meaning wins when the paper words the point differently from the query, and loses on exact names and numbers. It also wastes room on tiny "sentences" created by splitting at citations ("(2019).").

## Tables and figures (counted separately)

- 38 table or figure hits were gold for a point.
- Today a table hit shows only up to 260 characters of its caption. That caption contained the key value in **0 of 38** hits.
- The full table contains it in 36 of 38.
- So every table value needs a read. A cheap improvement would be to show the table rows that best match the query instead of the caption alone. That has not been tested.

## Cost

**(f) Top-5 full**
- It adds about 940 tokens per search on average (at most 1,864), over 270 searches. A whole search view is about 5–12k tokens, so that is roughly 10–15% more.
- It makes 30 more samples visible, from 0.49 to 0.60.

**Meaning ranking computed at search time** (128 hits, 1,354 sentences)
- Embedding them with the local Ollama Qwen3-0.6B in batches of 64 took **22.7 s** per search: about 1.0 s per 64 sentences.
- That is too slow to do at search time on this Mac.

**Meaning ranking with sentence vectors stored beforehand**
- The query embedding is already computed for the search (0.04 s); the scoring then takes about 1 ms. So it adds almost nothing at search time.
- Ingest for the current library: 39,618 sentences, about 11 minutes on this Mac, 162 MB as float32.
- 10,000 papers: about 4 million sentences, roughly 18 hours on this Mac (much less on a GPU server), about 16 GB as float32 or 8 GB as float16.

## Conclusion

- Ranking snippet sentences by meaning, alone or combined with words, is **not better** than today's word-based snippets on this sample. Sliding windows are worse.
- Today's snippet is clearly better than the first 420 characters (0.49 vs 0.37). That confirms the first agent's snippets were the weakest.
- The clear gain is **full text for the top 5 hits**: +11 points of visibility for about 940 tokens per search.
- The bigger limits are elsewhere:
  - Table hits show no values at all.
  - The gold chunk is usually not near the top of the hit list, at median rank 29.
- Next things worth testing:
  1. Show the best-matching table rows in table snippets.
  2. Top-5 full text in an agent run, to see whether it saves rounds.
  3. Best word sentence plus best meaning sentence in one snippet. This needs stored sentence vectors.
