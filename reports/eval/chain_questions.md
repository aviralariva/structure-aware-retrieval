# Long tool-chain questions (Z01–Z12, L01–L04)

The aim: questions where step n+1 can't be formulated without the result of step n. The cases are in `eval/cases_chains.yaml`, in the same format as the holdout file (`type: complex`, so `run_eval_v2.py --cases-file eval/cases_chains.yaml` scores them). Each case also carries `gold_chain`, `points_step`/`points_final` (weights), `forbidden`, `min_rounds` and `shortcut_check`.

## 1. The tools a chain can use (from the code)

| Tool | Input | Output | Feeds |
|---|---|---|---|
| plan (round 0) | question | 1–4 keyphrase searches, plus hints: papers, heading, kinds, year_min/max, strict, needs_image | first `search` |
| search | 1–4 keyphrases, optional `scope` (paper/section ids), year/kind hints | ranked hits H1…Hn (passages, sections, tables/figures, papers), k up to 128 (dynamic) | analyse → `read` ids, new searches |
| read | ≤ 8 ids (sections, passages, figures, papers, H-ids) | full text (≤ 6000 tokens per read; bigger sections come back as a summary); tables inline; figure/table images when `needs_image` | evidence ledger E1…; numbers and names for the next search |
| outline | one id, depth 1–3 | the paper's section tree | `read` of a specific section |
| neighbors | one id; edges `next`, `refers_to`, `cites`, `similar` | leads (not read): next section, the figure/table a passage refers to, in-library cited papers, similar passages | `read` / scoped `search` |
| analyse (per round) | hits + ledger | found / missing / up to 3 next searches / done | next round |
| composer | ledger | answer with E-citations | — |

**Limits**
- 6 analyse rounds at most (`max_rounds: 6`; the evals used `--rounds 3`).
- Up to 3 new searches per round.
- k ≤ 128 hits per search.
- Evidence capped by the context budget.

**What no tool can do**
- No arithmetic or counting tool: the composer does any sums in its head.
- No "for every paper" aggregation: counting over the whole library means one search per paper.
- `cites` edges exist only where a reference was matched to a paper in the library (220 links).
- Figure values exist only as images. Quick mode never looks at an image.

## 2. Chain templates

| | Template | Shape | Used by |
|---|---|---|---|
| T1 | Bridge | unnamed thing → its name → another paper → value | Z01, Z07 (and Z02) |
| T2 | Citation / baseline hop | paper → paper it cites → that paper's own number | Z04 |
| T3 | Table max/min, then pivot | read a table, pick the extreme row, go to the paper behind that row | Z03, Z05 |
| T4 | Figure or table image to text | the value is only in an image or in a table whose HTML is garbled | Z03, Z09 |
| T5 | Conflict / consistency | paper A quotes paper B's number; check it against B | Z06 |
| T6 | Filter, then compare | filter a table by a property, take the single match, pivot | Z11 |
| T7 | Calculation over hops | numbers from 2–3 papers combined by arithmetic | Z02, Z08, Z09 |
| T8 | False premise / dead end | the asked comparison doesn't exist; the right answer says so and redirects | Z10, Z12 |

## 3. How the 12 were made and checked

- **Topics:** weather (5), retrieval/LLM (2, plus 2 bridges), metagenomics (2), climate (2), immunology (2).
- **New facts only:** no fact from the X, Y or easy sets is reused, and none was picked by looking at agent answers.
- **One reading per hop:**
  - Each hop's description fits exactly one paper. I checked the other references cited in the same sentence (Z01: Child 2019, Beltagy 2020, Dao 2023).
  - I checked every library paper for grouped-query attention, the other Category-5 basins, and the other donors.
- **Values checked:** every quote was found in the parsed chunk text. Every table cell was checked against the table image: CasCast T4, METAGENE-1 T2, Contriever T2, Chinchilla T3, ConvLSTM T2, ClimART T1/T2, Kraken 2 Fig. 1.
- **Shortcut check (free, local embeddings):**
  - Quick-mode first search on the question text (k=128), then the quick-evidence pick (10k tokens, 4k per paper), read as the composer would get it.
  - For each gold step I tested whether its exact text is among the hits and inside the quick evidence.
  - My first drafts leaked in 7 of 12 cases: the question words led straight to the final passage. I reworded Z01, Z02, Z07 and Z03, and replaced four questions (LoRA, ResNet, GQA, Bracken) with Z09, Z10, Z11 and Z12.
  - Now no question's final answer is fully inside the quick evidence. Partial leaks are flagged per question below.
- **Subagents:** one finder looked for biology and climate chains; I used three of its five (Z09, Z11, Z12) after checking them myself. Two blind-checker subagents were blocked by the app's auto-mode check, so I did all the checking myself.
- **No spend:** no OpenRouter, no agent runs, no commits.

### Summary

Hops count the dependent steps. The last two columns count gold-step texts (out of the needles tested) found by the shortcut check.

| Q | Template | Hops | Min rounds | First search (k=128) has | Quick evidence has |
|---|---|---|---|---|---|
| Z01 | T1 | 3 | 3 | 3/3 gold steps | 0/3 |
| Z02 | T7 | 3 | 2 | 0/3 gold steps | 0/3 |
| Z03 | T3 | 3 | 2 | 3/3 gold steps | 3/3 |
| Z04 | T2 | 4 | 3 | 3/4 gold steps | 2/4 |
| Z05 | T3 | 3 | 2 | 1/2 gold steps | 1/2 |
| Z06 | T5 (new) | 3 | 3 | 4/4 | 0/4 |
| Z07 | T1 | 3 | 3 | 2/4 gold steps | 0/4 |
| Z08 | T7 | 5 | 2 | 1/4 gold steps | 0/4 |
| Z09 | T4 | 4 | 2 | 1/4 gold steps | 1/4 |
| Z10 | T8 | 3 | 3 | 2/2 gold steps | 0/2 |
| Z11 | T6 | 3 | 2 | 3/3 gold steps | 1/3 |
| Z12 | T8 | 3 | 2 | 4/4 gold steps | 1/4 |

## 4. The questions

### Z01 · T1 bridge (weather -> language model) · weather, llm

**Question.** ECMWF's data-driven forecasting system lists several earlier works for the attention used in its processor; one of them is a 2023 open-weight language model of about 7 billion parameters. Name that language model, and from its architecture table give its context length, its number of query heads and its number of key-value heads.

**Gold chain**
1. `search` (ECMWF data-driven forecasting system processor attention) → AIFS processor = pre-norm transformer with shifted window attention, citing Child 2019, Beltagy 2020, Dao 2023, Jiang 2023  
   [2406.01465 s2 · 2406.01465#s2#1] “[2020], Dao [2023], Jiang et al. [2023]) and GELU activation function (Hendrycks and Gimpel [2023]).”
2. `neighbors (cites) / search` (Jiang et al. 2023) → Jiang 2023 = Mistral 7B, the only 2023 ~7B LM among the cited works (Dao 2023 is FlashAttention-2)  
   [2310.06825 s1 · 2310.06825#s1#0] “Mistral 7B leverages grouped-query attention (GQA) [1], and sliding window attention (SWA) [6, 3].”
3. `read (scope 2310.06825)` (architecture table) → Table 1: context_len 8192, n_heads 32, n_kv_heads 8 (window_size 4096)  
   [2310.06825 s2 · 2310.06825:tab1] “Table 1: context_len 8192; n_heads 32; n_kv_heads 8; window_size 4096; n_layers 32”

**Points** (steps 2, final 3):
- [step ×1] the ECMWF system (AIFS) uses shifted window attention in its processor, citing Jiang et al. 2023 among others
- [step ×1] the language model is Mistral 7B
- [final ×3] Mistral 7B context length 8192, 32 query heads, 8 key-value heads / context_len 8192, n_heads 32, n_kv_heads 8

**Final answer.** The 2023 7B model cited by AIFS (Jiang et al. 2023) is Mistral 7B. Its architecture table gives a context length of 8192 tokens, 32 attention (query) heads and 8 key-value heads (grouped-query attention); its sliding window is 4096, which is not the context length.

**Wrong answers to watch for:** giving the 4096 window as the context length; naming Llama 2 or FlashAttention as the cited language model.  
**Minimum rounds:** 3 (within 6)  
**Shortcut check:** Final values are in the hits (rank 18) but not in the quick evidence. Hop 1 (AIFS) is not in the quick evidence either.

### Z02 · T7 calculation over hops (with a bridge) · weather

**Question.** GraphCast compares itself with what it calls the top competing machine-learning weather model. That competitor avoids running one short-step model many times by training several models and combining them at test time. What are the steps of those models, and following the competitor's own rule for choosing them, how many model calls would a 130-hour forecast need, and which ones?

**Gold chain**
1. `search` (GraphCast top competing ML weather model) → GraphCast: 'the top competing ML-based weather model, Pangu-Weather'  
   [2212.12794 s_u4 · 2212.12794#s_u4#2] “We also compared GraphCast's performance to the top competing ML-based weather model, Pangu-Weather [4], and found GraphCast outperformed it on $99.2\%$ of the 252 targets they presented (see Supplements Section 6 for details).”
2. `search (scope 2211.02556)` (hierarchical temporal aggregation lead times) → four models for 1-, 3-, 6- and 24-hour prediction; greedy choice minimising the number of iterations  
   [2211.02556 s3.4 · 2211.02556#s3.4#0] “We train four individual models for 1-hour, 3-hour, 6-hour, and 24-hour prediction, respectively.”
3. `(arithmetic, no tool)` (130 h greedily) → 130 = 5x24 + 1x6 + 1x3 + 1x1  
   [2211.02556 s3.4 · 2211.02556#s3.4#0] “At the testing stage, given a forecast goal, we use the greedy algorithm to guarantee the minimal number of iterations.”

**Points** (steps 3, final 3):
- [step ×1] the competitor is Pangu-Weather
- [step ×2] Pangu-Weather trains four models with 1-, 3-, 6- and 24-hour steps, chosen greedily to minimise iterations
- [final ×3] a 130-hour forecast needs 8 calls: five 24-hour, one 6-hour, one 3-hour and one 1-hour / 8 model calls (5x24 h + 6 h + 3 h + 1 h)

**Final answer.** The competitor is Pangu-Weather, which trains four models with 1-, 3-, 6- and 24-hour lead times and picks them greedily to minimise the number of iterations (e.g. 7 days = seven 24-hour calls; 23 h = three 6-hour, one 3-hour, two 1-hour). A 130-hour forecast therefore takes 8 calls: five 24-hour calls (120 h), one 6-hour (126 h), one 3-hour (129 h) and one 1-hour call (130 h).

**Wrong answers to watch for:** 22 calls of the 6-hour model (FourCastNet-style); any count other than 8.  
**Minimum rounds:** 2 (within 6)  
**Shortcut check:** No gold step is in the hits at all.

### Z03 · T3 table max -> pivot + T4 figure-only values · metagenomics

**Question.** A 7B metagenomic foundation model trained on wastewater sequencing was evaluated on a pathogen-detection benchmark whose pathogen reads were labelled partly by an existing k-mer classifier. (a) On which sub-task did the foundation model get its highest MCC, what was that MCC, and which baseline did best on that sub-task? (b) Name the classifier, and give the default k-mer length k and minimizer length l of that classifier and of its predecessor version.

**Gold chain**
1. `search` (metagenomic foundation model pathogen detection benchmark) → METAGENE-1 s5.2: pathogen reads = Kraken 2 hit on a human-infecting virus k-mer and alignment to GenBank  
   [2501.02045 s5.2 · 2501.02045#s5.2#0] “Pathogen reads are defined as a subset of sequencing reads meeting two criteria: (1) Kraken 2 (Wood et al., 2019) identifies at least one hit on a k-mer associated with a human-infecting virus, and (2) the read aligns with a human”
2. `read table (scope 2501.02045)` (Table 2 Pathogen Detection) → Pathogen-Detect-4: METAGENE-1 95.10 (its highest); best baseline DNABERT-2 89.77  
   [2501.02045 s5.2 · 2501.02045:tab2] “Table 2: Pathogen-Detect-4: DNABERT-2 89.77, DNABERT-S 88.41, NT-2.5b-Multi 79.91, NT-2.5b-1000g 78.37, METAGENE-1 95.10”
3. `search (scope PMC6883579) + figure image` (Kraken 2 default k and minimizer length) → Fig. 1a (image only; caption says 'default values ... are shown in the figure'): Kraken 2 k=35, l=31; Kraken 1 k=31, l=15  
   [PMC6883579 s_abstract · PMC6883579:fig1] “Figure 1: Fig. 1a (image): Kraken 2 k = 35, l = 31; Kraken 1 k = 31, l = 15”

**Points** (steps 1, final 4):
- [step ×1] pathogen reads were defined with Kraken 2
- [final ×2] highest MCC on Pathogen-Detect-4: 95.10, best baseline there DNABERT-2 (89.77)
- [final ×2] Kraken 2 defaults k=35, l=31; Kraken 1 k=31, l=15

**Final answer.** Pathogen reads in that benchmark were defined with Kraken 2 (plus alignment to a human-infecting virus genome). (a) METAGENE-1's best sub-task is Pathogen-Detect-4 with MCC 95.10; the best baseline there is DNABERT-2 with 89.77. (b) Kraken 2's defaults are k = 35 and minimizer length l = 31, against k = 31 and l = 15 for Kraken 1 (Kraken 2 Fig. 1a; the Kraken 1 paper also states k = 31 and 15-bp minimizers).

**Wrong answers to watch for:** Kraken 2 k=31 (that is Kraken 1); Pathogen-Detect-3 (93.70) as the highest.  
**Minimum rounds:** 2 (within 6) · needs image  
**Shortcut check:** Hop 1 and Table 2 are in the quick evidence, so (a) is answerable in quick mode. The k/l values in (b) are image-only (only the caption is retrieved).

### Z04 · T2 citation / baseline hop (three papers) · retrieval

**Question.** The graph-based RAG paper for query-focused summarization cites a study of how language models use long contexts when discussing context size. (a) In that study's open-domain QA case study, beyond how many retrieved documents do reader gains become marginal, and by roughly how much did GPT-3.5-Turbo still improve? (b) Which retriever did that study use and on which dataset was it fine-tuned? (c) In the retriever's own paper, what nDCG@10 does its fine-tuned model reach on that same dataset in the BEIR table, and which first-stage retriever (no re-ranker) in that table scores highest there?

**Gold chain**
1. `search` (graph RAG query-focused summarization context window) → GraphRAG cites Liu et al. 2023 ('lost in the middle')  
   [2404.16130 sC · 2404.16130#sC#0] “Given the potential for information to be “lost in the middle” of longer contexts (Kuratov et al., 2024; Liu et al., 2023), we wanted to explore the effects of varying the context window size for our combinations of datasets, ques”
2. `neighbors (cites) / search` (Liu et al. 2023 long contexts) → Lost in the Middle s5: >20 retrieved docs only marginally improve readers (~1.5% GPT-3.5-Turbo, ~1% Claude-1.3)  
   [2307.03172 s5 · 2307.03172#s5#1] “Using more than 20 retrieved documents only marginally improves reader performance ( $\sim$ 1.5% for GPT-3.5-Turbo and $\sim$ 1% for Claude-1.3), while significantly increasing the input context length (and thus latency and cost).”
3. `read (scope 2307.03172)` (retrieval system) → Contriever fine-tuned on MS MARCO  
   [2307.03172 s2.1 · 2307.03172#s2.1#0] “To collect k - 1 distractor documents that do not contain the answer, we use a retrieval system (Contriever, fine-tuned on MS-MARCO; Izacard et al., 2021) to retrieve the k - 1 Wikipedia chunks that are most relevant to the query ”
4. `read table (scope 2112.09118)` (Table 2 BEIR, MS MARCO row) → Ours 40.7; Splade v2 43.3 (highest first-stage); TAS-B and Gen-Q 40.8; re-rankers BM25+CE 41.3, Ours+CE 47.0  
   [2112.09118 s4.3 · 2112.09118:tab2] “Table 2: MS MARCO row: BM25 22.8, BM25+CE 41.3, DPR 17.7, ANCE 38.8, TAS-B 40.8, Gen-Q 40.8, ColBERT 40.1, Splade v2 43.3, Ours 40.7, Ours+CE 47.0”

**Points** (steps 3, final 2):
- [step ×2] beyond 20 retrieved documents gains are marginal: about 1.5% for GPT-3.5-Turbo
- [step ×1] the retriever is Contriever fine-tuned on MS MARCO
- [final ×2] fine-tuned Contriever nDCG@10 40.7 on MS MARCO; Splade v2 is highest at 43.3

**Final answer.** (a) In Lost in the Middle's open-domain QA study, more than 20 retrieved documents only marginally help: about 1.5% for GPT-3.5-Turbo (about 1% for Claude-1.3). (b) The retriever is Contriever fine-tuned on MS MARCO. (c) In the Contriever paper's BEIR table, the MS MARCO-fine-tuned Contriever scores nDCG@10 40.7 on MS MARCO; the best first-stage retriever there is Splade v2 at 43.3 (TAS-B and Gen-Q are just above at 40.8; with a cross-encoder re-ranker Contriever reaches 47.0).

**Wrong answers to watch for:** Contriever 49.8 (that is NQ); Ours+CE 47.0 as the first-stage best.  
**Minimum rounds:** 3 (within 6)  
**Shortcut check:** (a) and (b) are in the quick evidence. The final (c) table is not in the hits.

### Z05 · T3 table max -> pivot to an older paper's table · weather

**Question.** A 2024 cascaded precipitation-nowcasting paper shows that its deterministic part can be swapped for other backbones on SEVIR. Which swapped-in backbone gives the largest relative gain in CSI-219 at POOL16, and how large is the gain (with the before and after values)? The oldest of the swappable backbones comes from a 2015 paper in the collection: on that paper's radar echo dataset, what average CSI over 15 prediction steps did its best model reach, and what did the optical-flow baseline and the fully connected LSTM reach?

**Gold chain**
1. `search` (cascaded precipitation nowcasting deterministic part replacement SEVIR) → CasCast Table 4: EarthFormer 0.1481 -> 0.2841 (+91.83%); SimVP +57.69%; ConvLSTM +49.54%  
   [2402.04290 s4.3.1 · 2402.04290:tab4] “Table 4: CSI-219 POOL16: EarthFormer 0.1481 -> CasCast(EarthFormer) 0.2841 (+91.83%); SimVP 0.1685 -> 0.2657 (+57.69%); ConvLSTM 0.1734 -> 0.2593 (+49.54%)”
2. `read (CasCast Table 2 references) / neighbors (cites)` (oldest backbone) → ConvLSTM (Shi et al., 2015) -> 1506.04214  
   [1506.04214 s_abstract · 1506.04214#s_abstract#0] “By extending the fully connected LSTM (FC-LSTM) to have convolutional structures in both the input-to-state and state-to-state transitions, we propose the convolutional LSTM (ConvLSTM) and use it to build an end-to-end trainable m”
3. `read table (scope 1506.04214)` (Table 2 radar echo) → ConvLSTM CSI 0.577; ROVER 0.516-0.522; FC-LSTM 0.286  
   [1506.04214 s4.2 · 1506.04214:tab2] “Table 2: CSI: ConvLSTM(3x3)-3x3-64-3x3-64 0.577; Rover1 0.516; Rover2 0.522; Rover3 0.522; FC-LSTM-2000-2000 0.286”

**Points** (steps 3, final 3):
- [step ×2] EarthFormer gives the largest gain: CSI-219 POOL16 0.1481 to 0.2841 (+91.83%)
- [step ×1] the oldest backbone is ConvLSTM (Shi et al. 2015)
- [final ×3] ConvLSTM CSI 0.577 vs ROVER 0.516-0.522 and FC-LSTM 0.286

**Final answer.** Swapping in EarthFormer gives the largest gain: CSI-219 at POOL16 rises from 0.1481 to 0.2841 (+91.83%), against +57.69% for SimVP and +49.54% for ConvLSTM. The oldest backbone, ConvLSTM, comes from Shi et al. 2015. On its radar echo dataset the best ConvLSTM reaches an average CSI of 0.577 over 15 steps, against 0.516–0.522 for the ROVER optical-flow variants and 0.286 for FC-LSTM.

**Wrong answers to watch for:** CasCast(ConvLSTM) +49.54% as the largest; Moving-MNIST numbers.  
**Minimum rounds:** 2 (within 6)  
**Shortcut check:** (a) Table 4 is in the quick evidence. The final ConvLSTM table is not in the hits.

### Z06 · replaced

The ClimODE parameter-count question half-leaked in quick mode; it is replaced by the TCRdist consistency chain in section 6.

### Z07 · T1 bridge across three papers (clinical -> review -> dataset) · immunology, antibodies

**Question.** A study of T cells in COVID-19 patients found that T-cell counts fell as three serum cytokines rose, and it cites a review of cytokine release syndrome (CRS). (a) Which three cytokines? (b) According to that CRS review, which of the three is blocked to treat severe CRS, with which drug, and how does the drug act? (c) Another paper in the collection made exactly that cytokine its only antigen. What did it collect, from which animal, and how many variants of the cytokine besides the wild type does it cover?

**Gold chain**
1. `search` (COVID-19 T cell counts negatively correlated cytokines) → T cell numbers negatively correlated with serum IL-6, IL-10 and TNF-alpha  
   [PMC7205903 s_abstract · PMC7205903#s_abstract#0] “T cell numbers were negatively correlated to serum IL-6, IL-10, and TNF-α concentration, with patients in the disease resolution period showing reduced IL-6, IL-10, and TNF-α concentrations and restored T cell counts.”
2. `neighbors (cites) / search` (cytokine release syndrome review treatment) → tocilizumab binds membrane-bound and soluble IL-6 receptor, blocking classical and trans-signalling  
   [PMC6003181 s_u7 · PMC6003181#s_u7#2] “By binding to membranebound as well as soluble IL-6 receptor tocilizumab interferes with both classical and trans-signaling pathways.”
3. `search` (IL-6 antigen dataset) → AVIDa-hIL6: VHH-antigen interaction data from an alpaca immunized with human IL-6; 30 mutants plus wild type  
   [2306.03329 s_abstract · 2306.03329#s_abstract#0] “Furthermore, via introduction of artificial mutations, AVIDa-hIL6 contains 30 different mutants in addition to wild-type IL-6 protein.”

**Points** (steps 3, final 3):
- [step ×1] the cytokines are IL-6, IL-10 and TNF-alpha / IL-6, IL-10 and TNF-α
- [step ×2] IL-6 is blocked with tocilizumab, which binds membrane-bound and soluble IL-6 receptor (classical and trans-signalling)
- [final ×3] AVIDa-hIL6 collects VHH (heavy-chain antibody) sequences and binding data from an alpaca immunized with human IL-6, covering 30 mutants besides the wild type

**Final answer.** (a) IL-6, IL-10 and TNF-α. (b) The CRS review singles out IL-6: tocilizumab binds both membrane-bound and soluble IL-6 receptor, so it blocks classical and trans-signalling (anti-IL-6 antibodies such as siltuximab are mentioned as a follow-up). (c) AVIDa-hIL6 makes IL-6 its only antigen. It collects VHH (heavy-chain antibody variable domain) sequences with binding labels from an alpaca immunized with human IL-6, and covers 30 mutants made by artificial point mutations, besides the wild type.

**Wrong answers to watch for:** siltuximab as the drug the question asks about (it targets IL-6 itself, mentioned as a follow-up); SAbDab as the dataset.  
**Minimum rounds:** 3 (within 6)  
**Shortcut check:** (a) and (b) are in the hits but not in the quick evidence. The final AVIDa facts are not in the hits.

### Z08 · T7 calculation over hops (three papers) · metagenomics, llm

**Question.** The 7B metagenomic foundation model reports how many tokens its tokenised pretraining set contains. (a) How many? (b) The Chinchilla scaling paper tabulates compute-optimal training tokens for models of 1B and 10B parameters: what are they, and roughly how many tokens would be compute-optimal for a 7B model? Is the metagenomic model trained on more or fewer tokens than that, by roughly what factor? (c) How many tokens was the Llama 2 model whose architecture it copies trained on?

**Gold chain**
1. `search` (metagenomic foundation model tokens pretraining) → about 370 billion tokens (about 1.69 trillion base pairs)  
   [2501.02045 s3.2 · 2501.02045#s3.2#0] “enizer training, we applied this BPE tokenizer to our entire pretraining dataset, effectively preparing it for model ingestion and training, yielding a set of ∼370 billion tokens (≈1.69 trillion base pairs) for pretraining.”
2. `read table (scope 2501.02045)` (architecture table) → Table 1: Architecture Llama-2-7B  
   [2501.02045 s3.3 · 2501.02045:tab1] “Table 1: Architecture: Llama-2-7B”
3. `read table (scope 2203.15556)` (Table 3 compute-optimal tokens) → 1B -> 20.2B, 10B -> 205.1B (about 20 tokens per parameter)  
   [2203.15556 s3.4 · 2203.15556:tab3] “Table 3: 1 Billion -> 20.2 Billion tokens; 10 Billion -> 205.1 Billion tokens”
4. `(arithmetic)` (7B interpolation) → about 140-145B tokens; 370/143.5 = about 2.6x more  
   [2203.15556 s3.4 · 2203.15556:tab3] “Table 3: (20.2B + 6/9 x (205.1B - 20.2B) = 143.5B for 7B; 370 / 143.5 = 2.6)”
5. `read table (scope 2307.09288)` (Table 1 Llama 2 7B tokens) → Llama 2 7B: 2.0T tokens  
   [2307.09288 s2.2 · 2307.09288:tab1] “Table 1: LLAMA 2 7B: context 4k, GQA x, Tokens 2.0T”

**Points** (steps 1, final 4):
- [step ×1] METAGENE-1 is trained on about 370 billion tokens
- [final ×1] Chinchilla: 20.2B tokens for 1B and 205.1B for 10B parameters
- [final ×2] compute-optimal for 7B is about 140B tokens, so METAGENE-1 uses about 2.6 times more / about 2.5-2.7x more than compute-optimal
- [final ×1] Llama 2 7B was trained on 2.0 trillion tokens

**Final answer.** (a) METAGENE-1's tokenised pretraining set has about 370 billion tokens (about 1.69 trillion base pairs). (b) Chinchilla's Table 3 gives 20.2B tokens for 1B parameters and 205.1B for 10B, about 20 tokens per parameter. That makes about 140B (interpolated, about 143B) compute-optimal for 7B. METAGENE-1 is trained on more, by about 2.6×. (c) It copies Llama-2-7B, which was trained on 2.0 trillion tokens: about 5.4× METAGENE-1's count and about 14× compute-optimal.

**Wrong answers to watch for:** 1.5 trillion (base pairs, not tokens); fewer than compute-optimal.  
**Minimum rounds:** 2 (within 6)  
**Shortcut check:** No final step is in the hits.

### Z09 · T4 table images + T7 arithmetic (two tables, one paper) · climate

**Question.** A benchmark dataset paper for emulating atmospheric radiative transfer in weather and climate models compares several neural architectures on shortwave flux emulation. Which architecture has the lowest vertically averaged RMSE, and which has the fastest CPU-only inference? How many times slower on CPU is the most accurate one than the fastest one, and how many times faster is the fastest one than the best physics-based radiative-transfer timing the paper reports on any CPU count?

**Gold chain**
1. `search` (radiative transfer emulation benchmark dataset) → ClimART (2111.14671)  
   [2111.14671 s_abstract · 2111.14671#s_abstract#0] “To fill this gap, we build a large dataset, ClimART, with more than 10 million samples from present, pre-industrial, and future climate conditions, based on the Canadian Earth System Model.”
2. `read table image (Table 1)` (vertically averaged RMSE) → CNN 0.303 (MLP 0.701, GCN 1.209, L-GCN 0.878, GraphNet 0.648)  
   [2111.14671 s4.5 · 2111.14671:tab1] “Table 1: Vertical Avg. RMSE: MLP 0.701, GCN 1.209, L-GCN 0.878, GraphNet 0.648, CNN 0.303”
3. `read table image (Table 2, HTML garbled)` (speed benchmark) → MLP 4 CPU 0.1643 s; CNN 4 CPU 3.1870 s; Physics-RT best 1.9817 s on 64 CPUs  
   [2111.14671 s5.3 · 2111.14671:tab2] “Table 2: Time (s), image: Physics-RT 2/4/16/64 CPU 3.3919/3.3666/2.0988/1.9817; MLP 4 CPU 0.1643; CNN 4 CPU 3.1870; GCN 4.6846; GraphNet 28.1253”
4. `(arithmetic)` (ratios) → 3.1870/0.1643 = 19.4; 1.9817/0.1643 = 12.1  
   [2111.14671 s5.3 · 2111.14671:tab2] “Table 2: 3.1870 / 0.1643 = 19.4; 1.9817 / 0.1643 = 12.1”

**Points** (steps 2, final 3):
- [step ×1] CNN has the lowest vertically averaged RMSE (0.303)
- [step ×1] MLP is fastest on CPU (0.1643 s); CNN takes 3.1870 s; physics-RT best 1.9817 s on 64 CPUs
- [final ×3] the CNN is about 19 times slower than the MLP on CPU, and the MLP is about 12 times faster than the best physics timing

**Final answer.** The CNN is the most accurate (vertically averaged RMSE 0.303); the MLP is the fastest on CPU (0.1643 s on 4 CPUs). The CNN takes 3.1870 s on CPU, about 19× slower than the MLP. The best physics-based timing is 1.9817 s on 64 CPUs, so the MLP on 4 CPUs is about 12× faster.

**Wrong answers to watch for:** GPU timings used as CPU; GraphNet as most accurate (it has the best MBE, not RMSE).  
**Minimum rounds:** 2 (within 6) · needs image  
**Shortcut check:** Table 1 (accuracy) is in the quick evidence. Table 2's timings are garbled in the HTML (image-only), so the final ratios are not available in quick mode.

### Z10 · T8 dead end (the asked comparison does not exist) · weather

**Question.** In its conclusions, ECMWF's data-driven forecasting system says its first results from changing the training objective agree with an earlier paper it cites. (a) Which objective, and which model's paper? (b) Does that paper compare its forecasts with the ECMWF data-driven system? (c) What does it compare against instead, and how often does it come out significantly better?

**Gold chain**
1. `search` (ECMWF data-driven forecasting system conclusions training objective) → AIFS s5: probabilistic objective gives sharp fields, consistent with Price et al. [2023]  
   [2406.01465 s5 · 2406.01465#s5#1] “Preliminary results show that training towards a probabilistic objective is producing sharp forecast fields throughout the forecast, consistent with the results reported by Price et al. [2023].”
2. `search (scope 2312.15796)` (AIFS) → no mention of AIFS in GenCast (an earlier paper)  
   [2312.15796 s_abstract · 2312.15796#s_abstract#0] “Here, we introduce GenCast, a probabilistic weather model with greater skill and speed than the top operational medium-range weather forecast in the world, the European Centre for Medium-Range Forecasts (ECMWF)'s ensemble fore”
3. `search (scope 2312.15796)` (ENS CRPS scorecard) → significantly better than ENS (p<0.05) on 97.4% of variable, lead time and level combinations  
   [2312.15796 s5 · 2312.15796#s5#0] “The results indicate that GenCast significantly outperforms ENS (p < 0.05) on 97.4% of all reported variable, lead time, and level combinations.”

**Points** (steps 2, final 3):
- [step ×2] a probabilistic training objective, consistent with Price et al. 2023 = GenCast
- [final ×1] GenCast does not compare with AIFS
- [final ×2] GenCast is compared with ECMWF's ENS and is significantly better on 97.4% of targets / 97.4% of variable, lead-time and level combinations

**Final answer.** (a) AIFS reports that preliminary training towards a probabilistic objective gives sharp forecast fields, consistent with Price et al. 2023, the GenCast paper. (b) No: GenCast does not compare with AIFS anywhere. (c) It compares with ECMWF's ENS ensemble and is significantly better (p < 0.05) on 97.4% of the reported variable, lead-time and level combinations (and on 98.1% of 5400 spatially pooled targets for average-pooled CRPS).

**Wrong answers to watch for:** inventing a GenCast-vs-AIFS score; naming NeuralGCM (Kochkov 2024 is cited for CRPS training, not the 'consistent with' result).  
**Minimum rounds:** 3 (within 6)  
**Shortcut check:** The final 97.4% is in the hits (rank 46) but not in the quick evidence.

### Z11 · T6 filter (table by basin) -> entity -> pivot to another field's review · weather, climate

**Question.** A study retrains an AI weather model with strong tropical cyclones removed from its training data to test whether it can still forecast out-of-distribution 'gray swan' storms. Its supplementary table lists every Category-5 cyclone in its 2018–2023 test period by basin, and exactly one of them formed in the northern Indian Ocean. Take that storm. In the collection's review of ocean–atmosphere interaction during cyclones in that basin, how fast did that storm intensify (from what wind speed to what, in how long), and what did the review report about near-coastal surface salinity during its passage, compared with the other storms it mentions?

**Gold chain**
1. `search` (gray swan tropical cyclones AI weather model) → 2410.14932 Table S1: 20 Cat-5 TCs; the one Northern Indian Ocean storm is AMPHAN (2020-05-15)  
   [2410.14932 s_u15 · 2410.14932:tabS1] “Table S1: 1. AMPHAN | Northern Indian Ocean | 2020-05-15 (the only Northern Indian Ocean row of 20)”
2. `search` (Amphan north Indian Ocean review) → 2012.04384 s3.1.2: severe cyclonic storm 55 kt -> super cyclonic storm 120 kt in 24 h  
   [2012.04384 s3.1.2 · 2012.04384#s3.1.2#0] “It intensified from a severe cyclonic storm (wind speed 55 knots) to a super cyclonic storm (wind speed 120 knots) in just 24 hours.”
3. `read (scope 2012.04384)` (salinity) → s4.5: salinity decreased near the Bangladesh coast (freshwater runoff), unlike the +1 psu rise for Jal and Roanu  
   [2012.04384 s4.5 · 2012.04384#s4.5#1] “However in the case of Cyclone Amphan (May 2020), a decrease in salinity is observed near the coast of Bangladesh during cyclone passage (Chauhan et al.”

**Points** (steps 2, final 4):
- [step ×2] the storm is Amphan (May 2020)
- [final ×2] Amphan intensified from 55 knots to 120 knots in 24 hours
- [final ×2] salinity decreased near the Bangladesh coast during Amphan, unlike the 1 psu increase for Jal and Roanu

**Final answer.** The one northern Indian Ocean Category-5 storm in Table S1 is Amphan (2020-05-15). The review says Amphan, the first super cyclone in the Bay of Bengal since the 1999 Odisha cyclone, intensified from a severe cyclonic storm (55 knots) to a super cyclonic storm (120 knots) in just 24 hours. During its passage, salinity fell near the Bangladesh coast because heavy rain raised freshwater runoff. For Cyclones Jal and Roanu, by contrast, salinity rose by about 1 psu.

**Wrong answers to watch for:** picking a Southern Indian Ocean storm (Dumazile); salinity increase for Amphan.  
**Minimum rounds:** 2 (within 6)  
**Shortcut check:** Table S1 (the Amphan row) is in the quick evidence. The review's passages are in the hits (rank 6) but not in the quick evidence.

### Z12 · T8 false premise (per-donor values do not exist) · immunology

**Question.** In the study showing that different stimuli engage different neutrophil extracellular trap (NET) pathways, the chronic granulomatous disease (CGD) donors are tabulated with their genotypes, and two of them carry the identical nucleotide change in the same gene. Which donors, and which change? For those two donors specifically, what NETosis rates did the authors measure in response to the calcium ionophore, and did the donor with the lower rate also respond less to the fungal stimulus?

**Gold chain**
1. `search + read table` (CGD donors genotypes) → Table 1: donors 2 and 4, CYBB c.868C>T (nonsense, p.Arg290X)  
   [PMC5496738 s_u10 · PMC5496738:tab1] “Table 1: Donor 2: 25, CYBB c.868C > T, nonsense, p.Arg290X, No; Donor 4: 26, CYBB c.868C > T, nonsense, p.Arg290X, No”
2. `read (scope PMC5496738)` (Figure 3 G-I legend) → values pooled: mean +- SEM from five to seven experiments with five CGD patients; no per-donor values  
   [PMC5496738 s_u10 · PMC5496738#s_u10#0] “(G–I) Graphs show mean ± SEM from five to seven independent experiments using neutrophils from five independent CGD patients (each represented by a red circle).”
3. `read (scope PMC5496738)` (CGD results) → A23187 and nigericin need no ROS (CGD neutrophils still make NETs); C. albicans: no significant difference CGD vs healthy  
   [PMC5496738 s_u6 · PMC5496738#s_u6#1] “Notably, and confirming our data with the ROS scavenger, neither A23187 nor nigericin required ROS to generate NETs (Figure 3H).”

**Points** (steps 2, final 4):
- [step ×2] donors 2 and 4 share CYBB c.868C>T (p.Arg290X)
- [final ×2] the paper gives no per-donor NETosis rates (pooled over five CGD patients), so the comparison cannot be made
- [final ×2] what it does report: A23187 needs no ROS, and C. albicans NETosis is similar in CGD and healthy neutrophils

**Final answer.** Donors 2 and 4 both carry CYBB c.868C>T, a nonsense change (p.Arg290X) with no residual activity. The paper gives no per-donor NETosis rates: Figure 3G–I pools five to seven experiments with neutrophils from all five CGD patients (mean ± SEM), so neither comparison can be made. What it does report is that A23187 (and nigericin) need no ROS, so CGD neutrophils still make NETs; that C. albicans NETosis does not differ significantly between CGD and healthy neutrophils, because the fungus makes its own ROS; and that CGD neutrophils make no NETs with PMA.

**Wrong answers to watch for:** any per-donor NETosis percentages; claiming CGD neutrophils fail with A23187.  
**Minimum rounds:** 2 (within 6)  
**Shortcut check:** The donor table is in the quick evidence. The figure legend and results are in the hits (rank 1) but not in the quick evidence.

## 5. Longer chains (L01–L04)

These four are deliberately longer than Z01–Z12: 5 to 7 strictly dependent hops (6 or 7 in three of them) over 4–5 papers. Counting rules:
- A hop counts only if its search or read can't be written until the previous result is known.
- Lookups that can run in parallel count once. Arithmetic doesn't count.
- A read of a table counts as its own hop when the value is only in the cells (the search snippet doesn't show it).

| | Shape | Domains | Papers | Dependent hops | Min rounds |
|---|---|---|---|---|---|
| L01 | linear citation chain, two hops exist only as reference numbers | weather | 4 | 6 | 6 |
| L02 | table filter picks the branch, then two branches meet | retrieval, LLM | 4 | 5 (+1 parallel) | 5 |
| L03 | value-keyed chain: each hop is chosen by a value read from a table | metagenomics, LLM, NLP | 4 | 6 | 6 |
| L04 | dead end in the middle forces a detour, plus a backbone trap | immunology, retrieval | 5 | 7 | 7 (over the 6-round cap on purpose) |

Where the candidates came from:
- Two finder subagents (weather/climate and NLP/bio) proposed 8 chains.
- I re-checked every quote against the parsed chunks and every cell against its table image: 20 images.
- I checked that each citation hop can be followed with the agent's own `neighbors (cited)` link, using `cited_doc_ids` in the chunk data.

Dropped candidates:
- AIFS→GraphCast mesh: its "Lam et al." link isn't resolvable in the data.
- FuXi→Pangu→FourCastNet: only 5 dependent hops, and the facts are well known.
- IDseq→decontam zig-zag: IDseq's [35] has no resolvable link, so the first hop can be skipped.
- NowcastNet→DGMR→MetNet dead end: it overlaps L01 and Z05.
- LoRA alone: LoRA already appeared in an earlier leak.

Shortcut check: the same as for Z01–Z12 (quick-mode first search on the question text, k=128, then the 10k-token quick evidence).

### L01 · linear citation chain through two reference-number hops · weather · 6 hops · 6 rounds

**Question.** A 2024 cascaded radar-nowcasting paper compares itself on SEVIR with a 2023 latent-diffusion nowcasting model that it had to retrain on a downsampled version of the data. In that latent-diffusion paper's table of baseline implementation details, one recurrent baseline is changed to use an encoder-decoder arrangement taken from another paper. That other paper set up a radar benchmark, and for its non-learned extrapolation baseline it says it reused the hyperparameters of an earlier work. Which earlier work is it, and what values did its validation-set tuning settle on for that baseline's coarsest and finest spatial scale levels, its numbers of pre- and post-smoothing steps, and its regularization weight?

**Gold chain**
1. `search` + read table → CasCast Table 2: "PreDiff⋆ (Gao et al., 2023)", where ⋆ = trained on a downsampled dataset of size 128. LDM⋆ is the 2022 one. [2402.04290:tab2]
2. `search (scope PreDiff)` → Table 13 caption: "'reverse enc-dec' means adopting the reversed encoder-decoder architecture proposed in [48]". That's the ConvLSTM row. [2307.10422#sB.2#0]
3. `neighbors (cited)` on that passage → its only in-library citation is 1706.03458, the HKO-7 benchmark / TrajGRU paper.
4. `search (scope 1706.03458)` → "For the ROVER algorithm, we use the same hyperparameters as [25]." [1706.03458#sD.4#0]
5. `neighbors (cited)` → 1506.04214, the ConvLSTM paper: "we tune the parameters of the optical flow estimator on the validation set and use the best parameters (shown in the appendix)". [1506.04214#s4.2#1]
6. `read table image` → Table 3: L_max 6, L_start 0, n_pre 2, n_post 2, ρ 1.5, α 2000, σ 4.5. [1506.04214:tab3]

**Points** (steps 5, final 3):
- [step ×1] the 2023 model is PreDiff
- [step ×1] its ConvLSTM baseline adopts the reversed encoder-decoder of [48]
- [step ×1] [48] is the HKO-7 benchmark paper
- [step ×1] that paper reuses ROVER's hyperparameters from [25]
- [step ×1] [25] is the ConvLSTM paper
- [final ×3] L_max 6, L_start 0, 2 pre- and 2 post-smoothing steps, α = 2000

**Final answer.** The earlier work is the ConvLSTM paper (Shi et al. 2015). Its tuned ROVER settings are: coarsest level 6, finest 0, 2 pre-smoothing and 2 post-smoothing steps, and α = 2000 (plus ρ 1.5 and σ 4.5).

**Wrong answers to watch for:** ROVER-nonlinear settings (those follow a different reference, [30]); the learned models' hyperparameters.
**Shortcut check:** only hop 2 is in the quick evidence. Hop 4 is at rank 22 in the hits but not in the quick evidence. The final table is not in the hits at all.
**Uniqueness:**
- CasCast is the only cascaded nowcasting paper.
- PreDiff is the only 2023 ⋆ row.
- Only ConvLSTM's row in PreDiff's table carries "reverse enc-dec [48]".
- In the HKO-7 paper, only ROVER is said to reuse [25]; ROVER-nonlinear follows [30], which is not in the library.
- Only ConvLSTM has a ROVER parameter table.

### L02 · table filter picks the branch, then two branches meet · retrieval, LLM · 5 dependent hops (+1 parallel) · 5 rounds

**Question.** In the 2024 multilingual, multi-granularity embedding paper's MIRACL nDCG@10 table, only two prior-work baselines beat the paper's dense-only retrieval on any language, each on exactly one language. Take the one built on an open 7B decoder language model that is itself in the collection. (a) Which baseline, on which language, and with what score against the dense-only model? (b) That 7B model's paper says it beats the 13B model of an earlier open model family on all metrics, but one column of its comparison table says otherwise. Which benchmark, what are the two scores, and in what shot setting? (c) What does the earlier family's own paper report for its 13B base model on that benchmark in the same shot setting? (d) One more paper in the collection tested that same family, at several sizes, in an appendix experiment built from that benchmark. For the 13B base model, by how many accuracy points did results depend on where the answer-bearing document sat, how did the further-tuned 13B model differ, and how many items were left out for this family, and why?

**Gold chain**
1. `search` + read table image → BGE M3 Table 1 (the HTML is flattened, so the image is needed). Only two baseline cells beat M3 Dense:
   - mE5_large on Hindi: 62.0 vs 59.5. Its XLM-R backbone is not in the library.
   - E5_mistral-7b on English: 57.3 vs 56.9.
   That leaves Mistral 7B. [2402.03216:tab1]
2. `search` → Mistral 7B Table 2, whose caption says "outperforms Llama 2 13B on all metrics". [2310.06825#s3#0]
3. `read table` → NQ: Llama 2 13B 29.0% vs Mistral 7B 28.8%. The protocol passage gives "World Knowledge (5-shot): NaturalQuestions". [2310.06825:tab2]
4. `search (scope Llama 2)` → Table 22: 13B NaturalQuestions 5-shot 31.2 (0-shot 16.1, 1-shot 28.0, 64-shot 34.6). [2307.09288:tab22]
5. In parallel with hop 4, `search` → Lost in the Middle, Appendix E [2307.03172#sE#0]:
   - "The 13B base model has a dramatic primacy and recency bias—there is a 20-point accuracy disparity between the best- and worst-case performance."
   - With further fine-tuning: a "10-point worst-case degradation".
   - "we discard 20 examples (out of 2655) that exceed Llama-2's maximum context length of 4096 tokens".

**Points** (steps 4, final 5):
- [step ×2] E5-mistral-7b on English, 57.3 vs 56.9
- [step ×2] NaturalQuestions: 29.0 vs 28.8, 5-shot
- [final ×2] Llama 2 paper: 31.2 for 13B at 5-shot
- [final ×2] 20-point best/worst gap for 13B base, about 10 after further tuning
- [final ×1] 20 of 2655 examples dropped for the 4096-token limit

**Final answer.**
- (a) E5-mistral-7b on English, 57.3 vs 56.9.
- (b) NaturalQuestions, 29.0% vs 28.8%, 5-shot.
- (c) 31.2.
- (d) A 20-point gap for the 13B base model, reduced to about 10 points by further fine-tuning. 20 of 2655 examples were dropped because they exceed Llama-2's 4096-token context.

**Wrong answers to watch for:** mE5-large as the chosen baseline; Mistral winning on NQ; TriviaQA as the contradicting column (Mistral wins it, 69.9 vs 69.6).
**Shortcut check:**
- My first wording of (d) leaked: the Lost in the Middle passage was in the quick evidence. I reworded (d) to avoid its words.
- Now only hop 1 (the BGE M3 table) is in the quick evidence. The Mistral table is at rank 19 in the hits, Lost in the Middle at rank 34, and Llama 2's table is not in the hits.
**Strict count:** 5 dependent hops. Hops 4 and 5 run in parallel and are counted once. This is one short of the 6 asked for; I kept it because it is the only branches-meet chain where both branches can be followed with tools.

### L03 · value-keyed chain (each hop chosen by a table value) · metagenomics, LLM, NLP · 6 hops · 6 rounds

**Question.** The 7B metagenomic foundation model trained on wastewater sequencing fine-tunes low-rank adapters for its pathogen-detection benchmark. (a) Which adapter rank and scaling factor alpha does it use? (b) The paper that introduced low-rank adaptation lists its own GLUE hyperparameters. Which of its configurations uses exactly that rank and alpha while varying the batch size from task to task, and which tasks get its largest batch? (c) Only one of those tasks appears again where that paper argues that very large models still need parameter updates. For its largest model, what fine-tuned and few-shot accuracies does it give on that task, and where does the few-shot figure come from? (d) In the source's table, what does the fine-tuned BERT-Large baseline score on that task? (e) What does the BERT paper itself report for BERT-Large on that task in its GLUE test-server table, and how many training examples does it list for the task?

**Gold chain**
1. `search` → METAGENE-1 s5.2: "METAGENE-1 are fine-tuned using low-rank adapters (LoRA) (Hu et al., 2021)". [2501.02045#s5.2#0]
2. `read table` → appendix Table 6: LoRA rank 8, α 16, dropout 0.1, modules query/key/value/dense. [2501.02045:tab6]
3. `read table image` → LoRA Table 9 (the HTML fuses α with the max sequence length) [2106.09685:tab9]:
   - RoBERTa-large LoRA: r_q = r_v = 8, α 16, batch 4 except RTE and STS-B at 8.
   - RoBERTa-base uses α 8.
   - The † variant uses batch 4 for every task.
4. `search (scope LoRA)` → Appendix A: "We take the GPT-3 few-shot result on RTE from the GPT-3 paper (Brown et al., 2020)". Table 8, RTE: few-shot 69.0, fine-tuned 85.4. [2106.09685#sA#0, :tab8]
5. `read table (scope GPT-3)` → SuperGLUE table, RTE: fine-tuned SOTA 92.5, fine-tuned BERT-Large 71.7, GPT-3 few-shot 69.0. [2005.14165:tab:p18b2]
6. `read table (scope BERT)` → GLUE test table: RTE (2.5k), BERT-Large 70.1, BERT-Base 66.4. [1810.04805:tab1]

**Points** (steps 5, final 4):
- [step ×1] rank 8, α 16
- [step ×2] the RoBERTa-large LoRA configuration; batch 8 for RTE and STS-B
- [step ×2] RTE: 85.4 fine-tuned vs 69.0 few-shot, few-shot from the GPT-3 paper
- [final ×2] fine-tuned BERT-Large 71.7
- [final ×2] BERT paper: 70.1 on RTE, 2.5k training examples

**Final answer.** See the points. Note that the two BERT-Large figures (71.7 and 70.1) come from different leaderboards.

**Wrong answers to watch for:** the RoBERTa-base configuration; BERT-Large's SuperGLUE average (69.0) given as its RTE score; STS-B as the task that reappears.
**Shortcut check:** none of the five needles is in the hits at all. This is the cleanest of the 16.
**Uniqueness:**
- METAGENE-1 is the only 7B wastewater model.
- In LoRA's Table 9, only one configuration has r 8, α 16 and a varying batch size.
- Only LoRA's Appendix A compares few-shot with fine-tuning.
- Only GPT-3's table has a "Fine-tuned BERT-Large" row.
- Only BERT's Table 1 lists training-set sizes.

### L04 · dead end in the middle forces a detour (plus a backbone trap) · immunology, retrieval · 7 hops · 7 rounds (deliberately over the 6-round cap)

**Question.** A review of machine-learning models for T-cell-receptor binding prediction describes a BERT-based TCR model and the size of the set it was pre-trained on, and a later TCR language model in the collection benchmarks itself against that BERT-based model. (a) How many sequences was the BERT-based model pre-trained on, and how does its depth and width (layers, heads per layer, embedding size) compare with the later model? (b) The later model sets the temperature of its contrastive loss by following an NLP sentence-embedding method that needed nothing but dropout noise to make its positive views. What temperature does it use, and is that NLP method's own paper in the collection? (c) Among the retrieval papers in the collection that report zero-shot BEIR nDCG@10 for that NLP method, take the one that runs it with a BERT-base backbone. On which single BEIR dataset does the method beat BM25 in that table, and what are the two scores? (d) On that same dataset, what nDCG@10 does the zero-shot retriever that embeds an LLM-written hypothetical document reach, and what BM25 figure does that paper print beside it? (e) In the BEIR table of the paper that introduced the contrastive encoder this hypothetical-document method builds on, after fine-tuning on MS MARCO, which system is best on that dataset, with what score, and is that system's paper in the collection?

**Gold chain**
1. `search` → review: "TCR-BERT [27] … pre-trained on a dataset of 88,403 TCRα and TCRβ sequences". [2312.16594#s4.3.1#0]
2. `search` "TCR-BERT" → SCEPTR, Appendix C: TCR-BERT has "12 self-attention layers, 12 heads each, embedding dimensionality 768"; SCEPTR has 3 layers × 8 heads at 64 dimensions. [2406.06397#s_u16#1, #s_u10#0]
3. `read` → "τ … which we set to 0.05 during training, following previous literature [52]". [52] is Gao et al., SimCSE, and has no matched link. [2406.06397#s2#2]
4. **Dead end, then detour.** No SimCSE paper is in the library. Searching "SimCSE" finds two reporters:
   - E5 Table 1: "For SimCSE, we report results with BERT_base".
   - Contriever Table 11: RoBERTa-large. This is the trap.
   [2212.03533:tab1]
5. `read table` → SimCSE beats BM25 only on ArguAna, 38.3 vs 31.5 (Quora 78.0 vs 78.9). [2212.03533:tab1]
6. `search (scope HyDE)` → ArguAna nDCG@10: HyDE 46.6, BM25 39.7, Contriever 37.9. HyDE's text says it builds on Contriever. The table's caption is wrongly "web search on DL19/20". [2212.10496:tab1]
7. `read table (scope Contriever)` → fine-tuned BEIR table, ArguAna row: Gen-Q 49.3 (best), Splade v2 47.9, Contriever 44.6, BM25 31.5. Gen-Q's paper is not in the library: a second, cheap dead end. [2112.09118:tab2]

**Points** (steps 6, final 5):
- [step ×1] 88,403 sequences
- [step ×1] 12×12×768 vs 3×8×64
- [step ×1] τ 0.05, following SimCSE
- [step ×1] SimCSE is not in the collection; E5 Table 1 is the BERT-base source
- [step ×2] ArguAna 38.3 vs 31.5
- [final ×2] HyDE 46.6, its BM25 39.7
- [final ×3] Gen-Q 49.3 best, not in the collection

**Final answer.** As in the points. The BM25 figure differs between papers: 31.5 in E5 and Contriever, 39.7 in HyDE.

**Wrong answers to watch for:** Contriever's Table 11 as the source; Quora as a SimCSE win (true only for RoBERTa-large); an invented SimCSE paper in the collection.
**Shortcut check:** hops 1–3 are in the hits (ranks 13–25) but not in the quick evidence. The final Contriever row is at rank 5 in the hits but not in the quick evidence. HyDE's table is not in the hits.
**Rounds:** 7, by design. An agent that already knows HyDE uses Contriever can merge rounds 6 and 7. With the current cap of 6 rounds, the agent should run out after (d) and say that (e) is unfinished. This is the case meant to show how it reports running out.
**Overlap:** it starts in the same two TCR papers as the new Z06, but asks for different facts. Its last table is Z04's table, but a different row (ArguAna, not MS MARCO).

## 6. Z06 replaced (TCRdist consistency chain)

The old Z06 (ClimODE parameter counts) half-leaked in quick mode, so I replaced it with the finder's TCRdist backup after checking it myself.

**Question.** A 2024 paper pre-trains a small T cell receptor language model with autocontrastive learning and benchmarks nearest-neighbour binder prediction with 200 reference receptors per epitope. In its per-epitope supplementary table, a baseline beats the new model on exactly one epitope. Which epitope, which baseline, and by how much AUROC? For that epitope, how many separate studies supplied the training/validation data and the test data of the paper's fine-tuning task? Finally, according to the collection's review of machine learning for TCR binding prediction, how is that baseline computed: which loops does it compare, with which substitution matrix, and which loop gets a higher weight?

**Gold chain**
1. SCEPTR Table SI, image-checked: TTDPSFLGRY has TCRdist 0.720 (bold) vs SCEPTR 0.708. SCEPTR is best on the other five epitopes.
2. Table SII: TTDPSFLGRY training/validation PMID:35383307, test PMID:35750048, one study each.
3. Review (2312.16594 s4.1): TCRdist compares CDR1, CDR2, CDR2.5 and CDR3 using BLOSUM62 with a gap penalty, gives CDR3 a higher weight, and normalises by alignment length.

**Final answer.** TTDPSFLGRY; TCRdist beats SCEPTR by 0.012 AUROC (0.720 vs 0.708); one study for each split; TCRdist compares CDR1/2/2.5/3 with BLOSUM62, weighting CDR3 more.

**Shortcut check:** none of the four needles is in the quick evidence (the hits hold them at ranks 1–10).
**Minimum rounds:** 3.

The old Z06 is kept in the scratchpad backup, not in the yaml.

## 7. Caveats
- **The scorer's limits:** keyword matching can't check arithmetic or image-only values. Those points are marked `manual_check: true` (Z02, Z08, Z09 finals, Z03 Fig. 1).
- **Z06 was replaced** (the ClimODE version half-leaked); the new TCRdist chain is clean in the shortcut check.
- **Backup left:** the RCE study → O'Gorman 2015 chain (9 %/K tropics vs 4 %/K extratropics), from the finder; not checked by me. The TCRdist backup is now Z06.
- **Shared papers:** L04 and the new Z06 start in the same two TCR papers; L04 and Z04 read the same Contriever table (different rows); L01 and Z05 both end in the ConvLSTM paper (different tables). Each asks for different facts.
