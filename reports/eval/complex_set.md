# Complex eval set (multi-section, multi-paper)

12 questions (X10-X21) that need several sections of 2-4 papers each. Written on 2026-12-23 by reading the parsed records (`data/store/records`), not from memory. Every point carries an exact quote, and `scripts/build_complex_cases.py` checks each quote against the chunk or table it came from.

- Source: `eval/cases_complex.src.yaml` (edit this). Built: `eval/cases_complex.yaml` (`python scripts/build_complex_cases.py`).
- Run: `python scripts/run_eval.py --agent searchfirst --cases-file eval/cases_complex.yaml --budget 12000 --out reports/eval/<name>`, then `python scripts/eval_report.py reports/eval/<name>`.
- Coverage check without the LLM: `python scripts/check_complex_cases.py` writes `reports/eval/complex_plain_search.json`.

## Patterns and domains

| pattern | cases |
|---|---|
| claim_vs_test | X10 (meteorology); X11 (ml) |
| method_comparison | X12 (metagenomics); X13 (ml) |
| numbers_alignment | X14 (ml); X15 (meteorology) |
| limitations | X16 (ml); X17 (immunology) |
| cross_domain | X18 (ml, metagenomics, immunology); X19 (ml, meteorology, metagenomics) |
| citation_chain | X20 (metagenomics); X21 (meteorology) |

## One plain search is not enough

Plain search = hybrid BM25 + dense on text and breadcrumbs, raw question, no hints, top 10 chunks. First agent search = the search-first agent's search tool with the paper names code reads from the question. Target: under half the gold sections reached by one plain search.

| case | pattern | gold papers | gold sections | plain: sections / papers | first agent search: sections / papers |
|---|---|---|---|---|---|
| X10 | claim_vs_test | 2 | 7 | 2/7 / 2/2 | 2/7 / 1/2 |
| X11 | claim_vs_test | 2 | 6 | 2/6 / 2/2 | 2/6 / 2/2 |
| X12 | method_comparison | 4 | 7 | 2/7 / 2/4 | 3/7 / 4/4 |
| X13 | method_comparison | 2 | 6 | 2/6 / 1/2 | 3/6 / 2/2 |
| X14 | numbers_alignment | 3 | 5 | 2/5 / 2/3 | 3/5 / 3/3 |
| X15 | numbers_alignment | 3 | 7 | 1/7 / 2/3 | 1/7 / 3/3 |
| X16 | limitations | 3 | 6 | 0/6 / 2/3 | 0/6 / 3/3 |
| X17 | limitations | 3 | 7 | 3/7 / 2/3 | 3/7 / 2/3 |
| X18 | cross_domain | 3 | 7 | 2/7 / 2/3 | 3/7 / 2/3 |
| X19 | cross_domain | 3 | 7 | 3/7 / 2/3 | 4/7 / 3/3 |
| X20 | citation_chain | 2 | 7 | 2/7 / 2/2 | 1/7 / 2/2 |
| X21 | citation_chain | 2 | 7 | 4/7 / 2/2 | 0/7 / 1/2 |

Plain search reaches under half the gold sections in 11 of 12 cases (mean share 0.32). The exception is X21 (4 of 7). Papers are usually found; the missing part is the other sections inside them.

## The questions

### X10 · claim_vs_test · meteorology

**Q:** FourCastNet's authors say it can forecast extreme events such as tropical cyclones. What did a later study find when it retrained FourCastNet without strong cyclones, and how does that square with the original claims?

Gold sections: FourCastNet › Introduction; FourCastNet › Hurricanes; FourCastNet › Training; Can AI weather models predict out-of-dis › Preparing the 5 training sets; Can AI weather models predict out-of-dis › Failure to Extrapolate to Out-of-Distribution Gray Swan TCs; Can AI weather models predict out-of-dis › Some Success Generalizing Across Tropical Basins; Can AI weather models predict out-of-dis › Forecasts Lack Physical Consistency

Points (each with a quote in the YAML):

- FourCastNet claims to resolve extreme events such as tropical cyclones and atmospheric rivers — *FourCastNet, Introduction*
- FourCastNet forecast the formation, intensification and track of Hurricane Michael — *FourCastNet, Hurricanes*
- FourCastNet was trained on ERA5 from 1979 to 2015 — *FourCastNet, Training*
- the later study removed Category 3-5 tropical cyclones (mslp below 988 hPa) from training — *Can AI weather models predict out-of-dis, Preparing the 5 training sets*
- noTC forecasts a moderate Category 3 storm instead of Category 5 (false negative) — *Can AI weather models predict out-of-dis, Failure to Extrapolate to Out-of-Distribution Gray Swan TCs*
- models trained without one basin (noWP, noNA) still generalize across basins — *Can AI weather models predict out-of-dis, Some Success Generalizing Across Tropical Basins*
- gradient-wind balance is not observed within 200 km of the TC center — *Can AI weather models predict out-of-dis, Forecasts Lack Physical Consistency*

<details><summary>Reference answer</summary>

FourCastNet's authors state that, thanks to its 0.25° resolution, it resolves extreme events such as tropical cyclones and atmospheric rivers, and show it forecasting the formation, intensification and track of Hurricane Michael. It was trained on ERA5 from 1979 to 2015. The gray swan study retrained FourCastNet after removing every sample with tropical mslp below 988 hPa (roughly Category 3-5 storms, 25% of the data). This noTC model forecasts a moderate Category 3 storm where a Category 5 occurred, a false negative, so it cannot extrapolate to stronger unseen storms. Models that only lost one basin (noWP, noNA) did significantly better than noTC, so FourCastNet generalizes across basins for dynamically similar storms. Forecasts also lack gradient-wind balance within about 200 km of the storm center. The original claims hold for storm types seen in training, not for unseen extremes.
</details>

### X11 · claim_vs_test · ml

**Q:** The ViT paper argues that large-scale pre-training matters more than convolutional inductive bias. How does CLIP, which trains ViT image encoders, bear this out? Give the data sizes and the compute comparison.

Gold sections: ViT › INTRODUCTION; ViT › PRE-TRAINING DATA REQUIREMENTS; CLIP › Creating a Sufficiently Large Dataset; CLIP › Training; CLIP › Representation Learning; CLIP › Results

Points (each with a quote in the YAML):

- Transformers lack inductive biases of CNNs such as translation equivariance and locality — *ViT, INTRODUCTION*
- large scale training (14M-300M images) trumps inductive bias — *ViT, INTRODUCTION*
- on JFT subsets ResNets do better at 9M images, ViT better from 90M images — *ViT, PRE-TRAINING DATA REQUIREMENTS*
- CLIP is trained on 400 million image-text pairs — *CLIP, Creating a Sufficiently Large Dataset*
- CLIP trains 5 ResNets and 3 Vision Transformers — *CLIP, Training*
- CLIP vision transformers are about 3x more compute efficient than CLIP ResNets — *CLIP, Representation Learning*
- best CLIP model ViT-L/14 at 336 pixels is state of the art on 21 of 27 datasets — *CLIP, Results*

<details><summary>Reference answer</summary>

ViT's authors note that Transformers lack CNN inductive biases such as translation equivariance and locality, so they generalize poorly on small data, but that training on 14M-300M images trumps inductive bias. On JFT subsets, ResNets do better at 9M images while ViT is better from 90M images upward. CLIP trains on a new dataset of 400 million image-text pairs and trains 5 ResNets and 3 Vision Transformers as image encoders. It finds its vision transformers about 3x more compute efficient than its ResNets. Its best model, ViT-L/14 at 336x336 pixels, reaches the state of the art on 21 of 27 linear-probe datasets. CLIP thus supports the claim at a much larger data scale.
</details>

### X12 · method_comparison · metagenomics

**Q:** Kraken, Kraken 2, KrakenUniq and Bracken all build on k-mer classification. What does each one add, and which speed, memory or accuracy gains does each report?

Gold sections: Kraken › Results and discussion; Kraken › Abstract; Kraken › Conclusions; Kraken 2 › Abstract; KrakenUniq › Background; KrakenUniq › Results on biological samples for infectious disease diagnosis; Bracken › Abstract

Points (each with a quote in the YAML):

- Kraken maps each k-mer to the lowest common ancestor (LCA) of genomes containing it — *Kraken, Results and discussion*
- Kraken classifies 4.1 million reads per minute, 909 times faster than Megablast — *Kraken, Abstract*
- Kraken's default database requires 70 GB of memory — *Kraken, Conclusions*
- Kraken 2 uses a compact hash table mapping minimizers to LCAs — *Kraken 2, Abstract*
- Kraken 2 uses 85% less memory than Kraken 1 — *Kraken 2, Abstract*
- Kraken 2 classifies 93 million reads per minute, over 5 times faster than Kraken 1 — *Kraken 2, Abstract*
- KrakenUniq counts unique k-mers per taxon with HyperLogLog — *KrakenUniq, Background*
- unique k-mer counts separate true and false positives better than read counts — *KrakenUniq, Results on biological samples for infectious disease diagnosis*
- Bracken re-estimates species abundance (Bayesian) from Kraken's LCA assignments — *Bracken, Abstract*

<details><summary>Reference answer</summary>

Kraken stores, for every k-mer, the lowest common ancestor (LCA) of the genomes containing it and classifies a read from its k-mers; it reaches over 4.1 million reads per minute, 909 times faster than Megablast, but its default database needs 70 GB of memory. Kraken 2 replaces the sorted k-mer list with a probabilistic compact hash table mapping minimizers to LCAs, making the database about 85% smaller and classifying over 93 million reads per minute, more than 5 times faster than Kraken 1. KrakenUniq adds a HyperLogLog count of unique k-mers per taxon, and these counts separate true from false positives better than read counts. Bracken does not classify reads itself: it takes Kraken's assignments, many of which stop at the LCA, and re-estimates species and genus abundance with a Bayesian model.
</details>

### X13 · method_comparison · ml

**Q:** Compare how InstructGPT (PPO-based RLHF) and DPO optimise a language model on human preferences: the objective, how each keeps the policy close to the reference model, and the results each reports.

Gold sections: InstructGPT › Models; InstructGPT › Introduction; DPO › Introduction; DPO › Can DPO scale to real preference datasets?; DPO › DPO Implementation Details and Hyperparameters; DPO › Generalization to a new input distribution

Points (each with a quote in the YAML):

- InstructGPT adds a per-token KL penalty from the SFT model — *InstructGPT, Models*
- PPO-ptx mixes pretraining gradients into PPO to fix regressions (alignment tax) — *InstructGPT, Introduction*
- outputs of the 1.3B PPO-ptx model are preferred to the 175B GPT-3 — *InstructGPT, Introduction*
- DPO optimises with a simple binary cross-entropy (classification) loss, no reinforcement learning — *DPO, Introduction*
- DPO win rate about 61% on TL;DR summarization vs PPO 57% — *DPO, Can DPO scale to real preference datasets?*
- DPO uses beta 0.5 for TL;DR — *DPO, DPO Implementation Details and Hyperparameters*
- DPO and PPO are also compared under distribution shift on CNN/DailyMail — *DPO, Generalization to a new input distribution*

<details><summary>Reference answer</summary>

InstructGPT trains a reward model and then optimises the policy with PPO, adding a per-token KL penalty from the SFT model to avoid over-optimising the reward model. Its PPO-ptx variant also mixes pretraining gradients into PPO to reduce the alignment tax, the lower performance on some public NLP tasks. Outputs of the 1.3B PPO-ptx model are preferred to those of the 175B GPT-3. DPO removes the reinforcement learning step and optimises the policy with a simple binary cross-entropy objective on preference pairs, with β (0.5 for TL;DR) setting the strength of the implicit KL constraint. On TL;DR summarization DPO reaches a win rate of about 61% against 57% for PPO, and the two are also compared under distribution shift on CNN/DailyMail news articles.
</details>

### X14 · numbers_alignment · ml

**Q:** Collect the Natural Questions (NQ) retrieval numbers that DPR, Contriever and E5 report. For each, state the metric and whether the model was supervised or unsupervised, so the numbers can be compared fairly.

Gold sections: DPR › Experiments: Passage Retrieval; Contriever › Hyperparameters for multilingual fine-tuning; Contriever › Results; E5 › Results on BEIR benchmark; E5 › Implementation Details

Points (each with a quote in the YAML):

- DPR top-20 accuracy on NQ 78.4 vs BM25 59.1 — *DPR, Experiments: Passage Retrieval* (table 2004.04906:tab2)
- DPR top-100 accuracy on NQ 85.4 — *DPR, Experiments: Passage Retrieval* (table 2004.04906:tab2)
- unsupervised Contriever recall@100 on NQ 77.1 vs BM25 76.0 — *Contriever, Hyperparameters for multilingual fine-tuning* (table 2112.09118:tab11)
- fine-tuned Contriever nDCG@10 on BEIR NQ 49.8 — *Contriever, Results* (table 2112.09118:tab2)
- unsupervised E5-PT large nDCG@10 on NQ 41.7 vs Contriever 25.4 — *E5, Results on BEIR benchmark* (table 2212.03533:tab1)
- fine-tuned E5 large R@20 on NQ 86.4 — *E5, Implementation Details* (table 2212.03533:tab12)

<details><summary>Reference answer</summary>

DPR reports top-20 retrieval accuracy on the NQ test set of 78.4 for its single-dataset supervised model against 59.1 for BM25, and 85.4 top-100. Contriever, trained without labels, reaches a recall@100 of 77.1 on NQ against 76.0 for BM25, and after fine-tuning on MS MARCO an nDCG@10 of 49.8 on BEIR NQ. E5 reports that its unsupervised E5-PT large reaches an nDCG@10 of 41.7 on NQ, against 25.4 for unsupervised Contriever, and its fine-tuned E5 large reaches an R@20 of 86.4 on NQ. The metrics differ (top-k answer accuracy, recall@100, nDCG@10, R@20) and so do the training settings, so only numbers with the same metric and setting can be compared directly.
</details>

### X15 · numbers_alignment · meteorology

**Q:** GraphCast, Pangu-Weather and FourCastNet all forecast at 0.25°. Line up their training years, their inference speed and their headline skill or speed claims.

Gold sections: GraphCast › GraphCast; GraphCast › Architecture overview; GraphCast › Abstract; Pangu-Weather › Data Preparation and the Pre-training Task; Pangu-Weather › INTRODUCTION; FourCastNet › Training; FourCastNet › Introduction

Points (each with a quote in the YAML):

- GraphCast trained on 39 years (1979-2017) of ERA5 — *GraphCast, GraphCast*
- GraphCast makes a 10-day forecast in under 60 seconds on one Cloud TPU v4 — *GraphCast, Architecture overview*
- GraphCast outperforms operational systems on 90% of 1380 verification targets — *GraphCast, Abstract*
- Pangu-Weather trains on 1979-2017, validates on 2019, tests on 2018, 2020, 2021 — *Pangu-Weather, Data Preparation and the Pre-training Task*
- Pangu-Weather inference takes 1,400 ms on a single GPU, more than 10000x faster than IFS — *Pangu-Weather, INTRODUCTION*
- FourCastNet trains on 1979-2015 and validates on 2016 and 2017 — *FourCastNet, Training*
- FourCastNet is about 45,000 times faster than NWP — *FourCastNet, Introduction*
- FourCastNet takes 7 seconds on four GPUs for a 100-member 24-hour forecast (as reported by Pangu-Weather) — *Pangu-Weather, INTRODUCTION*

<details><summary>Reference answer</summary>

GraphCast trains on 39 years (1979-2017) of ERA5, produces a 10-day 0.25° forecast in under 60 seconds on a single Cloud TPU v4, and outperforms the best operational deterministic systems on 90% of 1380 verification targets. Pangu-Weather also trains on 1979-2017, validates on 2019 and tests on 2018, 2020 and 2021; its inference takes 1,400 ms on a single GPU, which it puts at more than 10000x faster than the operational IFS. FourCastNet trains on 1979-2015 and validates on 2016-2017, and estimates itself at about 45,000 times faster than traditional NWP on a node-hour basis. The Pangu-Weather paper reports that FourCastNet needs 7 seconds on four GPUs for a 100-member 24-hour forecast. The speed figures use different hardware and units, so they are not directly comparable.
</details>

### X16 · limitations · ml

**Q:** What limitations or failure modes do RAPTOR, GraphRAG and Self-RAG report about their own methods?

Gold sections: RAPTOR › METHODS; RAPTOR › SCALABILITY AND COMPUTATIONAL EFFICIENCY OF THE TREE-BUILDING PROCESS; GraphRAG › Limitations of evaluation approach; GraphRAG › Source Documents → Text Chunks; Self-RAG › ETHICAL CONCERNS; Self-RAG › ANALYSIS

Points (each with a quote in the YAML):

- about 4% of RAPTOR's summaries contained minor hallucinations — *RAPTOR, METHODS*
- RAPTOR tree construction cost scales linearly with document length — *RAPTOR, SCALABILITY AND COMPUTATIONAL EFFICIENCY OF THE TREE-BUILDING PROCESS*
- GraphRAG was evaluated only on two corpora of about 1 million tokens — *GraphRAG, Limitations of evaluation approach*
- GraphRAG did not compare fabrication rates (e.g. SelfCheckGPT) — *GraphRAG, Limitations of evaluation approach*
- longer chunks need fewer LLM calls but degrade recall — *GraphRAG, Source Documents → Text Chunks*
- Self-RAG can still generate outputs not fully supported by citations — *Self-RAG, ETHICAL CONCERNS*
- longer, more fluent Self-RAG generations have more claims not fully supported by citations — *Self-RAG, ANALYSIS*

<details><summary>Reference answer</summary>

RAPTOR reports that about 4% of its generated summaries contained minor hallucinations, which did not propagate to parent nodes or visibly hurt question answering, and that its tree construction cost grows linearly with document length. GraphRAG says its evaluation covered only two corpora of about 1 million tokens each, so generalization to other domains is open, and that it did not compare fabrication rates with methods such as SelfCheckGPT. It also notes a chunk-size trade-off: longer chunks need fewer LLM calls but recall less of the information early in the chunk. Self-RAG states it can still produce outputs not fully supported by its citations, and that longer, more fluent generations tend to contain more such unsupported claims.
</details>

### X17 · limitations · immunology

**Q:** Bring together the obstacles to effective CAR-T cell therapy described across these reviews: what limits its efficacy, what drives and treats cytokine release syndrome, and why do T cells in tumours become exhausted?

Gold sections: CAR-T cell therapy: current limitations  › Limitations of CAR-T cell therapy Antigen escape; CAR-T cell therapy: current limitations  › Abstract; CAR-T cell therapy: current limitations  › CAR-T cell-associated toxicities; Cytokine release syndrome › Pathophysiology of CRS; Cytokine release syndrome › Clinical management of CRS; T-cell exhaustion in the tumor microenvi › Intrinsic Mechanisms Involving in T-Cell Exhaustion and Differentiation in TME; CAR-T cell therapy: current limitations  › Immunosuppressive microenvironment

Points (each with a quote in the YAML):

- antigen escape: partial or complete loss of target antigen expression — *CAR-T cell therapy: current limitations , Limitations of CAR-T cell therapy Antigen escape*
- restricted trafficking and limited tumor infiltration — *CAR-T cell therapy: current limitations , Abstract*
- CRS is mediated by IL-6 and treated with tocilizumab and corticosteroids — *CAR-T cell therapy: current limitations , CAR-T cell-associated toxicities*
- IL-6, IL-10 and interferon gamma are the core elevated cytokines in CRS — *Cytokine release syndrome, Pathophysiology of CRS*
- endothelial cells are an important IL-6 source; endothelial activation links CRS with neurotoxicity — *Cytokine release syndrome, Pathophysiology of CRS*
- tocilizumab does not cross the blood-brain barrier, so corticosteroids are used for neurotoxicity — *Cytokine release syndrome, Clinical management of CRS*
- exhausted T cells express inhibitory receptors PD-1, CTLA-4, TIM-3, LAG-3 — *T-cell exhaustion in the tumor microenvi, Intrinsic Mechanisms Involving in T-Cell Exhaustion and Differentiation in TME*
- CAR-T exhaustion is triggered by co-inhibitory pathways, so checkpoint blockade is combined — *CAR-T cell therapy: current limitations , Immunosuppressive microenvironment*

<details><summary>Reference answer</summary>

The CAR-T review lists antigen escape, the partial or complete loss of the target antigen, together with restricted trafficking, limited tumour infiltration, on-target off-tumour effects, the immunosuppressive microenvironment and severe toxicities as barriers. It describes cytokine release syndrome as mainly IL-6 mediated and managed with the IL-6 receptor blocker tocilizumab and corticosteroids. The CRS review adds that IL-6, IL-10 and interferon-gamma are the core elevated cytokines, that endothelial cells are an important IL-6 source in severe CRS and may link it to neurotoxicity, and that tocilizumab does not cross the blood-brain barrier and so does little for CRES. The exhaustion review explains that tumour T cells express inhibitory receptors such as PD-1, CTLA-4, TIM-3, LAG-3, BTLA and TIGIT. The CAR-T review ties poor CAR-T persistence to exhaustion through co-inhibitory pathways, which is why CAR-T is being combined with checkpoint blockade.
</details>

### X18 · cross_domain · ml, metagenomics, immunology

**Q:** Contrastive learning is used for text retrieval (Contriever), metagenomic binning (CLMB) and T cell receptor representations (SCEPTR). How does each one build its positive pairs or augmented views, and what does each report about that choice?

Gold sections: Contriever › Building positive pairs from a single document; Contriever › Results; CLMB › Data augmentation; CLMB › Abstract; CLMB › Introduction; Contrastive learning of T cell receptor  › B. Autocontrastive learning as a pre-training strategy; Contrastive learning of T cell receptor  › C. Ablation studies

Points (each with a quote in the YAML):

- Contriever samples two independent spans (cropping) from a document as a positive pair — *Contriever, Building positive pairs from a single document*
- Contriever: in-batch negatives average 31.9 vs MoCo 30.1 nDCG@10 — *Contriever, Results* (table 2112.09118:tab6)
- CLMB augments contig features with Gaussian noise, random mask and random shift — *CLMB, Data augmentation*
- CLMB random mask masks each feature dimension with probability 0.01 — *CLMB, Data augmentation*
- CLMB recovers the most near-complete genomes — *CLMB, Abstract, Introduction*
- SCEPTR makes views by dropout noise and censoring residues or whole chains (autocontrastive) — *Contrastive learning of T cell receptor , B. Autocontrastive learning as a pre-training strategy*
- SCEPTR pre-trained on close to a million paired TCRs — *Contrastive learning of T cell receptor , B. Autocontrastive learning as a pre-training strategy*
- ablations show autocontrastive learning is the main factor in SCEPTR's performance — *Contrastive learning of T cell receptor , C. Ablation studies*

<details><summary>Reference answer</summary>

Contriever builds positive pairs by independent cropping, sampling two spans of the same document, and compares two ways of getting negatives: in-batch negatives average 31.9 nDCG@10 on its BEIR subset against 30.1 for MoCo. CLMB treats augmentation as modelling sequencing noise and creates two augmented views of each contig's feature vector with Gaussian noise, random masking (each dimension masked with probability 0.01) and random shifts. With this it recovers the most near-complete genomes on almost all benchmark datasets. SCEPTR uses autocontrastive learning: it creates two views of a TCR with dropout noise plus random censoring of residues or whole chains, and pre-trains on close to a million paired TCRs. Its ablations indicate that autocontrastive learning is the main reason it closes the gap to alignment-based methods.
</details>

### X19 · cross_domain · ml, meteorology, metagenomics

**Q:** ViT turns an image into a sequence of patch tokens for a Transformer. How do ClimaX (weather and climate) and METAGENE-1 (metagenomic sequences) adapt the tokenization and the Transformer to their data?

Gold sections: ViT › VISION TRANSFORMER (VIT); ClimaX › Variable tokenization; ClimaX › Variable aggregation; ClimaX › Transformer; METAGENE-1 › Tokenization; METAGENE-1 › METAGENE-1 Architecture; METAGENE-1 › Introduction

Points (each with a quote in the YAML):

- ViT reshapes the image into a sequence of flattened 2D patches; the number of patches is the sequence length — *ViT, VISION TRANSFORMER (VIT)*
- ClimaX variable tokenization: each variable is tokenized separately because datasets have different variables (CMIP6) — *ClimaX, Variable tokenization*
- ClimaX variable aggregation because sequence length grows with the number of variables (up to 48) — *ClimaX, Variable aggregation*
- ClimaX extends a standard ViT with 8 attention layers and embedding size 1024 — *ClimaX, Transformer*
- METAGENE-1 uses byte-pair encoding (BPE) instead of fixed-length k-mer tokenization — *METAGENE-1, Tokenization*
- METAGENE-1 is a decoder-only transformer of about 7 billion parameters (GPT/Llama style) — *METAGENE-1, METAGENE-1 Architecture*
- METAGENE-1 is pretrained on over 1.5 trillion base pairs from wastewater — *METAGENE-1, Introduction*

<details><summary>Reference answer</summary>

ViT reshapes an image into a sequence of flattened 2D patches, so the number of patches becomes the Transformer's input length. ClimaX notes that this works for RGB images but not for climate data, where datasets such as those of CMIP6 have different variables. It therefore tokenizes each variable separately. Because that makes the sequence grow linearly with the number of variables (up to 48), it aggregates the variables at each position with cross-attention before a standard ViT with 8 attention layers and embedding size 1024. METAGENE-1 tokenizes nucleic acid reads with byte-pair encoding, which, unlike fixed-length k-mers, gives flexible token sizes and handles novel sequences. It is a decoder-only, GPT/Llama-style transformer of about 7 billion parameters, pretrained on over 1.5 trillion base pairs of wastewater sequencing data.
</details>

### X20 · citation_chain · metagenomics

**Q:** DeepVirFinder builds on VirFinder. What method did VirFinder use and how well did it perform in its own paper, and by how much does DeepVirFinder report improving on it for short sequences?

Gold sections: VirFinder › The effects of k-mer length and contig length; VirFinder › Evaluation of VirFinder with contigs subsampled from known virus and host genomes; VirFinder › VirFinder’s performance on assembled contigs from simulated metagenomic samples; VirFinder › Example application: identification and analysis of viral communities in human gut metagenomes from a liver cirrhosis study; DeepVirFinder › Predicting viral sequences using convolutional neural networks; DeepVirFinder › DeepVirFinder outperforms VirFinder; DeepVirFinder › Determining the optimal model for DeepVirFinder

Points (each with a quote in the YAML):

- VirFinder uses k-mer frequency features with a lasso-regularised logistic regression — *VirFinder, The effects of k-mer length and contig length*
- VirFinder trained on genomes sequenced before 1 January 2014 and tested on later ones — *VirFinder, Evaluation of VirFinder with contigs subsampled from known virus and host genomes*
- VirFinder AUROC 0.90-0.93 for assembled contigs over 500 bp — *VirFinder, VirFinder’s performance on assembled contigs from simulated metagenomic samples*
- VirFinder-based model separated cirrhosis patients with AUROC 0.87 vs 0.77 for VirSorter — *VirFinder, Example application: identification and analysis of viral communities in human gut metagenomes from a liver cirrhosis study*
- DeepVirFinder uses a convolutional neural network (convolutional, pooling, fully connected, dropout layers) — *DeepVirFinder, Predicting viral sequences using convolutional neural networks*
- DeepVirFinder AUROC 0.9494 vs VirFinder 0.9163 at 500 bp — *DeepVirFinder, DeepVirFinder outperforms VirFinder*
- optimal k-mer length 8 in VirFinder; DeepVirFinder motif length 10 — *DeepVirFinder, Determining the optimal model for DeepVirFinder*

<details><summary>Reference answer</summary>

VirFinder extracts k-mer frequency features from a contig and scores it with a logistic regression model with lasso regularization. It was trained on genomes sequenced before 1 January 2014 and tested on genomes sequenced after that date. On assembled contigs it reached AUROC 0.90-0.93 for contigs over 500 bp, and a model built on VirFinder-binned contigs separated liver cirrhosis patients with AUROC 0.87 against 0.77 for VirSorter bins. DeepVirFinder replaces the k-mer model with a convolutional neural network and finds a motif length of 10 best, close to VirFinder's optimal k-mer length of 8. It reports the largest gains for short sequences: AUROC 0.8766, 0.9272 and 0.9494 for 150, 300 and 500 bp against 0.8101, 0.8771 and 0.9163 for VirFinder.
</details>

### X21 · citation_chain · meteorology

**Q:** FuXi follows GraphCast's training approach and compares against it. What does FuXi say about GraphCast, and what did the GraphCast paper itself report on the same points?

Gold sections: FuXi › Introduction; GraphCast › Abstract; FuXi › Fine-tuning cascaded models; GraphCast › GraphCast; FuXi › One-step Pre-training; GraphCast › Architecture overview; FuXi › Deterministic forecast metrics comparison

Points (each with a quote in the YAML):

- FuXi says GraphCast outperforms HRES in 90% of 2760 variable and lead time combinations — *FuXi, Introduction*
- GraphCast itself reports outperforming on 90% of 1380 verification targets — *GraphCast, Abstract*
- FuXi fine-tunes with a curriculum raising autoregressive steps from 2 to 12, following GraphCast — *FuXi, Fine-tuning cascaded models*
- GraphCast increased autoregressive steps from 1 to 12 (six hours to three days) during training — *GraphCast, GraphCast*
- FuXi pre-trains on one step then fine-tunes, similar to GraphCast — *FuXi, One-step Pre-training*
- GraphCast is a graph neural network on a multi-mesh from an icosahedron refined 6 times — *GraphCast, Architecture overview*
- FuXi compares ACC and RMSE with ECMWF HRES and GraphCast — *FuXi, Deterministic forecast metrics comparison*

<details><summary>Reference answer</summary>

FuXi describes GraphCast as an autoregressive graph neural network that outperforms ECMWF HRES in 90% of 2760 variable and lead-time combinations; the GraphCast paper itself reports beating the best operational deterministic systems on 90% of 1380 verification targets, so the denominators differ. FuXi copies GraphCast's two-stage training, one-step pre-training followed by fine-tuning with a curriculum that raises the autoregressive steps from 2 to 12. GraphCast's own curriculum raised them from 1 to 12, six hours to three days. GraphCast's architecture is a GNN on a multi-mesh built by refining an icosahedron six times. FuXi then compares its latitude-weighted ACC and RMSE with ECMWF HRES and GraphCast.
</details>

## Scoring (`score_complex` in `src/sar/eval/score.py`)

- **points**: share of must_include points found in the answer (same keyword + number match as the old scorer).
- **grounded**: point found AND one of its gold sections reached the evidence list.
- **supported**: point found AND (gold section read OR the point matches the text of anything the agent read). Papers repeat facts outside the quoted section, so this, not grounded, decides `complete`.
- **gold section recall**: share of gold sections read, counted three ways: any evidence including summaries, direct chunks or tables only, and evidence the answer cites.
- **sections read** vs **min_sections**; **paper recall** as before.
- **complete**: every point supported.

Where it is crude: a point counts as found if its words and numbers appear anywhere in the answer, even in the wrong sentence or attributed to the wrong paper. A section counts as read if any chunk of it was read, not necessarily the chunk holding the quote. A summary's cited chunks count as read although the summary may have dropped the detail. Paraphrases with different words are missed.
