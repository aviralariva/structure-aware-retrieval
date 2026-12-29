# Held-out hard set Y01–Y15 (draft for review)

Unabridged: full quotes, accepted alternatives, pages (page = 0-indexed page_idx + 1). Revised after review: 107 points.

### Y01 · claim vs test

Q: A study of COVID-19 patients in Wuhan reported that their T cells were depleted and exhausted. How far did T cell counts fall (give the median counts for non-ICU and ICU patients), which counts were tied to survival, and what exhaustion markers did it track? A later study of SARS-CoV-2-specific T cells in acute and convalescent patients looked at the same markers: what did it find in each phase, and how does it interpret PD-1 expression?

Papers: PMC7205903 (Reduction and Functional Exhaustion of T Cells in Patients With Coronavirus Disease 2019 (COVID-19)); PMC7427556 (Robust T Cell Immunity in Convalescent Individuals with Asymptomatic or Mild COVID-19)
Sections: PMC7205903/s_abstract, PMC7205903/s_u10, PMC7427556/s_u14, PMC7427556/s_u7

1. median total T cells 652 in non-ICU patients vs 261 in ICU patients
   Source: PMC7205903 s_u10 "Decreased Numbers of Total T Cells, CD4+, and CD8+ Subsets in COVID-19 Patients", p.3
   Quote: "the median value of total T cells, $\mathrm{CD4^{+}}$ and CD8 $^{+}$ T cell counts were 652, 342, and 208, respectively; the median value decreased to 261, 198, and 64.3"
2. total T cells below 800, CD8 below 300 or CD4 below 400 per microlitre correlated with lower survival
   Source: PMC7205903 s_abstract "Abstract", p.1
   Quote: "Counts of total T cells, CD8+ T cells or CD4 $^{+}$ T cells lower than 800, 300, or 400/µL, respectively, were negatively correlated with patient survival"
3. PD-1 and Tim-3 on T cells increased from prodromal to symptomatic and ICU stages
   Source: PMC7205903 s_abstract "Abstract", p.1
   Quote: "Increasing PD-1 and Tim-3 expression on T cells was seen as patients progressed from prodromal to overtly symptomatic stages"
4. acute-phase SARS-CoV-2-specific T cells had an activated cytotoxic phenotype (CD38, HLA-DR, Ki-67, granzyme B, perforin)
   Source: PMC7427556 s_u7 "SUMMARY", p.3
   Quote: "Acute-phase SARS-CoV-2-specific T cells displayed a highly activated cytotoxic phenotype that correlated with various clinical markers of disease severity"
5. convalescent-phase SARS-CoV-2-specific T cells were polyfunctional with a stem-like memory phenotype
   Source: PMC7427556 s_u7 "SUMMARY", p.3
   Quote: "convalescent-phase SARS-CoV-2-specific T cells were polyfunctional and displayed a stem-like memory phenotype"
6. PD-1 expression likely indicates early activation rather than exhaustion
   Source: PMC7427556 s_u14 "DISCUSSION", p.8
   Quote: "the expression of multiple inhibitory receptors, including PD-1, likely indicates early activation rather than exhaustion"

Reference answer: The Wuhan study (522 patients) found T cell counts sharply reduced: median total, CD4+ and CD8+ counts of 652, 342 and 208 per µL in non-ICU patients fell to 261, 198 and 64.3 in ICU patients. Total T, CD8+ and CD4+ counts below 800, 300 and 400/µL were negatively correlated with survival. PD-1 was higher on patients' T cells, and PD-1 and Tim-3 rose as patients went from prodromal to symptomatic and ICU stages, which the authors read as exhaustion. The later study found that acute-phase SARS-CoV-2-specific T cells were highly activated and cytotoxic (CD38, HLA-DR, Ki-67, PD-1, TIM-3, granzyme B, perforin), while convalescent-phase cells were polyfunctional with a stem-like memory phenotype; responses were detectable even in seronegative exposed family members and after asymptomatic or mild disease. It argues that PD-1 and other inhibitory receptors likely mark early activation rather than exhaustion.

### Y02 · numbers alignment

Q: Compare the sizes of the antibody-antigen datasets in these papers: how many antibody-antigen complex structures and Fv regions SAbDab held when it was published, how many samples AVIDa-hIL6's comparison lists for SAbDab in 2023, how many binding and non-binding pairs AVIDa-hIL6 itself contains, and how many complexes the paratope and epitope datasets of the neural message passing (EPMP) paper have for training/validation and test. What do the AVIDa-hIL6 authors name as their own dataset's limitations?

Papers: PMC3965125 (SAbDab: the structural antibody database); 2306.03329 (AVIDa-hIL6: A Large-Scale VHH Dataset Produced from an Immunized Alpaca for Predicting Antigen-Antibody Interactions); 2106.00757 (Neural message passing for joint paratope-epitope prediction)
Sections: 2106.00757/s4, 2306.03329/s5.4, 2306.03329:tab1, PMC3965125:tab1

1. SAbDab held 1624 antibody-antigen complex structures with 3048 Fv regions
   Source: PMC3965125:tab1, p.3
   Quote: "Total contents 1624 3048"
2. AVIDa-hIL6 lists SAbDab with 5,737 samples
   Source: 2306.03329:tab1, p.3
   Quote: "SAbDab [17] 5,737 -"
3. AVIDa-hIL6 has 20,980 binders and 552,911 non-binders
   Also accepted: AVIDa-hIL6 has 573,891 antigen-VHH pairs
   Source: 2306.03329:tab1, p.3
   Quote: "AVIDa-hIL6 20,980 552,911"
4. EPMP paratope dataset 308 complexes for training and validation, 152 test
   Source: 2106.00757 s4 "Data", p.2
   Quote: "containing 308 complexes in the training and validation sets and 152 complexes in the test set"
5. EPMP epitope dataset 132 complexes for training and validation, 30 test
   Source: 2106.00757 s4 "Data", p.2
   Quote: "There are 132 complexes in the combined training/validation set, and 30 complexes in the test set"
6. AVIDa-hIL6 uses artificial mutations, which are simpler than natural mutations
   Source: 2306.03329 s5.4 "Limitations and Future Works", p.10
   Quote: "The first limitation is that AVIDa-hIL6 uses artificial mutations"
7. IL-6 is the only antigen in AVIDa-hIL6
   Source: 2306.03329 s5.4 "Limitations and Future Works", p.10
   Quote: "The second limitation is the lack of antigen diversity: specifically, AVIDa-hIL6 only has the IL-6 protein as an antigen"

Reference answer: At publication SAbDab held 1624 antibody-antigen complex structures with 3048 Fv regions (Table 1). AVIDa-hIL6's comparison (May 2023) lists SAbDab with 5,737 samples and no non-binders. AVIDa-hIL6 itself has 20,980 binding and 552,911 non-binding pairs, 573,891 antigen-VHH pairs in all. The EPMP paper's paratope dataset (from AbDb) has 308 complexes for training/validation and 152 for test; its epitope dataset (SAbDab and Docking Benchmark v5) has 132 and 30. The AVIDa-hIL6 authors name two limitations: it uses artificial mutations, which do not reproduce the complexity of natural ones, and it has a single antigen, IL-6, which narrows what a model trained on it can do.

### Y03 · limitations

Q: What limits the data available for training T cell receptor (TCR)-epitope specificity models, according to the review of TCR binding prediction? Give the sizes it quotes for VDJdb, how concentrated the epitopes are, and what it says about paired chains, negative examples and generalisation. How large was the Immune Epitope Database (IEDB) in its 2018 update, in experiments and source publications?

Papers: 2312.16594 (T cell receptor binding prediction: A machine learning revolution); PMC6324067 (The Immune Epitope Database (IEDB): 2018 update)
Sections: 2312.16594/s2, 2312.16594/s3, PMC6324067/s_u1

1. VDJdb has about 70,000 TCR sequences and about 1100 epitopes
   Source: 2312.16594 s3 "Limitations of available datasets.", p.3
   Quote: "with over ∼70,000 TCR sequences and ∼1100 different epitopes as of December 2023"
2. about 100 antigens account for 70 of TCR-antigen pairs
   Also accepted: 100 antigens account for 70% of pairs
   Source: 2312.16594 s3 "Limitations of available datasets.", p.3
   Quote: "with just ∼ 100 antigens accounting for 70% of TCR-antigen pairs"
3. bulk sequencing cannot detect paired alpha and beta chains; paired-chain data are scarce
   Source: 2312.16594 s3 "Limitations of available datasets.", p.3
   Quote: "it cannot detect paired α and β chain sequences"
4. lack of true negative pairs: artificial negatives are generated by shuffling or from unrelated experiments, which introduces bias
   Source: 2312.16594 s3 "Limitations of available datasets.", p.3
   Quote: "Due to the scarcity of true negative pairs in TCR–epitope databases, artificial negative instances must be generated"
5. models can memorize CDR3 sequences, giving over-optimistic performance
   Source: 2312.16594 s3 "Limitations of available datasets.", p.3
   Quote: "high-performance machine learning models have been observed to memorize in some cases CDR3 sequences, leading to over-optimistic performances"
6. the main challenge is generalizing to novel epitopes
   Source: 2312.16594 s2 "T cell receptor specificity prediction.", p.2
   Quote: "the pivotal challenge is to develop models that can generalize to novel epitopes"
7. IEDB contains more than 1.6 million experiments from 19 500 publications
   Source: PMC6324067 s_u1 "INTRODUCTION", p.1
   Quote: "contains >1.6 million experiments representing the adaptive immune response to epitopes"

Reference answer: The review notes that VDJdb holds over ~70,000 TCR sequences and ~1100 epitopes (Dec 2023), but the data are skewed: about 100 antigens account for 70% of TCR-antigen pairs, mostly viral and tied to a few common HLA alleles. Bulk sequencing cannot detect paired alpha and beta chains, and paired data are rare. True negatives are scarce, so negatives are made by shuffling positive pairs or by taking TCRs from unrelated experiments, both of which bias the data, and models can memorise CDR3 sequences, inflating performance. The central challenge is generalising to novel epitopes. The IEDB 2018 update reports more than 1.6 million curated experiments from 19,500 publications.

### Y04 · method comparison

Q: Sentence-BERT, RAG and HyDE each build on a pretrained model to make retrieval or similarity search practical. For each, what problem does it address, how does it work, and what main result does it report: SBERT's average Spearman correlation on the unsupervised STS tasks against averaged BERT embeddings, RAG's exact match on Natural Questions against DPR, and HyDE's nDCG@10 on TREC DL19 against Contriever?

Papers: 1908.10084 (Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks); 2005.11401 (Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks); 2212.10496 (Precise Zero-Shot Dense Retrieval without Relevance Labels)
Sections: 1908.10084/s_abstract, 1908.10084:tab1, 2005.11401/s_abstract, 2005.11401:tab1, 2212.10496/s_abstract, 2212.10496:tab:p4b0

1. BERT needs about 65 hours to find the most similar pair among 10,000 sentences; SBERT about 5 seconds
   Source: 1908.10084 s_abstract "Abstract", p.1
   Quote: "This reduces the effort for finding the most similar pair from 65 hours with BERT / RoBERTa to about 5 seconds with SBERT"
2. SBERT uses siamese and triplet networks to produce sentence embeddings compared with cosine similarity
   Source: 1908.10084 s_abstract "Abstract", p.1
   Quote: "use siamese and triplet network structures to derive semantically meaningful sentence embeddings that can be compared using cosine-similarity"
3. SBERT-NLI-large average Spearman 76.55 vs 54.81 for averaged BERT embeddings
   Also accepted: SBERT-NLI-base 74.89 vs 54.81 for averaged BERT embeddings | SRoBERTa-NLI-large 76.68 vs 54.81 for averaged BERT embeddings
   Source: 1908.10084:tab1, p.4
   Quote: "Avg. BERT embeddings 38.78 57.98 57.98 63.15 61.06 46.35 58.40 54.81"
4. RAG combines a pretrained seq2seq model (parametric memory) with a dense vector index of Wikipedia accessed by a neural retriever
   Source: 2005.11401 s_abstract "Abstract", p.1
   Quote: "the parametric memory is a pre-trained seq2seq model and the non-parametric memory is a dense vector index of Wikipedia, accessed with a pre-trained neural retriever"
5. RAG-Sequence 44.5 exact match on NQ vs DPR 41.5
   Also accepted: RAG-Token 44.1 exact match on NQ vs DPR 41.5
   Source: 2005.11401:tab1, p.6
   Quote: "RAG-Seq. 44.5 56.8/68.0 45.2 52.2"
6. HyDE has an instruction-following LM (InstructGPT) write a hypothetical document, which an unsupervised contrastive encoder (Contriever) embeds
   Source: 2212.10496 s_abstract "Abstract", p.1
   Quote: "HyDE first zero-shot instructs an instruction-following language model (e.g. InstructGPT) to generate a hypothetical document"
7. HyDE nDCG@10 61.3 on DL19 vs 44.5 for Contriever
   Source: 2212.10496:tab:p4b0, p.5
   Quote: "HyDE 41.8 61.3 88.0 38.2 57.9 84.4"

Reference answer: SBERT addresses the cost of BERT cross-encoding for similarity search: finding the most similar pair among 10,000 sentences takes about 65 hours with BERT and about 5 seconds with SBERT, which fine-tunes BERT in siamese and triplet networks to produce sentence embeddings compared by cosine similarity. On the unsupervised STS tasks SBERT-NLI-large averages a Spearman correlation of 76.55 (base 74.89) against 54.81 for averaged BERT embeddings. RAG makes knowledge-intensive generation updatable and grounded by combining a pretrained seq2seq generator (BART) with a dense vector index of Wikipedia accessed by a DPR retriever; RAG-Sequence reaches 44.5 exact match on Natural Questions (RAG-Token 44.1) against 41.5 for DPR. HyDE targets zero-shot dense retrieval without relevance labels: InstructGPT writes a hypothetical document for the query, and the unsupervised Contriever encoder embeds it to search real documents; on TREC DL19 it reaches nDCG@10 61.3 against 44.5 for Contriever.

### Y05 · numbers alignment

Q: WeatherBench and ClimODE both report 500 hPa geopotential (Z500) RMSE on WeatherBench's 5.625° ERA5 data. Give WeatherBench's 3-day and 5-day Z500 RMSE for its best machine-learning baseline and for the operational IFS, and ClimODE's Z500 RMSE at its longest lead times (72 and 144 hours) next to ClimaX's as ClimODE reports them. How many parameters does ClimODE have compared with ClimaX?

Papers: 2002.00469 (WeatherBench: A benchmark dataset for data-driven weather forecasting); 2404.10024 (ClimODE: Climate and Weather Forecasting with Physics-informed Neural ODEs)
Sections: 2002.00469:tab2, 2404.10024:tab1, 2404.10024:tab7

1. WeatherBench CNN (direct) Z500 RMSE 626 at 3 days and 757 at 5 days
   Source: 2002.00469:tab2, p.9
   Quote: "CNN (direct) 626 / 757"
2. operational IFS Z500 RMSE 154 at 3 days and 334 at 5 days
   Source: 2002.00469:tab2, p.9
   Quote: "Operational IFS 154 / 334"
3. ClimODE Z500 RMSE 478.7 at 72 hours vs ClimaX 687.0
   Source: 2404.10024:tab7, p.19
   Quote: "z 72 687.0 478.7 ±48.3"
4. ClimODE Z500 RMSE 783.6 at 144 hours vs ClimaX 801.9
   Source: 2404.10024:tab7, p.19
   Quote: "144 801.9 783.6 ±37.3"
5. ClimODE has 2.8M parameters vs 107M for ClimaX
   Also accepted: ClimODE 2.8 million parameters, ClimaX 107 million
   Source: 2404.10024:tab1, p.3
   Quote: "ClimODE ✓ ✓ ✓ ✓ 2.8 this work"

Reference answer: In WeatherBench (Table 2, 5.625°) the best machine-learning baseline, the direct CNN, has a Z500 RMSE of 626 m²/s² at 3 days and 757 at 5 days, while the operational IFS has 154 and 334. ClimODE, which uses WeatherBench's 5.625° 6-hourly ERA5 data, reports a Z500 RMSE of 478.7 at 72 hours against 687.0 for ClimaX, and 783.6 at 144 hours against 801.9 (Table 7). Lead times do not match exactly: WeatherBench's 5 days is 120 hours. ClimODE has 2.8M parameters against 107M for ClimaX (Table 1).

### Y06 · numbers alignment

Q: How much compute do GenCast, NeuralGCM-0.7° and AIFS report: for each, how long training took and on what hardware, and how long one forecast takes to run (GenCast's 15-day forecast, NeuralGCM-0.7°'s and AIFS's 10-day forecast)? What training resources does WeatherBench 2's model table give for NeuralGCM 0.7°, and does it list GenCast or AIFS?

Papers: 2312.15796 (GenCast: Diffusion-based ensemble forecasting for medium-range weather); 2311.07222 (Neural General Circulation Models for Weather and Climate); 2406.01465 (AIFS -- ECMWF's data-driven forecasting system); 2308.15560 (WeatherBench 2: A benchmark for the next generation of data-driven global weather models)
Sections: 2308.15560:tab1, 2311.07222:tabG6, 2312.15796/s2, 2312.15796/sD.4.1, 2406.01465/s3

1. GenCast trained 3.5 days at 1° plus 1.5 days at 0.25° on 32 TPUv5
   Also accepted: GenCast trained about 5 days on 32 TPUv5
   Source: 2312.15796 sD.4.1 "Resolution training schedule", p.26
   Quote: "This training stage takes a little over 3.5 days using 32 TPUv5 instances"
2. a 15-day GenCast forecast takes about 8 minutes on a Cloud TPUv5
   Source: 2312.15796 s2 "GenCast", p.3
   Quote: "Generating a single 15-day GenCast forecast takes about 8 minutes on a Cloud TPUv5 device"
3. NeuralGCM-0.7° trained 3 weeks on 256 TPU v4
   Source: 2311.07222:tabG6, p.46
   Quote: "Training time 1 day 1 week 3 weeks 10 days Device 16 TPU v4 16 TPU v4 256 TPU v4 128 TPU v5e"
4. NeuralGCM-0.7° 10-day forecast takes 119 s on one TPU v4 core
   Source: 2311.07222:tabG6, p.46
   Quote: "Inference time on one TPU v4 core (10 day forecast) 2.5s 12.6s 119s 12.4s"
5. WeatherBench 2 lists NeuralGCM 0.7° as 3 weeks on 256 TPU v5
   Source: 2308.15560:tab1, p.5
   Quote: "NeuralGCM 0.7° Forecast ERA5 0.7° 32 ERA5 (1979-2017) 3 weeks; 256 TPU v5"
6. AIFS training takes about one week on 64 A100 GPUs
   Source: 2406.01465 s3 "Training", p.4
   Quote: "takes about one week, with 64 GPUs in total"
7. AIFS 10-day forecast takes about 2 minutes 30 seconds on a single A100
   Also accepted: AIFS 10-day forecast takes 2.5 minutes on one A100
   Source: 2406.01465 s3 "Training", p.4
   Quote: "Running a 10 day forecast takes approximately 2 minutes 30 seconds on"
8. GenCast and AIFS are not in the WeatherBench 2 table  **[CHECK BY HAND]**
   Source: 2308.15560:tab1, p.5
   Quote: "Keisler (2022) Forecast ERA5 1° 13 ERA5 (35 years, see text) 5.5 days; one A100 GPU"

Reference answer: GenCast's first training stage (at 1°) takes a little over 3.5 days on 32 TPUv5 instances, and fine-tuning at 0.25° just under 1.5 days more on 32 TPUv5; one 15-day forecast takes about 8 minutes on a Cloud TPUv5 device. NeuralGCM's Table G6 gives 3 weeks on 256 TPU v4 for NeuralGCM-0.7° and 10 days on 128 TPU v5e for NeuralGCM-ENS (1.4°); a 10-day NeuralGCM-0.7° forecast takes 119 s on one TPU v4 core. AIFS trains in about one week on 64 A100 GPUs (four 40GB A100s per model instance) and runs a 10-day forecast in about 2 min 30 s on one A100. WeatherBench 2's Table 1 lists NeuralGCM 0.7° as 3 weeks on 256 TPU v5 (v5 rather than the v4 in NeuralGCM's own table) and NeuralGCM ENS as 10 days on 128 TPU v5; it does not list GenCast or AIFS, which appeared after it.

### Y07 · cross section synthesis

Q: How does WeatherBench 2 evaluate forecasts, compared with the original WeatherBench? Cover the evaluation period and initialisation times, the resolution at which scores are computed, the deterministic and probabilistic headline metrics and how precipitation is scored, how grid points below ground are handled, and the caveats the authors give about using ERA5 as ground truth.

Papers: 2308.15560 (WeatherBench 2: A benchmark for the next generation of data-driven global weather models); 2002.00469 (WeatherBench: A benchmark dataset for data-driven weather forecasting)
Sections: 2002.00469/s4, 2308.15560/s4.1, 2308.15560/s4.2, 2308.15560/s4.2.1, 2308.15560/s6.1, 2308.15560:tab3

1. the original WeatherBench evaluates the years 2017 and 2018
   Source: 2002.00469 s4 "Evaluation", p.7
   Quote: "Evaluation is done for the years 2017 and 2018"
2. WeatherBench 2 evaluates 2020, all 00 and 12 UTC initialisations
   Source: 2308.15560 s4.1 "Evaluation time period and initialization times", p.9
   Quote: "Evaluation is done on all 00 and 12 UTC initialization times for 2020"
3. forecasts and ground truth are conservatively regridded to 1.5° before scoring
   Source: 2308.15560 s4.2 "Evaluation resolution and area", p.9
   Quote: "all forecasts and ground truths are first-order conservatively regridded to $1.5^{\circ}$ resolution"
4. headline scores use RMSE as the deterministic and CRPS as the probabilistic metric
   Source: 2308.15560:tab3, p.14
   Quote: "500hPa Geopotential Z500 RMSE CRPS"
5. 24-hour precipitation is scored deterministically with SEEPS
   Source: 2308.15560:tab3, p.14
   Quote: "24h precipitation TP24hr SEEPS CRPS"
6. below-ground grid points are excluded by weighting with the climatological fraction of above-ground points
   Source: 2308.15560 s4.2.1 "Below-ground grid points", p.10
   Quote: "we exclude below ground grid points from the computation of all metrics"
7. ERA5 is a model simulation rather than observations; precipitation is not assimilated, so its evaluation is a placeholder
   Source: 2308.15560 s6.1 "ERA5 as ground truth", p.27
   Quote: "The precipitation evaluation using ERA5 shown here should really be seen as a placeholder for more accurate precipitation data"

Reference answer: The original WeatherBench evaluated the years 2017 and 2018 (with baselines at 5.625°). WeatherBench 2 uses 2020, with all 00 and 12 UTC initialisations, and first regrids all forecasts and ground truths conservatively to 1.5°, the WMO/ECMWF standard. Its headline scores use RMSE as the deterministic metric and CRPS as the probabilistic one for Z500, T850, Q700, wind, T2M, WS10 and MSLP; 24-hour precipitation is scored with SEEPS (and CRPS). Grid points below ground are excluded by weighting with the climatological fraction of above-ground points. ERA5 is a model simulation kept close to observations, not observations; precipitation is not assimilated, so the ERA5 precipitation evaluation is only a placeholder, and station observations would add their own problems.

### Y08 · limitations

Q: Three papers examine errors in metagenomic and marker-gene measurements: contaminants, systematic bias, and classifier disagreement. For each, what is the source of error, what pattern or model do the authors describe, what numbers or findings show its size, and what do they propose to reduce it?

Papers: PMC6298009 (Simple statistical identification and removal of contaminant sequences in marker-gene and metagenomics data); PMC6739870 (Consistent and correctable bias in metagenomic sequencing experiments); PMC5609029 (Comprehensive benchmarking and ensemble approaches for metagenomic classifiers)
Sections: PMC5609029/s_abstract, PMC6298009/s_abstract, PMC6739870/s_abstract, PMC6739870/s_u3

1. contaminants appear at higher frequencies in low-concentration samples and are often found in negative controls
   Source: PMC6298009 s_abstract "Abstract", p.1
   Quote: "contaminants appear at higher frequencies in low-concentration samples and are often found in negative controls"
2. decontam found little evidence for an indigenous placenta microbiome
   Source: PMC6298009 s_abstract "Abstract", p.1
   Quote: "little evidence existed for an indigenous placenta microbiome"
3. bias makes abundances from different protocols incomparable
   Source: PMC6739870 s_abstract "Abstract", p.1
   Quote: "This experimental bias makes the taxon or gene abundances measured by different protocols quantitatively incomparable"
4. bias acts multiplicatively across workflow steps
   Source: PMC6739870 s_u3 "A mathematical model of MGS bias", p.2
   Quote: "Many bias mechanisms are thought to act multiplicatively on the taxon abundances"
5. bias can be measured and corrected with calibration controls (mock communities)
   Source: PMC6739870 s_abstract "Abstract", p.1
   Quote: "to measure and correct bias given suitable calibration controls"
6. 11 classifiers on 846 species: species counts differ by over three orders of magnitude
   Source: PMC5609029 s_abstract "Abstract", p.1
   Quote: "the number of species identified by the 11 tools can differ by over three orders of magnitude on the same datasets"
7. abundance filtering, ensembles, tool intersection and pairing tools with different strategies reduce false positives
   Source: PMC5609029 s_abstract "Abstract", p.1
   Quote: "Various strategies can ameliorate taxonomic misclassification, including abundance filtering, ensemble approaches, and tool intersection"

Reference answer: decontam targets contaminant DNA, for example from reagents: contaminants appear at higher frequencies in low-concentration samples and are often found in negative controls, and its classifier uses these patterns; applied to published data it supported the conclusion that there is little evidence for an indigenous placenta microbiome. McLaren et al. treat bias, the different efficiencies with which taxa are measured, which makes abundances from different protocols incomparable; they model it as multiplicative, multiplying across workflow steps, validate this on mock communities, and show it can be measured and corrected with calibration controls. McIntyre et al. benchmark 11 classifiers on controls covering 846 species and find the number of species called can differ by over three orders of magnitude; abundance filtering, ensembles, tool intersection and pairing tools with different strategies (k-mer, alignment, marker) reduce false positives, though not completely.

### Y09 · cross paper synthesis

Q: The cow rumen study assembled 913 microbial genomes. From how much data and how many animals, by which two approaches, how many genomes did each give and with what quality cut-offs? How do those cut-offs compare with the high- and medium-quality thresholds for metagenome-assembled genomes in the review of MAG tools? What did adding the genomes do for read classification, and what share of their carbohydrate-active proteins were new?

Papers: PMC5830445 (Assembly of 913 microbial genomes from metagenomic sequencing of the cow rumen); 2109.00809 (A review of computational tools for generating metagenome-assembled genomes from metagenomic sequencing data)
Sections: 2109.00809/s2.4, PMC5830445/s_abstract, PMC5830445/s_u1

1. 913 genomes from over 800 Gb of sequence from 43 Scottish cattle
   Source: PMC5830445 s_abstract "Abstract", p.1
   Quote: "913 draft bacterial and archaeal genomes assembled from over 800 Gb of rumen metagenomic sequence data derived from 43 Scottish cattle"
2. metagenomic binning gave 850 MAGs with completeness at least 80 and contamination at most 10
   Source: PMC5830445 s_u1 "Results", p.2
   Quote: "Our analyses resulted in 850 MAGs"
3. Hi-C proximity-guided assembly of one sample gave 63 more genomes
   Source: PMC5830445 s_u1 "Results", p.2
   Quote: "Our Hi-C analysis resulted in a further 63 draft genomes with completeness ≥80% and contamination ≤10%"
4. high-quality: completeness 90, contamination 5
   Also accepted: high quality: completeness 90, contamination 5
   Source: 2109.00809 s2.4 "Decision making of MAGs", p.8
   Quote: "high-quality (completeness >90% and contamination <5%)"
5. medium-quality: completeness 50, contamination 10
   Also accepted: medium quality: completeness 50, contamination 10
   Source: 2109.00809 s2.4 "Decision making of MAGs", p.8
   Quote: "medium-quality (completeness >50%, contamination <10% and completeness – (5 × contamination) >50)"
6. read classification improved sevenfold on their own data and fivefold on other rumen datasets
   Source: PMC5830445 s_abstract "Abstract", p.1
   Quote: "improves metagenomic read classification by sevenfold against our own data, and by fivefold against other publicly available rumen datasets"
7. 69,000 carbohydrate proteins, over 90 without a good match
   Also accepted: 69,000 carbohydrate-metabolism proteins, over 90 without a good match
   Source: PMC5830445 s_abstract "Abstract", p.1
   Quote: "The draft genomes contain over 69,000 proteins predicted to be involved in carbohydrate metabolism, over 90% of which do not have a good match in public databases"

Reference answer: The 913 draft genomes come from over 800 Gb of rumen metagenomic sequence from 43 Scottish cattle. Metagenomic binning of 42 samples gave 850 MAGs with estimated completeness ≥80% and contamination ≤10%; Hi-C proximity-guided assembly (ProxiMeta) of a 43rd sample gave 63 more with the same cut-offs, where MetaBAT2 binning of the same assembly gave 76. The MAG review calls bins high quality at completeness >90% and contamination <5%, and medium quality at completeness >50%, contamination <10% and completeness minus 5×contamination >50, so the rumen cut-offs sit between the two. Adding the genomes improved read classification sevenfold on the study's own data and fivefold on other rumen datasets; over 90% of their more than 69,000 carbohydrate-metabolism proteins had no good match in public databases.

### Y10 · claim vs test

Q: A 2015 review of precipitation extremes under climate change described a robust thermodynamic contribution and named open questions. What rate does it give for that thermodynamic (Clausius-Clapeyron) scaling, where does it say the response is uncertain, and which open challenge does it name? Then summarise what three later studies found: on the vertical velocities in extratropical extremes, on how mesoscale convective system precipitation changes in convective cores and stratiform regions (give the percentages), and on how convective extremes depend on near-surface relative humidity.

Papers: 1503.07557 (Precipitation extremes under climate change); 1910.05644 (Response of Vertical Velocities in Extratropical Precipitation Extremes to Climate Change); 2406.10410 (Changes in mesoscale convective system precipitation structures in response to a warming climate); 2412.16306 (Dependence of convective precipitation extremes on near-surface relative humidity)
Sections: 1503.07557/s3, 1503.07557/s_abstract, 1910.05644/s8, 2406.10410/s_abstract, 2412.16306/s7

1. Clausius-Clapeyron scaling of 6-7 per K
   Source: 1503.07557 s3 "Theory", p.3
   Quote: "This scaling is often referred to as Clausius-Clapeyron scaling and gives a sensitivity of $6 - 7\% \mathrm{K}^{-1}$ for typical surface temperatures"
2. sensitivity is uncertain where convection is important and may be higher in the tropics
   Source: 1503.07557 s_abstract "Abstract", p.1
   Quote: "the sensitivity of precipitation extremes to warming remains uncertain when convection is important, and it may be higher in the tropics than the extratropics"
3. open challenge: the influence of mesoscale convective organization
   Source: 1503.07557 s_abstract "Abstract", p.1
   Quote: "Outstanding research challenges include the influence of mesoscale convective organization"
4. upward motion in extratropical extremes strengthens; increased latent heating is partly offset by increased dry static stability
   Source: 1910.05644 s8 "Conclusions", p.12
   Quote: "strengthening of upward motion by increased diabatic heating is partly offset by increased dry static stability"
5. in the moist decomposition, lower moist static stability and deeper upward motion strengthen the vertical velocities
   Source: 1910.05644 s8 "Conclusions", p.12
   Quote: "the strengthening of upwards velocities associated with extratropical precipitation extremes is related to decreases in moist static stability and increases in the depth of the upward motion"
6. MCS convective cores grow 24 in size, 37 in mean rate and 42 in maximum rate
   Source: 2406.10410 s_abstract "Abstract", p.2
   Quote: "with its size, mean precipitation rate and mean maximum precipitation rate increasing significantly by 24%, 37% and 42%, respectively"
7. MCS stratiform regions barely change in size but mean and maximum rates rise 15 and 29
   Source: 2406.10410 s_abstract "Abstract", p.2
   Quote: "the stratiform region demonstrates minimal change in size, but increases in mean precipitation rate and mean maximum precipitation rate by 15% and 29%"
8. convective extremes drop 1.1 for every 1 fractional decrease in near-surface relative humidity
   Source: 2412.16306 s7 "Conclusions", p.25
   Quote: "instantaneous precipitation extremes fractionally decrease by 1.1% for every 1% fractional decrease in near-surface RH"

Reference answer: The review gives Clausius-Clapeyron scaling of the thermodynamic contribution as about 6-7% per K for typical surface temperatures; it says the sensitivity remains uncertain where convection is important and may be higher in the tropics than the extratropics, and names the influence of mesoscale convective organization (and the dependence on duration) among open challenges. The vertical-velocity study finds upward motion in extratropical extremes strengthens with warming; in a dry decomposition the effect of more latent heating is partly offset by higher dry static stability, and in a moist decomposition the strengthening comes from lower moist static stability and deeper upward motion. The MCS study finds that convective cores grow 24% in size with mean and maximum rates up 37% and 42%, while stratiform regions barely change in size but their mean and maximum rates rise 15% and 29%. The relative-humidity study finds instantaneous convective extremes fall 1.1% for every 1% fractional decrease in near-surface RH, so a 2.5% (dry surface) to 4% (moist surface) drop in RH can offset 1 K of warming.

### Y11 · limitations

Q: Machine-learning replacements for physics in climate models are trained on one climate and used in another. What did the random-forest convection parameterization show about training on the control climate, on both climates and on the warm climate only, and what does it guarantee physically? For ClimART, how large is the dataset, which out-of-distribution test sets does it provide, how badly do MLP and GraphNet emulators degrade in future conditions, and what limitations do the authors state?

Papers: 1806.11037 (Using machine learning to parameterize moist convection: potential for modeling of climate, climate change and extreme events); 2111.14671 (ClimART: A Benchmark Dataset for Emulating Atmospheric Radiative Transfer in Weather and Climate Models)
Sections: 1806.11037/s_abstract, 2111.14671/s4.3.1, 2111.14671/s4.5, 2111.14671/s5.4, 2111.14671/s_abstract

1. trained only on the control climate, the random forest does not capture climate change
   Source: 1806.11037 s_abstract "Abstract", p.2
   Quote: "Climate change between a control climate and a warm climate is not captured if the ML parameterization is only trained on the control climate"
2. training on samples from both climates captures climate change
   Source: 1806.11037 s_abstract "Abstract", p.2
   Quote: "but it is captured if the training includes samples from both climates"
3. training on the warm climate only also works, because its extratropics provide samples for the control tropics
   Source: 1806.11037 s_abstract "Abstract", p.2
   Quote: "this is because the extratropics of the warm climate provides training samples for the tropics of the control climate"
4. the random forest automatically conserves energy and keeps surface precipitation non-negative
   Source: 1806.11037 s_abstract "Abstract", p.2
   Quote: "it automatically ensures conservation of energy and non-negativity of surface precipitation"
5. ClimART has more than 10 million samples from present, pre-industrial and future climates
   Source: 2111.14671 s_abstract "Abstract", p.1
   Quote: "we build a large dataset, ClimART, with more than 10 million samples from present, pre-industrial, and future climate conditions"
6. out-of-distribution sets: Mount Pinatubo 1991, pre-industrial 1850-52 and future 2097-99
   Source: 2111.14671 s4.3.1 "Out-of-distribution (OOD) test sets", p.5
   Quote: "ClimART provides historic data from the years 1850-52 and future data from the years 2097-99"
7. in future conditions MLP RMSE rises above 100 while GraphNet stays around 30
   Source: 2111.14671 s5.4 "OOD generalization", p.9
   Quote: "the MLP’s RMSE for future conditions is above 100 while the GraphNet’s stays at around 30"
8. targets exclude all-sky radiation (clouds)
   Source: 2111.14671 s4.5 "Limitations", p.6
   Quote: "our targets do not include radiation output under all-sky conditions"

Reference answer: The random-forest convection scheme, trained on output of a conventional scheme in an idealised GCM, does not capture the climate change between control and warm climates when trained only on the control climate, but does when training includes samples from both; trained on the warm climate alone it also works, because the warm climate's extratropics supply samples resembling the control climate's tropics. Being a random forest, it automatically conserves energy and keeps surface precipitation non-negative. ClimART has more than 10 million samples from present, pre-industrial and future conditions (CanESM5), with out-of-distribution test sets for the 1991 Mount Pinatubo eruption, pre-industrial 1850-52 and future 2097-99. All emulators degrade, most in future conditions: MLP and GraphNet both have RMSE below 1 W/m² on present-day data, but the MLP exceeds 100 in the future while GraphNet stays around 30. Stated limitations: targets exclude all-sky (cloudy) radiation, and different climate models' interfaces would require retraining.

### Y12 · cross section synthesis

Q: The review of ocean-atmosphere interaction during north Indian Ocean cyclones argues that the ocean matters for cyclone prediction. What SSTs favour cyclone genesis there, how much do cyclones cool the sea surface in the pre-monsoon and post-monsoon seasons and why does this differ between the Bay of Bengal and the Arabian Sea, how does translation speed matter, and how much does air-sea coupling improve intensity prediction? How does GenCast treat sea surface temperature, how much value do its cyclone forecasts add over ECMWF's ENS, and does it report results for north Indian Ocean cyclones?

Papers: 2012.04384 (A review of the ocean-atmosphere interactions during tropical cyclones in the north Indian Ocean); 2312.15796 (GenCast: Diffusion-based ensemble forecasting for medium-range weather)
Sections: 2012.04384/s3.4, 2012.04384/s4.2, 2012.04384/s_abstract, 2312.15796/s7.2, 2312.15796/sG.1, 2312.15796:tab:p20b2

1. SSTs of 28-29°C and above favour cyclone genesis in the Arabian Sea and Bay of Bengal
   Source: 2012.04384 s_abstract "Abstract", p.2
   Quote: "High sea surface temperatures (SSTs) of magnitude 28-29°C and above provide favorable conditions for the genesis and evolution of cyclones"
2. cyclone-induced SST cooling averages 2-3°C pre-monsoon and 0.5-1°C post-monsoon
   Source: 2012.04384 s_abstract "Abstract", p.2
   Quote: "The average cyclone-induced SST cooling is $2-3^{\circ}\mathrm{C}$ during the pre-monsoon season and $0.5-1^{\circ}\mathrm{C}$ during the post-monsoon season"
3. the seasonal difference comes from haline stratification in the Bay of Bengal, and from wind power input and thermal stratification in the Arabian Sea
   Source: 2012.04384 s_abstract "Abstract", p.2
   Quote: "in the Bay of Bengal is due to the difference in the ocean haline stratification, whereas, in the Arabian Sea it is due to the difference in cyclone wind power input and ocean thermal stratificati"
4. slow-moving cyclones need more upper ocean heat content to intensify than fast-moving ones
   Source: 2012.04384 s4.2 "Effect of cyclone translation speed on its intensification", p.30
   Quote: "slowmoving cyclones require more upper ocean heat content to intensify to a category 5 cyclone as compared to the fast-moving cyclones"
5. air-sea coupling improved cyclone intensity prediction by 29-47
   Source: 2012.04384 s3.4 "Importance of using ocean-atmosphere coupled models for the prediction of cyclones", p.21
   Quote: "an improvement in the intensity prediction of the cyclone by 29-47% is observed when the air-sea coupling was incorporated into the model"
6. GenCast takes sea surface temperature as an input and predicts it, with no ocean model
   Source: 2312.15796:tab:p20b2, p.21
   Quote: "Single Sea Surface Temperature sst 34 Input/Predicted"
7. GenCast gives 11, 38 and 106 higher relative economic value than ENS at 1, 3 and 5 days
   Source: 2312.15796 s7.2 "Tropical cyclones", p.9
   Quote: "relying on GenCast instead of ENS for a cost/loss ratio of 0.01 yields $11\%$, $38\%$, $106\%$ higher relative economic values at 1 day, 3 days and 5 days lead time"
8. GenCast reports no north Indian Ocean cyclone results  **[CHECK BY HAND]**
   Source: 2312.15796 sG.1 "Tropical cyclone tracks", p.70
   Quote: "the deadliest, the costliest, the strongest globally, and the strongest in the Atlantic basin"

Reference answer: The review says SSTs of 28-29°C and above favour genesis in the Arabian Sea and Bay of Bengal. Cyclones cool the surface by 2-3°C on average in the pre-monsoon season and 0.5-1°C in the post-monsoon season; in the Bay of Bengal the difference comes from haline stratification, in the Arabian Sea from cyclone wind power input and thermal stratification. Slow-moving cyclones need more upper ocean heat content to intensify, because they feel the ocean's negative feedback longer. Coupling the ocean improved modelled intensity prediction by 29-47% (and realistic SSTs halved intensity bias in another study). GenCast has no ocean model: SST is one of its input and predicted surface variables. Its ensemble cyclone forecasts give 11%, 38% and 106% higher relative economic value than ENS at 1, 3 and 5 days for a cost/loss ratio of 0.01. It reports no results specific to the north Indian Ocean; its case studies are the deadliest, costliest and strongest cyclones of 2019 globally (e.g. Idai, Halong) and the strongest Atlantic one (Dorian), plus Hagibis.

### Y13 · method comparison

Q: Two papers look for better anti-tumour CD8 T cells: one identifies tumour-reactive tumour-infiltrating CD8 T cells by surface markers, the other reprograms cytotoxic T cells and CAR T cells with microbial short-chain fatty acids. For each, what marks or drives the cells, how do they behave, and what is the evidence in patients or models? How does the CD8 T cell review classify tumours by their CD8 T cell infiltration?

Papers: PMC6045647 (Co-expression of CD39 and CD103 identifies tumor-reactive CD8 T cells in human solid tumors); PMC8249424 (Microbial short-chain fatty acids modulate CD8+ T cell responses and improve adoptive immunotherapy for cancer); PMC7853123 (Cytotoxic CD8+ T cells in cancer and cancer immunotherapy)
Sections: PMC6045647/s_abstract, PMC7853123/s_u16, PMC8249424/s_abstract

1. CD103+CD39+ CD8 TILs are enriched for tumour-reactive cells in primary and metastatic tumours
   Source: PMC6045647 s_abstract "Abstract", p.1
   Quote: "tumorinfiltrating CD8 T cells (CD8 TIL) are enriched for tumor-reactive cells both in primary and metastatic tumors"
2. found across six malignancies with an exhausted tissue-resident memory phenotype
   Source: PMC6045647 s_abstract "Abstract", p.1
   Quote: "This CD8 TIL subset is found across six different malignancies and displays an exhausted tissue-resident memory phenotype"
3. they kill autologous tumour cells in an MHC class I-dependent manner
   Source: PMC6045647 s_abstract "Abstract", p.1
   Quote: "CD8 TILs also efficiently kill autologous tumor cells in a MHC-class I-dependent manner"
4. higher CD103+CD39+ CD8 TIL frequency is linked to better overall survival in head and neck cancer
   Source: PMC6045647 s_abstract "Abstract", p.1
   Quote: "CD8 TILs in patients with head and neck cancer are associated with better overall survival"
5. pentanoate and butyrate increase mTOR function and inhibit class I histone deacetylases
   Source: PMC8249424 s_abstract "Abstract", p.1
   Quote: "increases the function of mTOR as a central cellular metabolic sensor, and inhibits class I histone deacetylase activity"
6. pentanoate and butyrate raise CD25, IFN-γ and TNF-α production
   Source: PMC8249424 s_abstract "Abstract", p.1
   Quote: "This reprogramming results in elevated production of effector molecules such as CD25, IFN-γ and TNF-α"
7. they enhance ROR1-targeting CAR T cells in murine melanoma and pancreatic cancer models
   Source: PMC8249424 s_abstract "Abstract", p.1
   Quote: "significantly enhances the anti-tumor activity of antigen-specific CTLs and ROR1-targeting CAR T cells in syngeneic murine melanoma and pancreatic cancer models"
8. tumours are hot, cold, altered-immunosuppressed or altered-excluded by CD8 T cell infiltration
   Source: PMC7853123 s_u16 "CD8+ T-cell distribution within tumours", p.5
   Quote: "tumours can be classified as hot, cold, altered–immunosuppressed or altered–excluded tumours based on the degree of tumour CD8"

Reference answer: CD103+CD39+ tumour-infiltrating CD8 T cells are enriched for tumour-reactive cells in primary and metastatic tumours, occur across six malignancies with an exhausted tissue-resident memory phenotype, carry a distinct TCR repertoire of clones expanded in the tumour but rare in blood, and kill autologous tumour cells in an MHC class I-dependent way; higher frequencies are associated with better overall survival in head and neck cancer. The SCFAs pentanoate and butyrate increase mTOR function and inhibit class I HDACs in CTLs and CAR T cells, raising CD25, IFN-γ and TNF-α, and enhance antigen-specific CTLs and ROR1-targeting CAR T cells in murine melanoma and pancreatic cancer models. The review classifies tumours as hot (highly infiltrated by non-exhausted CD8 T cells), cold (no infiltration), altered-immunosuppressed (sparse, peripheral CD8 T cells with suppressive cells) and altered-excluded (CD8 T cells absent, dense stroma and hypoxia).

### Y14 · method comparison

Q: Shallow shotgun sequencing and MetaPhlAn 4 each try to make metagenomic profiling cover more of a community. For shallow shotgun sequencing: at what depth and cost, how close does it come to ultradeep sequencing, which kind of search tool worked best, and what are its limitations? For MetaPhlAn 4: how large is its genome collection and marker set, how many species-level bins lack a species name, and how many more reads does it explain?

Papers: PMC6234283 (Evaluating the Information Content of Shallow Shotgun Metagenomics); PMC10635831 (Extending and improving metagenomic taxonomic profiling with uncharacterized species using MetaPhlAn 4)
Sections: PMC10635831/s_abstract, PMC6234283/s_abstract, PMC6234283/s_u2

1. shallow shotgun with as few as 0.5 million sequences per sample at about the cost of 16S
   Source: PMC6234283 s_abstract "Abstract", p.1
   Quote: "shallow shotgun sequencing with as low as 0.5 million sequences per sample as an alternative to 16S sequencing"
2. shallow sequencing recovers 97 to 99 of the species and KO profiles of ultradeep sequencing (2.5 billion reads)
   Source: PMC6234283 s_u2 "DISCUSSION", p.8
   Quote: "shallow sequencing recovers 97% to 99% of the correlated species and KEGG (16) Orthology group (KO) profiles found by ultradeep sequencing"
3. gapped alignment tools had higher precision and recall than k-mer-based mapping
   Source: PMC6234283 s_u2 "DISCUSSION", p.8
   Quote: "tools using gapped alignment obtained higher precision and recall than tools using k-mer-based mapping"
4. no de novo assembly, so it relies on reference genome databases
   Source: PMC6234283 s_u2 "DISCUSSION", p.8
   Quote: "Shallow shotgun sequencing does not allow de novo assembly of genes and genomes and, thus, relies on whole-genome reference databases"
5. MetaPhlAn 4 uses 1.01 M reference and metagenome-assembled genomes to define markers for 26,970 species-level genome bins
   Source: PMC10635831 s_abstract "Abstract", p.1
   Quote: "From a curated collection of 1.01 M prokaryotic reference and metagenome-assembled genomes, we define unique marker genes for 26,970 species-level genome bins"
6. 4,992 species-level bins are unidentified at species level
   Source: PMC10635831 s_abstract "Abstract", p.1
   Quote: "4,992 of them taxonomically unidentified at the species level"
7. MetaPhlAn 4 explains about 20 more reads in human gut and over 40 more in the rumen
   Source: PMC10635831 s_abstract "Abstract", p.1
   Quote: "MetaPhlAn 4 explains ~20% more reads in most international human gut microbiomes and >40% in less-characterized environments such as the rumen microbiome"

Reference answer: Shallow shotgun sequencing uses as few as 0.5 million sequences per sample at roughly the per-sample cost of 16S, and recovers 97-99% of the correlated species and KO profiles of ultradeep sequencing (2.5 billion reads per sample), with more accurate species-level profiles than 16S. Gapped-alignment tools had higher precision and recall than k-mer mapping. Limitations: blood or biopsy samples with much host DNA and low biomass, and no de novo assembly, so it relies on whole-genome reference databases; 16S stays useful for novel environments. MetaPhlAn 4 builds unique markers for 26,970 species-level genome bins from 1.01 M reference and metagenome-assembled genomes, 4,992 of them without a species-level name, and explains ~20% more reads in most human gut microbiomes and >40% more in the rumen.

### Y15 · claim vs test

Q: Macrophages are often described as classically activated (M1) or alternatively activated (M2). How does the macrophage cytokine review frame this, where do the M1/M2 names come from, and what did the comparison of in vivo LPS-stimulated macrophage signatures with in vitro classically and alternatively activated macrophages find (gene overlaps, genes unique to each in vitro state, and the activation conditions used)? What macrophage populations did single-cell sequencing of the human liver find, and with which markers?

Papers: PMC4188125 (Macrophage cytokines: involvement in immunity and infectious diseases); PMC6543837 (Macrophage Polarization: Different Gene Signatures in M1(LPS+) vs. Classically and M2(LPS-) vs. Alternatively Activated Macrophages); PMC6197289 (Single cell RNA sequencing of human liver reveals distinct intrahepatic macrophage populations)
Sections: PMC4188125/s_abstract, PMC6197289/s_u1, PMC6543837/s_abstract, PMC6543837/s_u2, PMC6543837:tab1

1. cytokines bias macrophages along a spectrum from inflammation-promoting classically activated to anti-inflammatory alternatively activated
   Source: PMC4188125 s_abstract "Abstract", p.1
   Quote: "cytokines bias the fate of macrophages into a spectrum of inflammation-promoting “classically activated,” to anti-inflammatory or “alternatively activated” macrophages"
2. M1 and M2 come from mouse strains favouring Th1 or Th2 responses, whose macrophages induce iNOS or arginase
   Source: PMC6543837 s_abstract "Abstract", p.1
   Quote: "Their macrophages preferentially induce iNOS or arginase and have been called M1 and M2, respectively"
3. of the in vivo M1 (LPS+) genes, 117 were also up in classically activated but 28 in alternatively activated macrophages
   Source: PMC6543837 s_u2 "ANALYSIS CRITERIA OF IN VIVO AND IN VITRO SIGNATURES AND OVERVIEW", p.3
   Quote: "117 were also upregulated in in vitro classically activated (LPS+IFN-γ) Mϕ, but 28 were also upregulated in in vitro alternatively activated (IL-4) Mϕ"
4. 460 genes were private to classically activated and 349 to alternatively activated macrophages
   Source: PMC6543837 s_u2 "ANALYSIS CRITERIA OF IN VIVO AND IN VITRO SIGNATURES AND OVERVIEW", p.3
   Quote: "460 genes were private to in vitro classically activated (LPS+IFN-γ) Mϕ and 349 genes were private to in vitro alternatively activated (IL-4) Mϕ"
5. M1 (LPS+) is not equivalent to classically activated, nor M2 to alternatively activated; valid in vivo markers remain to be found
   Source: PMC6543837 s_abstract "Abstract", p.1
   Quote: "Thus, M1(=LPS+) macrophages are not equivalent to classically activated, and M2(=LPS–) macrophages are not equivalent to alternatively activated macrophages"
6. in vitro classical activation used LPS 100 ng/mL plus IFN-γ 20 ng/mL for 24 h; the in vivo signature used LPS 2 ng/mL for 4 h
   Source: PMC6543837:tab1, p.4
   Quote: "LPS (100 ng/mL) +IFN-γ (20 ng/mL), 24 h for Classically activated"
7. two CD68+ macrophage populations: inflammatory (LYZ, CSTA, CD74) and non-inflammatory (MARCO, CD5L, VSIG4, CD163)
   Source: PMC6197289 s_u1 "Results", p.2
   Quote: "MARCO (MAcrophage Receptor with COllagenous structure) is only expressed in non-inflammatory"

Reference answer: The cytokine review describes cytokines biasing macrophages along a spectrum from inflammation-promoting classically activated to anti-inflammatory alternatively activated cells. The M1/M2 names come from mouse strains favouring Th1 or Th2 responses, whose macrophages preferentially induce iNOS or arginase. Comparing in vivo LPS-stimulated peritoneal macrophage signatures (genes correlated with IL-12/arginase) with in vitro classically (LPS+IFN-γ) and alternatively (IL-4) activated bone-marrow macrophages, the authors found that of the in vivo M1(=LPS+) genes 117 were up in classically activated but 28 in alternatively activated cells, while 460 and 349 genes were private to the two in vitro states; in vitro activation used LPS 100 ng/mL + IFN-γ 20 ng/mL (or IL-4 20 ng/mL) for 24 h, the in vivo data LPS 2 ng/mL for 4 h. They conclude M1 is not classically activated and M2 not alternatively activated, and valid in vivo markers remain to be discovered. The liver atlas profiled 8444 cells from five livers into 20 populations, including two CD68+ macrophage populations: inflammatory (LYZ, CSTA, CD74, S100A8/9) and non-inflammatory/immunoregulatory (CD5L, MARCO, VSIG4, CD163), with MARCO only in the latter.

---
TOTALS
- 15 questions, 107 required points (5–8 each), 36 papers, none of them gold in the easy set or X10–X21: no exceptions needed.
- Types: claim vs later test 3 (Y01, Y10, Y15); aligning numbers 3 (Y02, Y05, Y06); limitations 3 (Y03, Y08, Y11); method comparison 3 (Y04, Y13, Y14); synthesis across sections of one long paper 2 (Y07, Y12); synthesis across papers 1 (Y09).
- Topics: immunology 3, antibodies/TCR 2, retrieval/NLP 1, weather/forecasting 3, climate 2, cyclones/ocean 1, metagenomics 3.
- Facts only in tables: 11 points in 4 questions (Y02 1, Y04 3, Y05 5, Y06 2). 8 more points cite a table but can also be found in the text.
- Partly not answered in the library: Y06 point 8 (GenCast and AIFS are not in the WeatherBench 2 table, which is older) and Y12 point 8 (GenCast reports nothing on north Indian Ocean cyclones).

CHECKS DONE (all free; I ran nothing on this set, not even search)
- Every quote is found by build_complex_cases.py in the chunks, or in the table's caption and cells. Every gold paper backs at least one point, and every question uses 3 or more sections.
- I compared 13 tables with their page images: SAbDab T1, AVIDa T1, SBERT T1, RAG T1, HyDE T1, WeatherBench T2, ClimODE T1 and T7, NeuralGCM G6, WB2 T1 and T3, GenCast variable table, macrophage T1. All values match.
- Second pass: each reference answer scores every one of its own points (107/107). I rewrote about 15 points a correct answer could miss, mostly by dropping words a paraphrase would not use, and split one point in two. I added alternatives for units and wording: "19 500" / "19,500", "2.8M" / "2.8 million", "2 min 30 s" / "2.5 minutes", "°C" and en dashes. No point contains a "%" sign.

REVIEW CHANGES (15:41)
- Dropped Y01.7, Y05.6, Y09.4 (MetaBAT2 76) and Y15.7 (8444 cells): not asked by their questions.
- Y02.2 now only the 5,737 samples. Y15 question now asks for genes unique to each in vitro state.

DOUBTS FOR YOU
1. Scoring "not reported" points (Y06.8, Y12.8): the scorer looks for keywords, so an answer that wrongly says GenCast does cover the north Indian Ocean could still score. They carry manual_check: true; the scorer marks them and run_eval_v2 prints CHECK BY HAND for them.
2. Y06: NeuralGCM's own table says 256 TPU v4; WeatherBench 2 lists 256 TPU v5. I made them separate points so both are scored. The question doesn't ask about the mismatch, so naming it earns nothing extra.
3. HyDE: MinerU merged Tables 1 and 2. The values come from 2212.10496:tab:p4b0, and I checked them against the page image.
4. Y09 points 5 and 6 carry only the threshold numbers, without "above" or "below": the reference answer's wording ("completeness >90%") would not reach 60% keyword overlap otherwise. An answer that swaps 90 and 50 between the two levels is caught only because "high"/"medium" are keywords.
5. Y05 lead times: WeatherBench reports 3 and 5 days, ClimODE 72 and 144 hours. The question asks for each paper's own lead times and does not ask for them to be matched.
6. Y06.8 and Y12.8 are backed by what the papers do list (the WB2 model rows; GenCast's four case-study cyclones), since "not present" has no quote.

FILES (in the repository root)
- eval/cases_holdout.src.yaml: the source, with a quote for each point.
- eval/cases_holdout.yaml: built by build_complex_cases.py, same format as cases_complex.yaml.
- reports/eval/holdout_draft.md: this draft.
Nothing is changed outside these three new files, and nothing was run or paid for. No search-only check will be run on this set (it would tune questions to our search). No runs, free or paid, on Y01–Y15 without Avi's word.
