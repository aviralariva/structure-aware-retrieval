# Retrieval workflow demo on the eval cases

Corpus: 25 papers, 1134 chunks, 937 assets. Dense signal: off (lexical + breadcrumb BM25 only). Summaries: extractive fallback (no LLM reachable). Index build: 0.2s.

Paper recall = share of the case's gold papers present in the evidence. Answerable = the workflow's own judgement (negative cases should say no). Max tokens = largest context the generator would see.

| case | type | intent | papers found | paper recall | answerable | items | tokens | ms |
|---|---|---|---|---:|---|---:|---:|---:|
| F01 | factual | lookup | 1706.03762 | 1.00 | True | 8 | 2007 | 23 |
| F02 | factual | lookup | 1810.04805 | 1.00 | True | 8 | 2946 | 12 |
| F03 | factual | lookup | 2106.09685 | 1.00 | True | 11 | 3595 | 12 |
| F04 | factual | lookup | 2203.15556 | 1.00 | True | 9 | 2961 | 11 |
| F05 | factual | lookup | 2010.11929 | 1.00 | True | 8 | 2948 | 10 |
| S01 | section_targeted | locate | 2310.11511 | 1.00 | True | 1 | 231 | 1 |
| S02 | section_targeted | summarize | 2004.12832 | 1.00 | True | 1 | 538 | 1 |
| S03 | section_targeted | lookup | 2004.04906 | 1.00 | True | 8 | 3100 | 6 |
| X01 | cross_section | explain | 2205.14135 | 1.00 | True | 6 | 4046 | 10 |
| X02 | cross_section | explain | 2401.18059 | 1.00 | True | 4 | 3380 | 11 |
| W01 | whole_paper_summary | summarize | 2307.09288 | 1.00 | True | 1 | 6069 | 194 |
| W02 | whole_paper_summary | summarize | 2005.14165 | 1.00 | True | 1 | 6054 | 47 |
| W03 | whole_paper_summary | summarize | 2203.02155 | 1.00 | True | 1 | 6078 | 28 |
| C01 | cross_paper | compare | 2004.04906, 2004.12832, 2112.09118 | 1.00 | True | 10 | 5303 | 10 |
| C02 | cross_paper | compare | 2401.18059, 2404.16130 | 1.00 | True | 7 | 2173 | 6 |
| C03 | cross_paper | compare | 2203.02155, 2305.18290 | 1.00 | True | 7 | 3410 | 5 |
| C04 | cross_paper | lookup | 2005.11401, 2307.03172 | 1.00 | True | 8 | 1832 | 7 |
| M01 | metadata_filter | survey | 2401.18059, 2402.03216, 2404.16130 | 1.00 | True | 5 | 1278 | 2 |
| M02 | metadata_filter | survey | 1706.03762, 1908.10084, 2103.00020, 2112.09118, 2203.02155,  | 1.00 | True | 8 | 3150 | 2 |
| I01 | figure | visual | 1706.03762 | 1.00 | True | 3 | 270 | 1 |
| I02 | figure | visual | 1512.03385 | 1.00 | True | 7 | 2138 | 1 |
| I03 | table | visual | 2106.09685 | 1.00 | True | 6 | 2602 | 1 |
| I04 | figure | visual | 2401.18059 | 1.00 | True | 4 | 860 | 1 |
| N01 | negative | lookup | 2010.11929, 2106.09685, 2203.02155, 2203.15556, 2307.09288,  |  | False | 15 | 3827 | 12 |
| N02 | negative | lookup | 2310.06825 | 1.00 | True | 1 | 253 | 1 |

**Mean paper recall** over cases with gold papers in the corpus: 1.00 (24 cases). **Negative cases flagged unanswerable:** 1/2.

## Traces

### F01: How many attention heads and what model dimension does the base Transformer use?

```
intent=lookup  items=8  tokens=2007  answerable=True
  - step=analyse, intent=lookup, papers=['1706.03762'], years=-, kind_prior=-, section_filter=-, topic=How many attention heads and model dimension does base use?, expand=neighbors
  - step=search+expand+pack, group=None, query=How many attention heads and model dimension does base use?, hits=8, expand=neighbors, items=8, overflow=0, tokens=2007, top=1706.03762#s3.2.2#1
  - step=coverage_check_1, coverage=1.0, missing=[]
  - step=done, items=8, tokens=2007, coverage=1.0, papers=1
```

1. *chunk* Attention Is All You Need > 3 Model Architecture > 3.2 Attention (108 tok): An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum  [Figure 2: (left) …
2. *chunk* Attention Is All You Need > 3 Model Architecture > 3.2 Attention > 3.2.1 Scaled Dot-Product Attention (423 tok): We call our particular attention "Scaled Dot-Product Attention" (Figure 2). The input consists of queries and keys of dimension $d_{k}$ , and values of dimension $d_{v}$ . We compute the dot products of the query with al…
3. *chunk* Attention Is All You Need > 3 Model Architecture > 3.2 Attention > 3.2.2 Multi-Head Attention (445 tok): Instead of performing a single attention function with $d_{\mathrm{model}}$ -dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values h times with different, learned l…
4. *chunk* Attention Is All You Need > 3 Model Architecture > 3.2 Attention > 3.2.2 Multi-Head Attention (77 tok): In this work we employ $h = 8$ parallel attention layers, or heads. For each of these we use $d_{k}=d_{v}=d_{model}/h=64$ . Due to the reduced dimension of each head, the total computational cost is similar to that of si…
5. *chunk* Attention Is All You Need > 3 Model Architecture > 3.2 Attention > 3.2.3 Applications of Attention in our Model (261 tok): The Transformer uses multi-head attention in three different ways:  • In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the en…
6. *chunk* Attention Is All You Need > 4 Why Self-Attention (259 tok): A single convolutional layer with kernel width $k <   n$ does not connect all pairs of input and output positions. Doing so requires a stack of $O(n / k)$ convolutional layers in the case of contiguous kernels, or $O(\lo…

### F02: What two pre-training tasks does BERT use?

```
intent=lookup  items=8  tokens=2946  answerable=True
  - step=analyse, intent=lookup, papers=['1810.04805'], years=-, kind_prior=['experiments', 'results'], section_filter=-, topic=two pre-training tasks does use?, expand=neighbors
  - step=search+expand+pack, group=None, query=two pre-training tasks does use?, hits=8, expand=neighbors, items=8, overflow=0, tokens=2946, top=1810.04805#s5.1#0
  - step=coverage_check_1, coverage=1.0, missing=[]
  - step=done, items=8, tokens=2946, coverage=1.0, papers=1
```

1. *chunk* BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding > 3 BERT > 3.1 Pre-training BERT (480 tok): Although this allows us to obtain a bidirectional pre-trained model, a downside is that we are creating a mismatch between pre-training and fine-tuning, since the [MASK] token does not appear during fine-tuning. To mitig…
2. *chunk* BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding > 3 BERT > 3.1 Pre-training BERT (121 tok): Pre-training data The pre-training procedure largely follows the existing literature on language model pre-training. For the pre-training corpus we use the BooksCorpus (800M words) (Zhu et al., 2015) and English Wikipedi…
3. *chunk* BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding > 3 BERT > 3.2 Fine-tuning BERT (358 tok): Fine-tuning is straightforward since the self-attention mechanism in the Transformer allows BERT to model many downstream tasks— whether they involve single text or text pairs—by swapping out the appropriate inputs and o…
4. *chunk* BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding > 5 Ablation Studies > 5.1 Effect of Pre-training Tasks (481 tok): We demonstrate the importance of the deep bidirectionality of BERT by evaluating two pre-training objectives using exactly the same pre-training data, fine-tuning scheme, and hyperparameters as BERTBASE  No NSP: A bidire…
5. *chunk* BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding > A Additional Details for BERT > A.1 Illustration of the Pre-training Tasks (504 tok): We provide examples of the pre-training tasks in the following.  Masked LM and the Masking Procedure Assuming the unlabeled sentence is my dog is hairy, and during the random masking procedure we chose the 4-th token (wh…
6. *chunk* BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding > A Additional Details for BERT > A.2 Pre-training Procedure (467 tok): To generate each training input sequence, we sample two spans of text from the corpus, which we refer to as “sentences” even though they are typically much longer than single sentences (but can be shorter also). The firs…

### F03: In LoRA, which weight matrices are adapted in the GPT-3 experiments, and how is the update parameterised?

```
intent=lookup  items=11  tokens=3595  answerable=True
  - step=analyse, intent=lookup, papers=['2005.14165', '2106.09685'], years=-, kind_prior=-, section_filter=-, topic=In , weight matrices are adapted in experiments, and how is , expand=neighbors
  - step=search+expand+pack, group=None, query=In , weight matrices are adapted in experiments, and how is , hits=8, expand=neighbors, items=8, overflow=0, tokens=2574, top=2106.09685#s4.1#0
  - step=coverage_check_1, coverage=0.67, missing=['adapted', 'parameterised']
  - step=search+expand+pack, group=None, query=adapted parameterised In , weight matrices are adapted in ex, hits=3, expand=neighbors, items=3, overflow=0, tokens=1021, top=2106.09685#s5.1#0
  - step=coverage_check_2, coverage=0.83, missing=['parameterised']
  - step=done, items=11, tokens=3595, coverage=0.83, papers=1
```

1. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > 4 OUR METHOD > 4.1 LOW-RANK-PARAMETRIZED UPDATE MATRICES (390 tok): We describe the simple design of LoRA and its practical benefits. The principles outlined here apply to any dense layers in deep learning models, though we only focus on certain weights in Transformer language models in …
2. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > 4 OUR METHOD > 4.1 LOW-RANK-PARAMETRIZED UPDATE MATRICES (446 tok): We illustrate our reparametrization in Figure 1. We use a random Gaussian initialization for A and zero for B, so $\Delta W = BA$ is zero at the beginning of training. We then scale ∆W x by $\frac{\alpha}{r}$ , where α i…
3. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > 5 EMPIRICAL EXPERIMENTS > 5.1 BASELINES (442 tok): To compare with other baselines broadly, we replicate the setups used by prior work and reuse their reported numbers whenever possible. This, however, means that some baselines might only appear in certain experiments.  …
4. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > 5 EMPIRICAL EXPERIMENTS > 5.1 BASELINES (200 tok): LoRA adds trainable pairs of rank decomposition matrices in parallel to existing weight matrices. As mentioned in Section 4.2, we only apply LoRA to $W_{q}$ and $W_{v}$ in most experiments for simplicity. The number of t…
5. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > 7 UNDERSTANDING THE LOW-RANK UPDATES (270 tok): Given the empirical advantage of LoRA, we hope to further explain the properties of the low-rank adaptation learned from downstream tasks. Note that the low-rank structure not only lowers the hardware barrier to entry wh…
6. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > 7 UNDERSTANDING THE LOW-RANK UPDATES > 7.1 WHICH WEIGHT MATRICES IN TRANSFORMER SHOULD WE APPLY LORA TO? (301 tok): [Given a limited parameter budget, which types of weights should we adapt with LoRA to obtain the best performance on downstream tasks? As mentioned in Section 4.2, we only consider weight matrices in the self-attention …

### F04: According to the Chinchilla paper, how should model size and training tokens scale with compute?

```
intent=lookup  items=9  tokens=2961  answerable=True
  - step=analyse, intent=lookup, papers=['2203.15556'], years=-, kind_prior=['experiments', 'results'], section_filter=-, topic=According to , how should model size and training tokens sca, expand=neighbors
  - step=search+expand+pack, group=None, query=According to , how should model size and training tokens sca, hits=8, expand=neighbors, items=9, overflow=0, tokens=2961, top=2203.15556#s3#0
  - step=coverage_check_1, coverage=0.83, missing=['according']
  - step=done, items=9, tokens=2961, coverage=0.83, papers=1
```

1. *chunk* Training Compute-Optimal Large Language Models > 3. Estimating the optimal parameter/training tokens allocation (337 tok): We present three different approaches to answer the question driving our research: Given a fixed FLOPs budget, how should one trade-off model size and the number of training tokens? In all three cases we start by trainin…
2. *chunk* Training Compute-Optimal Large Language Models > 3. Estimating the optimal parameter/training tokens allocation > 3.1. Approach 1: Fix model sizes and vary number of training tokens (429 tok): In our first approach we vary the number of training steps for a fixed family of models (ranging from 70M to over 10B parameters), training each model for 4 different number of training sequences. From these runs, we are…
3. *chunk* Training Compute-Optimal Large Language Models > 3. Estimating the optimal parameter/training tokens allocation > 3.4. Optimal model scaling (512 tok): We find that the three approaches, despite using different fitting methodologies and different trained models, yield comparable predictions for the optimal scaling in parameters and tokens with FLOPs (shown in Table 2). …
4. *chunk* Training Compute-Optimal Large Language Models > 3. Estimating the optimal parameter/training tokens allocation > 3.4. Optimal model scaling (317 tok): large language models are considerably over-sized, given their respective compute budgets, as shown in Figure 1. For example, we find that a 175 billion parameter model should be trained with a compute budget of  $4.41 \…
5. *chunk* Training Compute-Optimal Large Language Models > 4. Chinchilla > 4.1. Model and training details (476 tok): The full set of hyperparameters used to train Chinchilla are given in Table 4. Chinchilla uses the same model architecture and training setup as Gopher with the exception of the differences listed below.  - We train Chin…
6. *chunk* Training Compute-Optimal Large Language Models > 5. Discussion & Conclusion (465 tok): The trend so far in large language model training has been to increase the model size, often without increasing the number of training tokens. The largest dense transformer, MT-NLG 530B, is now over $3 \times$ larger tha…

### F05: What patch size and what kind of position embeddings does ViT use?

```
intent=lookup  items=8  tokens=2948  answerable=True
  - step=analyse, intent=lookup, papers=['2010.11929'], years=-, kind_prior=-, section_filter=-, topic=patch size and kind of position embeddings does use?, expand=neighbors
  - step=search+expand+pack, group=None, query=patch size and kind of position embeddings does use?, hits=8, expand=neighbors, items=8, overflow=0, tokens=2948, top=2010.11929#sD.4#0
  - step=coverage_check_1, coverage=0.8, missing=['kind']
  - step=done, items=8, tokens=2948, coverage=0.8, papers=1
```

1. *chunk* An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale > 3 METHOD > 3.1 VISION TRANSFORMER (VIT) (510 tok): In model design we follow the original Transformer (Vaswani et al., 2017) as closely as possible. An advantage of this intentionally simple setup is that scalable NLP Transformer architectures – and their efficient imple…
2. *chunk* An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale > 3 METHOD > 3.1 VISION TRANSFORMER (VIT) (277 tok): Inductive bias. We note that Vision Transformer has much less image-specific inductive bias than CNNs. In CNNs, locality, two-dimensional neighborhood structure, and translation equivariance are baked into each layer thr…
3. *chunk* An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale > 3 METHOD > 3.2 FINE-TUNING AND HIGHER RESOLUTION (211 tok): Typically, we pre-train ViT on large datasets, and fine-tune to (smaller) downstream tasks. For this, we remove the pre-trained prediction head and attach a zero-initialized D × K feedforward layer, where K is the number…
4. *chunk* An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale > 4 EXPERIMENTS > 4.5 INSPECTING VISION TRANSFORMER (455 tok): To begin to understand how the Vision Transformer processes image data, we analyze its internal representations. The first layer of the Vision Transformer linearly projects the flattened patches into a lower-dimensional …
5. *chunk* An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale > 4 EXPERIMENTS > 4.6 SELF-SUPERVISION (305 tok): Transformers show impressive performance on NLP tasks. However, much of their success stems not only from their excellent scalability but also from large scale self-supervised pre-training (Devlin  [Figure]  [Figure]  [F…
6. *chunk* An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale > B EXPERIMENT DETAILS > B.1 TRAINING > B.1.2 SELF-SUPERVISION (433 tok): We employ the masked patch prediction objective for preliminary self-supervision experiments. To do so we corrupt 50% of patch embeddings by either replacing their embeddings with a learnable [mask] embedding (80%), a ra…

### S01: What limitations do the Self-RAG authors acknowledge?

```
intent=locate  items=1  tokens=231  answerable=True
  - step=analyse, intent=locate, papers=['2310.11511'], years=-, kind_prior=['limitations', 'conclusion', 'discussion', 'ethics'], section_filter=-, topic=limitations do authors acknowledge?, expand=section
  - step=sections_by_kind, kinds=['limitations', 'conclusion', 'discussion', 'ethics'], hits=2
  - step=search_sections, hits=['2310.11511/s6', '2310.11511/s_u1']
  - step=done, items=1, tokens=231, coverage=0.0, papers=1
```

1. *section* Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection > 6 CONCLUSION (231 tok): This work introduces SELF-RAG, a new framework to enhance the quality and factuality of LLMs through retrieval on demand and self-reflection. SELF-RAG trains an LM to learn to retrieve, generate, and critique text passag…

### S02: Summarise the ablation studies in the ColBERT paper.

```
intent=summarize  items=1  tokens=538  answerable=True
  - step=analyse, intent=summarize, papers=['2004.12832'], years=-, kind_prior=['analysis', 'results'], section_filter=-, topic=Summarise ablation studies in ., expand=tree
  - step=fits_budget, tokens=538
  - step=done, items=1, tokens=538, coverage=1.0, papers=1
```

1. *section* ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT > 4.4 Ablation Studies (538 tok): [Figure 5: Ablation results on MS MARCO (Dev). Between brackets is the number of BERT layers used in each model.]  e results from §4.2 indicate that ColBERT is highly eective despite the low cost and simplicity of its …

### S03: Which datasets are used to evaluate DPR?

```
intent=lookup  items=8  tokens=3100  answerable=True
  - step=analyse, intent=lookup, papers=['2004.04906'], years=-, kind_prior=['experiments', 'results'], section_filter=-, topic=datasets are used to evaluate ?, expand=neighbors
  - step=search+expand+pack, group=None, query=datasets are used to evaluate ?, hits=8, expand=neighbors, items=8, overflow=0, tokens=3100, top=2004.04906#s4.2#0
  - step=coverage_check_1, coverage=1.0, missing=[]
  - step=done, items=8, tokens=3100, coverage=1.0, papers=1
```

1. *chunk* Dense Passage Retrieval for Open-Domain Question Answering > 3 Dense Passage Retriever (DPR) > 3.2 Training (457 tok): Positive and negative passages For retrieval problems, it is often the case that positive examples are available explicitly, while negative examples need to be selected from an extremely large pool. For instance, passage…
2. *chunk* Dense Passage Retrieval for Open-Domain Question Answering > 4 Experimental Setup > 4.2 Question Answering Datasets (514 tok): We use the same five QA datasets and training/dev/testing splitting method as in previous work (Lee et al., 2019). Below we briefly describe each dataset and refer readers to their paper for the details of data preparati…
3. *chunk* Dense Passage Retrieval for Open-Domain Question Answering > 5 Experiments: Passage Retrieval (424 tok): In this section, we evaluate the retrieval performance of our Dense Passage Retriever (DPR), along with analysis on how its output differs from  [Table 2: Top-20 & Top-100 retrieval accuracy on test sets, measured as the…
4. *chunk* Dense Passage Retrieval for Open-Domain Question Answering > 5 Experiments: Passage Retrieval > 5.1 Main Results (303 tok): Table 2 compares different passage retrieval systems on five QA datasets, using the top-k accuracy $(k\in \{20,100\})$ . With the exception of SQuAD, DPR performs consistently better than BM25 on all datasets. The gap is…
5. *chunk* Dense Passage Retrieval for Open-Domain Question Answering > 6 Experiments: Question Answering > 6.1 End-to-end QA System (451 tok): $$P _ {\text {selected}} (i) = \text {softmax} \bigl (\hat {\mathbf {P}} ^ {\intercal} \mathbf {w} _ {\text {selected}} \bigr) _ {i},\tag{5}$$  where $\hat{\mathbf{P}} = [\mathbf{P}_1^{[\mathrm{CLS}]}, \dots, \mathbf{P}_…
6. *chunk* Dense Passage Retrieval for Open-Domain Question Answering > 6 Experiments: Question Answering > 6.2 Results (448 tok): Table 4 summarizes our final end-to-end QA results, measured by exact match with the reference answer after minor normalization as in (Chen et al., 2017; Lee et al., 2019). From the table, we can  [Table 4: End-to-end QA…

### X01: How does FlashAttention's tiling approach relate to the speedups reported in its experiments?

```
intent=explain  items=6  tokens=4046  answerable=True
  - step=analyse, intent=explain, papers=['2205.14135'], years=-, kind_prior=['method'], section_filter=-, topic=How does 's tiling approach relate to speedups reported in i, expand=auto_merge
  - step=search+expand+pack, group=None, query=How does 's tiling approach relate to speedups reported in i, hits=8, expand=auto_merge, items=6, overflow=0, tokens=4046, top=2205.14135#s3.1#0
  - step=coverage_check_1, coverage=0.83, missing=['relate']
  - step=done, items=6, tokens=4046, coverage=0.83, papers=1
```

1. *chunk* FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness > 1 Introduction (469 tok): Transformer models [82] have emerged as the most widely used architecture in applications such as natural language processing and image classification. Transformers have grown larger [5] and deeper [83], but equipping th…
2. *chunk* FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness > 3 FlashAttention: Algorithm, Analysis, and Extensions > 3.1 An Efficient Attention Algorithm With Tiling and Recomputation (492 tok): Given the inputs Q, K, $\mathbf{V}\in\mathbb{R}^{N\times d}$ in HBM, we aim to compute the attention output $\mathbf{0}\in\mathbb{R}^{N\times d}$ and write it to HBM. Our goal is to reduce the amount of HBM accesses (to …
3. *chunk* FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness > 3 FlashAttention: Algorithm, Analysis, and Extensions > 3.1 An Efficient Attention Algorithm With Tiling and Recomputation (308 tok): Recomputation. One of our goals is to not store $O(N^{2})$ intermediate values for the backward pass. The backward pass typically requires the matrices $\mathbf{S},\mathbf{P}\in\mathbb{R}^{N\times N}$ to compute the grad…
4. *section* FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness > 4 Experiments (1875 tok): We evaluate the impact of using FlashAttention to train Transformer models. We validate two claims about training time and model accuracy, and report attention runtime and memory benchmarks.  • Training Speed. FlashAtten…
5. *chunk* FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness > B Algorithm Details > B.1 Memory-efficient forward pass (440 tok): The main challenge in making attention memory-efficient is the softmax that couples the columns of K (and columns of V). Our approach is to compute the softmax normalization constant separately to decouple the columns. T…
6. *chunk* FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness > E Full Experimental Results > E.5 Speedup On Different Hardware and Configurations (462 tok): Speedup varies between different types of GPU types and generations depending on HBM bandwidth and SRAM size. In this section, we profile FlashAttention speedup on different GPUs and configurations.  [Figure 5: Speedup o…

### X02: Connect the RAPTOR tree construction method with the results on QuALITY and QASPER.

```
intent=explain  items=4  tokens=3380  answerable=True
  - step=analyse, intent=explain, papers=['2401.18059'], years=-, kind_prior=['results', 'experiments', 'method'], section_filter=-, topic=Connect tree construction method with results on QuALITY and, expand=auto_merge
  - step=search+expand+pack, group=None, query=Connect tree construction method with results on QuALITY and, hits=8, expand=auto_merge, items=4, overflow=0, tokens=3380, top=2401.18059#s3#4
  - step=coverage_check_1, coverage=0.86, missing=['connect']
  - step=done, items=4, tokens=3380, coverage=0.86, papers=1
```

1. *section* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > 3 METHODS (2696 tok): Overview of RAPTOR Building on the idea that long texts often present subtopics and hierarchical structures (Cao & Wang, 2022; Dong et al., 2023b), RAPTOR addresses the issue of semantic depth and connection in reading b…
2. *chunk* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > 4 EXPERIMENTS > 4.1 CONTRIBUTION OF THE TREE STRUCTURE (424 tok): We examine the contribution of each layer of nodes to RAPTOR’s retrieval capabilities. We hypothesized that upper nodes play a crucial role in handling thematic or multi-hop queries requiring a broader understanding of t…
3. *chunk* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > B ABLATION STUDY ON CLUSTERING MECHANISM IN RAPTOR > B.2 RESULTS & DISCUSSION (92 tok): The results of the ablation study are presented in table 9. The results from this ablation study clearly indicate an improvement in accuracy when employing RAPTOR’s clustering mechanism over the recency-based tree approa…
4. *chunk* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > F PSEUDOCODE FOR RETRIEVAL METHODS (168 tok): [Algorithm 1]  Algorithm 1 Tree Traversal Algorithm function TRAVERSETREE(tree, query, k)     $S_{\text{current}} \leftarrow$ tree.layer[0]     for layer in range(tree.num_layers) do         $top_k \leftarrow []$        …

### W01: Give me a section-by-section summary of the Llama 2 paper.

```
intent=summarize  items=1  tokens=6069  answerable=True
  - step=analyse, intent=summarize, papers=['2307.09288'], years=-, kind_prior=-, section_filter=-, topic=Give me a section-by-section summary of ., expand=tree
  - step=rolling_summary, target=2307.09288/root, calls=5, max_prompt_tokens=11998, direction=top_down, out_tokens=6069, source_tokens=34334
  - step=done, items=1, tokens=6069, coverage=0.0, papers=1
```

1. *summary* Llama 2: Open Foundation and Fine-Tuned Chat Models (6069 tok): ## Abstract In this work, we develop and release Llama 2, a collection of pretrained and fine-tuned large language models (LLMs) ranging in scale from 7 billion to 70 billion parameters. Our fine-tuned LLMs, called Llama…

### W02: What are the main contributions of the GPT-3 paper?

```
intent=summarize  items=1  tokens=6054  answerable=True
  - step=analyse, intent=summarize, papers=['2005.14165'], years=-, kind_prior=['abstract', 'intro', 'conclusion'], section_filter=-, topic=are main contributions of ?, expand=tree
  - step=rolling_summary, target=2005.14165/root, calls=6, max_prompt_tokens=14593, direction=bottom_up, out_tokens=6054, source_tokens=37200
  - step=done, items=1, tokens=6054, coverage=1.0, papers=1
```

1. *summary* Language Models are Few-Shot Learners (6054 tok): [Abstract] Recent work has demonstrated substantial gains on many NLP tasks and benchmarks by pre-training on a large corpus of text followed by fine-tuning on a specific task. Specifically, we train GPT-3, an autoregres…

### W03: Summarise the InstructGPT paper's method and findings for a newcomer.

```
intent=summarize  items=1  tokens=6078  answerable=True
  - step=analyse, intent=summarize, papers=['2203.02155'], years=-, kind_prior=['method'], section_filter=-, topic=Summarise 's method and findings for a newcomer., expand=tree
  - step=rolling_summary, target=2203.02155/root, calls=4, max_prompt_tokens=8886, direction=bottom_up, out_tokens=6078, source_tokens=23773
  - step=done, items=1, tokens=6078, coverage=1.0, papers=1
```

1. *summary* Training language models to follow instructions with human feedback (6078 tok): [Abstract] Making language models bigger does not inherently make them better at following a user’s intent. We call the resulting models InstructGPT. In human evaluations on our prompt distribution, outputs from the 1.3B…

### C01: Compare how DPR, ColBERT and Contriever represent queries and documents.

```
intent=compare  items=10  tokens=5303  answerable=True
  - step=analyse, intent=compare, papers=['2112.09118', '2004.12832', '2004.04906'], years=-, kind_prior=-, section_filter=-, topic=Compare how , and represent queries and documents., expand=section
  - step=search+expand+pack, group=Unsupervised Dense Information Retrieval with Contrastive Learning, query=Compare how , and represent queries and documents., hits=4, expand=section, items=3, overflow=0, tokens=1695, top=2112.09118#s3.1.1#0
  - step=search+expand+pack, group=ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT, query=Compare how , and represent queries and documents., hits=4, expand=section, items=3, overflow=0, tokens=1855, top=2004.12832#s3.4#0
  - step=search+expand+pack, group=Dense Passage Retrieval for Open-Domain Question Answering, query=Compare how , and represent queries and documents., hits=4, expand=section, items=4, overflow=0, tokens=1753, top=2004.04906#s7#0
  - step=done, items=10, tokens=5303, coverage=1.0, papers=3
```

1. *section* Unsupervised Dense Information Retrieval with Contrastive Learning > 3 Method > 3.1 Unsupervised training on unaligned documents > 3.1.1 Contrastive learning (414 tok): In this section, we describe our unsupervised training method. We briefly review the loss function traditionally used in contrastive learning and also used in ICT (Lee et al., 2019). We then discuss obtaining positive pa…
2. *section* Unsupervised Dense Information Retrieval with Contrastive Learning > 3 Method > 3.1 Unsupervised training on unaligned documents > 3.1.2 Building positive pairs from a single document (683 tok): A crucial element of contrastive learning is how to build positive pairs from a single input. In computer vision, this step relies on applying two independent data augmentations to the same image, resulting in two “views…
3. *section* Unsupervised Dense Information Retrieval with Contrastive Learning > 3 Method > 3.1 Unsupervised training on unaligned documents > 3.1.3 Building large set of negative pairs (598 tok): An important aspect of contrastive learning is to sample a large set of negatives. Most standard frameworks differ from each other in terms of how the negatives are handled, and we briefly describe two of them, in-batch …
4. *section* ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT > 3 COLBERT > 3.2 ery & Document Encoders (982 tok): Prior to late interaction, ColBERT encodes each query or document into a bag of embeddings, employing BERT-based encoders. We share a single BERT model among our query and document encoders but distinguish input sequence…
5. *section* ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT > 3 COLBERT > 3.4 Oline Indexing: Computing & Storing Document Embeddings (420 tok): By design, ColBERT isolates almost all of the computations between queries and documents, largely to enable pre-computing document representations oine. At a high level, our indexing procedure is straight-forward: we pr…
6. *chunk* ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT > 4 EXPERIMENTAL EVALUATION > 4.1 Methodology (453 tok): In our re-ranking results, unless stated otherwise, we use 4 bytes per dimension in our embeddings and employ cosine as our vectorsimilarity function. For end-to-end ranking, we use (squared) L2 distance, as we found our…

### C02: How do RAPTOR and GraphRAG differ in building structure over a corpus for summarisation?

```
intent=compare  items=7  tokens=2173  answerable=True
  - step=analyse, intent=compare, papers=['2404.16130', '2401.18059'], years=-, kind_prior=-, section_filter=-, topic=How do and differ in building structure over a corpus for su, expand=section
  - step=search+expand+pack, group=From Local to Global: A Graph RAG Approach to Query-Focused Summarization, query=How do and differ in building structure over a corpus for su, hits=4, expand=section, items=4, overflow=0, tokens=1133, top=2404.16130#s3.2#0
  - step=search+expand+pack, group=RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval, query=How do and differ in building structure over a corpus for su, hits=4, expand=section, items=3, overflow=0, tokens=1040, top=2401.18059#s4.1#0
  - step=done, items=7, tokens=2173, coverage=0.6, papers=2
```

1. *section* From Local to Global: A Graph RAG Approach to Query-Focused Summarization > 3 Methods > 3.1 GraphRAG Workflow > 3.1.1 Source Documents → Text Chunks (148 tok): Figure 1 illustrates the high-level data flow of the GraphRAG approach and pipeline. In this section, we describe the key design parameters, techniques, and implementation details for each step.  To start, the documents …
2. *section* From Local to Global: A Graph RAG Approach to Query-Focused Summarization > 3 Methods > 3.1 GraphRAG Workflow > 3.1.5 Graph Communities → Community Summaries (355 tok): The next step creates report-like summaries of each community in the community hierarchy, using a method designed to scale to very large datasets. These summaries are independently useful as a way to understand the globa…
3. *section* From Local to Global: A Graph RAG Approach to Query-Focused Summarization > 3 Methods > 3.1 GraphRAG Workflow > 3.1.6 Community Summaries → Community Answers → Global Answer (261 tok): Given a user query, the community summaries generated in the previous step can be used to generate a final answer in a multi-stage process. The hierarchical nature of the community structure also means that questions can…
4. *section* From Local to Global: A Graph RAG Approach to Query-Focused Summarization > 3 Methods > 3.2 Global Sensemaking Question Generation (369 tok): To evaluate the effectiveness of RAG systems for global sensemaking tasks, we use an LLM to generate a set of corpus-specific questions designed to asses high-level understanding of a given corpus, without requiring retr…
5. *chunk* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > 3 METHODS (504 tok): Overview of RAPTOR Building on the idea that long texts often present subtopics and hierarchical structures (Cao & Wang, 2022; Dong et al., 2023b), RAPTOR addresses the issue of semantic depth and connection in reading b…
6. *section* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > 4 EXPERIMENTS > 4.1 CONTRIBUTION OF THE TREE STRUCTURE (424 tok): We examine the contribution of each layer of nodes to RAPTOR’s retrieval capabilities. We hypothesized that upper nodes play a crucial role in handling thematic or multi-hop queries requiring a broader understanding of t…

### C03: Contrast RLHF with PPO (InstructGPT) and DPO.

```
intent=compare  items=7  tokens=3410  answerable=True
  - step=analyse, intent=compare, papers=['2203.02155', '2305.18290'], years=-, kind_prior=-, section_filter=-, topic=Contrast RLHF with PPO ( ) and ., expand=section
  - step=search+expand+pack, group=Training language models to follow instructions with human feedback, query=Contrast RLHF with PPO ( ) and ., hits=4, expand=section, items=4, overflow=0, tokens=1057, top=2203.02155#sC.3#0
  - step=search+expand+pack, group=Direct Preference Optimization: Your Language Model is Secretly a Reward Model, query=Contrast RLHF with PPO ( ) and ., hits=4, expand=section, items=3, overflow=0, tokens=2353, top=2305.18290#s6.1#0
  - step=done, items=7, tokens=3410, coverage=1.0, papers=2
```

1. *section* Training language models to follow instructions with human feedback > C Additional model details > C.3 Details of the initialization models for RLHF (212 tok): We initialize the RLHF models from a pretrained GPT-3 model and apply supervised fine-tuning for 2 epochs on the demonstration dataset. We also mix in 10% pretraining data during fine-tuning, since we find it helpful for…
2. *section* Training language models to follow instructions with human feedback > C Additional model details > C.4 Details of RLHF training (476 tok): We then initialize the RL policies from the above supervised fine-tuned models with pretraining mix. These models are also used to compute the KL reward, in the same way as Stiennon et al. (2020), with $\beta = 0.02$ (se…
3. *section* Training language models to follow instructions with human feedback > D Automatic evaluation details > E.8 PPO init models (213 tok): We experimented with a few variants of the SFT models as the PPO’s init model, including training on the human demonstration data for one and two epochs, with 0%, 10%, and 50% pretraining data mix. As shown in Figure 37,…
4. *section* Training language models to follow instructions with human feedback > D Automatic evaluation details > E.9 Learning rate optimization for PPO models (156 tok): For both 1.3B and 6B models, we scan the learning rate in log-linear space, from 2.55e-6 to 2.55e-5, for both PPO with and without the pretraining data mix. All runs with learning rate greater than 8.05e-6 diverged, for …
5. *section* Direct Preference Optimization: Your Language Model is Secretly a Reward Model > 5 Theoretical Analysis of DPO > 5.1 Your Language Model Is Secretly a Reward Model (1276 tok): In this section, we give further interpretation of the DPO method, provide theoretical backing, and relate advantages of DPO to issues with actor critic algorithms used for RLHF (such as PPO [39]).  DPO is able to bypass…
6. *section* Direct Preference Optimization: Your Language Model is Secretly a Reward Model > 5 Theoretical Analysis of DPO > 5.2 Instability of Actor-Critic Algorithms (695 tok): We can also use our framework to diagnose instabilities with standard actor-critic algorithms used for the RLHF, such as PPO. We follow the RLHF pipeline and focus on the RL fine-tuning step outlined in Section 3. We can…

### C04: What does 'Lost in the Middle' imply for how a RAG system should order retrieved passages?

```
intent=lookup  items=8  tokens=1832  answerable=True
  - step=analyse, intent=lookup, papers=['2307.03172', '2005.11401'], years=-, kind_prior=-, section_filter=-, topic=does ' ' imply for how a system should order retrieved passa, expand=neighbors
  - step=search+expand+pack, group=None, query=does ' ' imply for how a system should order retrieved passa, hits=8, expand=neighbors, items=8, overflow=0, tokens=1832, top=2307.03172#sC#0
  - step=coverage_check_1, coverage=1.0, missing=[]
  - step=done, items=8, tokens=1832, coverage=1.0, papers=2
```

1. *chunk* Lost in the Middle: How Language Models Use Long Contexts > 2 Multi-Document Question Answering > 2.1 Experimental Setup (485 tok): In the multi-document question answering task, the model inputs are (i) a question to answer and (ii) k documents (e.g., passages from Wikipedia), where exactly one of the documents contains the answer to the question an…
2. *chunk* Lost in the Middle: How Language Models Use Long Contexts > C Randomizing Distractor Order in Multi-Document QA (281 tok): Our prompt instructs the language model to use the provided search results to answer the question. There may be a prior in the pre-training or instruction fine-tuning data to treat search results as sorted by decreasing …
3. *chunk* Lost in the Middle: How Language Models Use Long Contexts > G Full Multi-Document Question Answering Results > G.1 10 Total Retrieved Documents (24 tok): [Table 5: Model performance when evaluated on the multi-document QA task with 10 total retrieved documents.]…
4. *chunk* Lost in the Middle: How Language Models Use Long Contexts > G Full Multi-Document Question Answering Results > G.2 20 Total Retrieved Documents (24 tok): [Table 6: Model performance when evaluated on the multi-document QA task with 20 total retrieved documents.]…
5. *chunk* Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks > 2 Methods (287 tok): We explore RAG models, which use the input sequence x to retrieve text documents z and use them as additional context when generating the target sequence y. As shown in Figure 1, our models leverage two components: (i) a…
6. *chunk* Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks > 3 Experiments > 3.2 Abstractive Question Answering (196 tok): RAG models can go beyond simple extractive QA and answer questions with free-form, abstractive text generation. To test RAG’s natural language generation (NLG) in a knowledge-intensive setting, we use the MSMARCO NLG tas…

### M01: Which papers in the collection from 2024 propose retrieval methods, and what is each one's core idea?

```
intent=survey  items=5  tokens=1278  answerable=True
  - step=analyse, intent=survey, papers=-, years=2024-2024, kind_prior=['method', 'abstract', 'intro', 'conclusion'], section_filter=-, topic=in collection from 2024 propose retrieval methods, and is ea, expand=none
  - step=survey, papers=3, per_paper_tokens=2000, items=5, overflow=0
  - step=done, items=5, tokens=1278, coverage=0.88, papers=3
```

1. *chunk* BGE M3-Embedding > B Implementation Details > B.2 MCLS Method (151 tok): The fine-tuning using long text can be constrained due to the absence of long text data or computation resources. In this situation, we propose a simple but effective method: MCLS(Multiple CLS) to enhance the model’s abi…
2. *chunk* From Local to Global: A Graph RAG Approach to Query-Focused Summarization > Abstract (283 tok): The use of retrieval-augmented generation (RAG) to retrieve relevant information from an external knowledge source enables large language models (LLMs) to answer questions over private and/or previously unseen document c…
3. *chunk* From Local to Global: A Graph RAG Approach to Query-Focused Summarization > 3 Methods > 3.1 GraphRAG Workflow > 3.1.1 Source Documents → Text Chunks (148 tok): Figure 1 illustrates the high-level data flow of the GraphRAG approach and pipeline. In this section, we describe the key design parameters, techniques, and implementation details for each step.  To start, the documents …
4. *chunk* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > ABSTRACT (192 tok): Retrieval-augmented language models can better adapt to changes in world state and incorporate long-tail knowledge. However, most existing methods retrieve only short contiguous chunks from a retrieval corpus, limiting h…
5. *chunk* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > 3 METHODS (504 tok): Overview of RAPTOR Building on the idea that long texts often present subtopics and hierarchical structures (Cao & Wang, 2022; Dong et al., 2023b), RAPTOR addresses the issue of semantic depth and connection in reading b…

### M02: Only looking at the method sections, which papers use contrastive learning for embeddings?

```
intent=survey  items=8  tokens=3150  answerable=True
  - step=analyse, intent=survey, papers=-, years=-, kind_prior=['method'], section_filter=['method'], topic=, use contrastive learning for embeddings?, expand=none
  - step=survey_in_sections, kinds=['method'], papers_hit=21, kept=8, items=8
  - step=done, items=8, tokens=3150, coverage=1.0, papers=8
```

1. *chunk* Attention Is All You Need > 3 Model Architecture > 3.4 Embeddings and Softmax (182 tok): Similarly to other sequence transduction models, we use learned embeddings to convert the input tokens and output tokens to vectors of dimension $d_{\mathrm{model}}$ . We also use the usual learned linear transformation …
2. *chunk* Learning Transferable Visual Models From Natural Language Supervision > A. Linear-probe evaluation > A.2. Models (486 tok): In combination with the datasets listed above, we evaluate the following series of models using linear probes.  LM RN50 This is a multimodal model that uses an autoregressive loss instead of a contrastive loss, while usi…
3. *chunk* Llama 2: Open Foundation and Fine-Tuned Chat Models > 3 Fine-tuning > 3.2 Reinforcement Learning with Human Feedback (RLHF) > 3.2.2 Reward Modeling (470 tok): Data Composition. We combine our newly collected data with existing open-source preference datasets to form a larger training dataset. Initially, open-source datasets were used to bootstrap our reward models while we wer…
4. *chunk* Precise Zero-Shot Dense Retrieval without Relevance Labels > 3 Methodology > 3.2 HyDE (464 tok): HyDE circumvents the aforementioned learning problem by performing search in documentonly embedding space that captures documentdocument similarity. This can be easily learned using unsupervised contrastive learning (Iza…
5. *chunk* Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks > 3 Model (512 tok): SBERT adds a pooling operation to the output of BERT / RoBERTa to derive a fixed sized sentence embedding. We experiment with three pooling strategies: Using the output of the CLS-token, computing the mean of all output …
6. *chunk* Text Embeddings by Weakly-Supervised Contrastive Pre-training > 4 Method > 4.3 Applications to Text Embedding Tasks (377 tok): After the above two steps, we obtain high-quality text embeddings transferring well to a wide range of tasks without fine-tuning the model parameters. Combined with techniques like approximate nearest neighbor search, em…

### I01: Describe the Transformer architecture figure: what is on the encoder side and what is on the decoder side?

```
intent=visual  items=3  tokens=270  answerable=True
  - step=analyse, intent=visual, papers=['1706.03762'], years=-, kind_prior=['method'], section_filter=-, topic=Describe architecture figure: is on encoder side and is on d, expand=neighbors
  - step=search_assets, hits=['1706.03762:fig1', '1706.03762:fig5', '1706.03762:fig:p12b1']
  - step=done, items=3, tokens=270, coverage=0.8, papers=1
```

1. *asset* Attention Is All You Need > Figure 1 (9 tok): Figure 1: The Transformer - model architecture.…
2. *asset* Attention Is All You Need > Figure 5 (57 tok): Figure 5: Many of the attention heads exhibit behaviour that seems related to the structure of the sentence. We give two such examples above, from two different heads from the encoder self-attention at layer 5 of 6. The …
3. *chunk* Attention Is All You Need > 3 Model Architecture (204 tok): Most competitive neural sequence transduction models have an encoder-decoder structure [5, 2, 35]. Here, the encoder maps an input sequence of symbol representations $(x_{1},\dots,x_{n})$ to a sequence of continuous repr…
- image: `1706.03762:fig1` Figure 1: Figure 1: The Transformer - model architecture. -> `images/page_2_image_0.jpg`
- image: `1706.03762:fig5` Figure 5: Figure 5: Many of the attention heads exhibit behaviour that seems related to the structure of the sentence. We give two -> `images/page_14_chart_0.jpg`

### I02: What does the residual block figure in the ResNet paper show?

```
intent=visual  items=7  tokens=2138  answerable=True
  - step=analyse, intent=visual, papers=['1512.03385'], years=-, kind_prior=-, section_filter=-, topic=does residual block figure in show?, expand=neighbors
  - step=search_assets, hits=['1512.03385:fig2', '1512.03385:fig5', '1512.03385:tab1']
  - step=done, items=7, tokens=2138, coverage=1.0, papers=1
```

1. *asset* Deep Residual Learning for Image Recognition > Figure 2 (11 tok): Figure 2. Residual learning: a building block.…
2. *asset* Deep Residual Learning for Image Recognition > Figure 5 (56 tok): Figure 5. A deeper residual function F for ImageNet. Left: a building block (on 56×56 feature maps) as in Fig. 3 for ResNet-34. Right: a “bottleneck” building block for ResNet-50/101/152.…
3. *chunk* Deep Residual Learning for Image Recognition > 1. Introduction (493 tok): The degradation (of training accuracy) indicates that not all systems are similarly easy to optimize. Let us consider a shallower architecture and its deeper counterpart that adds more layers onto it. There exists a solu…
4. *chunk* Deep Residual Learning for Image Recognition > 3. Deep Residual Learning > 3.2. Identity Mapping by Shortcuts (460 tok): We adopt residual learning to every few stacked layers. A building block is shown in Fig. 2. Formally, in this paper we consider a building block defined as:  $$\mathbf {y} = \mathcal {F} (\mathbf {x}, \{W _ {i} \}) + \m…
5. *chunk* Deep Residual Learning for Image Recognition > 3. Deep Residual Learning > 3.2. Identity Mapping by Shortcuts (247 tok): We can also use a square matrix $W_{s}$ in Eqn.(1). But we will show by experiments that the identity mapping is sufficient for addressing the degradation problem and is economical, and thus $W_{s}$ is only used when mat…
6. *chunk* Deep Residual Learning for Image Recognition > 4. Experiments > 4.1. ImageNet Classification (412 tok): We evaluate our method on the ImageNet 2012 classification dataset [36] that consists of 1000 classes. The models are trained on the 1.28 million training images, and evaluated on the 50k validation images. We also obtai…
- image: `1512.03385:fig2` Figure 2: Figure 2. Residual learning: a building block. -> `images/page_1_image_0.jpg`
- image: `1512.03385:fig5` Figure 5: Figure 5. A deeper residual function F for ImageNet. Left: a building block (on 56×56 feature maps) as in Fig. 3 for Res -> `images/page_5_image_9.jpg`

### I03: From the LoRA paper's GPT-3 results table, how does LoRA compare with full fine-tuning?

```
intent=visual  items=6  tokens=2602  answerable=True
  - step=analyse, intent=visual, papers=['2106.09685'], years=-, kind_prior=['results', 'experiments', 'method'], section_filter=-, topic=From 's results table, how does compare with full fine-tunin, expand=neighbors
  - step=search_assets, hits=['2106.09685:tab4', '2106.09685:tab16', '2106.09685:tab8']
  - step=done, items=6, tokens=2602, coverage=0.8, papers=1
```

1. *asset* LoRA: Low-Rank Adaptation of Large Language Models > Table 4 (866 tok): Table 4: Performance of different adaptation methods on GPT-3 175B. We report the logical form validation accuracy on WikiSQL, validation accuracy on MultiNLI-matched, and Rouge-1/2/L on SAMSum. LoRA performs better than…
2. *asset* LoRA: Low-Rank Adaptation of Large Language Models > Table 16 (418 tok): Table 16: Validation accuracy of different methods on subsets of MNLI using GPT-3 175B. MNLI-n describes a subset with n training examples. We evaluate with the full validation set. LoRA performs exhibits favorable sampl…
3. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > 5 EMPIRICAL EXPERIMENTS > 5.4 GPT-2 MEDIUM/LARGE (256 tok): Having shown that LoRA can be a competitive alternative to full fine-tuning on NLU, we hope to answer if LoRA still prevails on NLG models, such as GPT-2 medium and large (Radford et al., b). We keep our setup as close a…
4. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > 5 EMPIRICAL EXPERIMENTS > 5.5 SCALING UP TO GPT-3 175B (286 tok): As a final stress test for LoRA, we scale up to GPT-3 with 175 billion parameters. Due to the high training cost, we only report the typical standard deviation for a given task over random seeds, as opposed to providing …
5. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > F ADDITIONAL EMPIRICAL EXPERIMENTS > F.3 LOW-DATA REGIME (277 tok): To evaluate the performance of different adaptation approaches in the low-data regime. we randomly sample 100, 1k and 10k training examples from the full training set of MNLI to form the low-data MNLI-n tasks. In Table 1…
6. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > G MEASURING SIMILARITY BETWEEN SUBSPACES (499 tok): In this paper we use the measure $\phi (A,B,i,j) = \psi (U_A^i,U_B^j) = \frac{\|U_A^{i\top}U_UB\|^2_F}{\min\{i,j\}}$ to measure the subspace similarity between two column orthonormal matrices $U_{A}^{i}\in\mathbb{R}^{d\t…
- image: `2106.09685:tab4` Table 4: Table 4: Performance of different adaptation methods on GPT-3 175B. We report the logical form validation accuracy on Wi -> `images/page_7_table_0.jpg`
- image: `2106.09685:tab16` Table 16: Table 16: Validation accuracy of different methods on subsets of MNLI using GPT-3 175B. MNLI-n describes a subset with n -> `images/page_22_table_2.jpg`

### I04: Show me the figure that illustrates RAPTOR's tree construction and explain it.

```
intent=visual  items=4  tokens=860  answerable=True
  - step=analyse, intent=visual, papers=['2401.18059'], years=-, kind_prior=-, section_filter=-, topic=Show me figure that illustrates 's tree construction and exp, expand=neighbors
  - step=search_assets, hits=['2401.18059:fig5', '2401.18059:fig1', '2401.18059:fig6']
  - step=done, items=4, tokens=860, coverage=1.0, papers=1
```

1. *asset* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > Figure 5 (37 tok): Figure 5: Token cost as a function of document length for QASPER, NarrativeQA, and QuALITY. RAPTOR tree construction costs scale linearly with document length for each of the datasets.…
2. *asset* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > Figure 1 (56 tok): Figure 1: Tree construction process: RAPTOR recursively clusters chunks of text based on their vector embeddings and generates text summaries of those clusters, constructing a tree from the bottom up. Nodes clustered tog…
3. *chunk* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > 1 INTRODUCTION (349 tok): To address this, we design an indexing and retrieval system that uses a tree structure to capture both high-level and low-level details about a text. As shown in Figure 1, our system, RAPTOR, clusters chunks of text, gen…
4. *chunk* RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval > A SCALABILITY AND COMPUTATIONAL EFFICIENCY OF THE TREE-BUILDING PROCESS (418 tok): To assess the computational efficiency and cost-effectiveness of RAPTOR’s tree-building process, we conducted experiments on a consumer-grade laptop, specifically an Apple M1 Mac with 16GB of RAM. These experiments aimed…
- image: `2401.18059:fig5` Figure 5: Figure 5: Token cost as a function of document length for QASPER, NarrativeQA, and QuALITY. RAPTOR tree construction cos -> `images/page_14_chart_11.jpg`
- image: `2401.18059:fig1` Figure 1: Figure 1: Tree construction process: RAPTOR recursively clusters chunks of text based on their vector embeddings and gen -> `images/page_1_image_1.jpg`

### N01: What learning-rate schedule does the Mamba paper use?

```
intent=lookup  items=15  tokens=3827  answerable=False
  - step=analyse, intent=lookup, papers=-, years=-, kind_prior=-, section_filter=-, topic=learning-rate schedule does Mamba use?, expand=neighbors
  - step=search+expand+pack, group=None, query=learning-rate schedule does Mamba use?, hits=8, expand=neighbors, items=8, overflow=0, tokens=1832, top=2010.11929#sD.3#0
  - step=coverage_check_1, coverage=0.67, missing=['mamba']
  - step=search+expand+pack, group=None, query=mamba learning-rate schedule does Mamba use?, hits=3, expand=neighbors, items=4, overflow=0, tokens=1052, top=2106.09685#sD.2#0
  - step=coverage_check_2, coverage=0.67, missing=['mamba']
  - step=search+expand+pack, group=None, query=mamba learning-rate schedule does Mamba use?, hits=3, expand=neighbors, items=3, overflow=0, tokens=943, top=2106.09685#sD.1#0
  - step=done, items=15, tokens=3827, coverage=0.67, papers=6
```

1. *chunk* An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale > 4 EXPERIMENTS > 4.2 COMPARISON TO STATE OF THE ART (424 tok): We first compare our largest models – ViT-H/14 and ViT-L/16 – to state-of-the-art CNNs from the literature. The first comparison point is Big Transfer (BiT) (Kolesnikov et al., 2020), which performs supervised transfer l…
2. *chunk* An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale > 4 EXPERIMENTS > 4.2 COMPARISON TO STATE OF THE ART (243 tok): model still took substantially less compute to pre-train than prior state of the art. However, we note that pre-training efficiency may be affected not only by the architecture choice, but also other parameters, such as …
3. *chunk* An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale > D ADDITIONAL ANALYSES > D.3 HEAD TYPE AND C L A S S TOKEN (247 tok): In order to stay as close as possible to the original Transformer model, we made use of an additional [class] token, which is taken as image representation. The output of this token is then transformed into a class predi…
4. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > D HYPERPARAMETERS USED IN EXPERIMENTS > D.1 ROBERTA (213 tok): We train using AdamW with a linear learning rate decay schedule. We sweep learning rate, number of training epochs, and batch size for LoRA. Following Liu et al. (2019), we initialize the LoRA modules to our best MNLI ch…
5. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > D HYPERPARAMETERS USED IN EXPERIMENTS > D.2 DEBERTA (173 tok): We again train using AdamW with a linear learning rate decay schedule. Following He et al. (2021), we tune learning rate, dropout probability, warm-up steps, and batch size. We use the same model sequence length used by …
6. *chunk* LoRA: Low-Rank Adaptation of Large Language Models > D HYPERPARAMETERS USED IN EXPERIMENTS > D.3 GPT-2 (124 tok): We train all of our GPT-2 models using AdamW (Loshchilov & Hutter, 2017) with a linear learning rate schedule for 5 epochs. We use the batch size, learning rate, and beam search beam size described in Li & Liang (2021). …
- notes: Not in the collection: Mamba.

### N02: What accuracy does Mistral 7B report on ImageNet?

```
intent=lookup  items=1  tokens=253  answerable=True
  - step=analyse, intent=lookup, papers=['2310.06825'], years=-, kind_prior=['results', 'experiments'], section_filter=-, topic=accuracy does report on ImageNet?, expand=neighbors
  - step=search+expand+pack, group=None, query=accuracy does report on ImageNet?, hits=1, expand=neighbors, items=1, overflow=0, tokens=253, top=2310.06825#s5.1#0
  - step=coverage_check_1, coverage=0.33, missing=['accuracy', 'imagenet']
  - step=search+expand+pack, group=None, query=accuracy imagenet accuracy does report on ImageNet?, hits=0, expand=neighbors, items=0, overflow=0, tokens=0, top=None
  - step=done, items=1, tokens=253, coverage=0.33, papers=1
```

1. *chunk* Mistral 7B > 5 Adding guardrails for front-facing applications > 5.1 System prompt to enforce guardrails (253 tok): We introduce a system prompt (see below) to guide the model to generate answers within specified guardrails, similar to the work done with Llama 2. Using this prompt allows the user to move on the Pareto front of model u…
