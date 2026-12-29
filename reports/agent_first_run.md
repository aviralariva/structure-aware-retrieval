# Agent first real-LLM run — 2026-12-09

Server: LM Studio / Bionic on the Mac, `http://localhost:1235/v1` (OpenAI-compatible).
Models listed: `qwen3-vl-8b-instruct`, `text-embedding-qwen3-embedding-0.6b` (also present: `thinkingmachines/inkling-2-mini`,
`text-embedding-nomic-embed-text-v1.5`, `glm-5.3-flash-maya`, `phonon-40m-multilingual`). Nothing was loaded at start;
both models loaded JIT on first call (no `lms load` needed). Qwen3-VL loaded with 262144 context, parallel 4.

`.env` (from `mac.env.example`): `LLM_BASE_URL=EMBED_BASE_URL=http://localhost:1235/v1`,
`LLM_SERVED_NAME=qwen3-vl-8b-instruct`, `EMBED_SERVED_NAME=text-embedding-qwen3-embedding-0.6b`, `EMBED_DIM=1024`.

Python: reused `.venv` (Python 3.11.15, the MinerU venv); `pip install -e ".[dev]"` only added packages
(langgraph 1.3.0, langchain-openai 1.8.8, langchain-core 1.9.3, qdrant-client, pytest 9.2…), no upgrades/downgrades.
`pytest -q`: 18 passed before changes, 19 passed after (one new test).

## Smoke tests

| test | result |
|---|---|
| embeddings `/v1/embeddings` | PASS, dim 1024 |
| tool calling `bind_tools(...).invoke` | PASS, real `tool_calls` (`get_weather(city="Paris")`), not text in content |
| structured output, default method (`json_schema` in langchain-openai 1.x) | PASS |
| structured output, `method="json_schema"` | PASS (note: on one run it added 6 authors not in the prompt — memory leakage) |
| structured output, `method="function_calling"` | FAIL: `400 Invalid tool_choice type: 'object'. Supported string values: none, auto, required` — LM Studio rejects forced tool_choice. Graph uses the default, so not a problem. |
| image (base64 `image_url`, `1512.03385/images/page_0_chart_11.jpg`) | PASS — described the ResNet 20 vs 56-layer training-error chart (its interpretation "generalizes better" is wrong; the paper's point is degradation) |

The first `ask.py` run also embedded the corpus once (~1 min) into `data/store/records/cache/emb_*.npy`; later runs reuse it.

## Summary of runs (`--budget 6000`, `--rounds 3`)

| case | type | wall time | rounds (critic passes) | tool calls | evidence | outcome |
|---|---|---|---|---|---|---|
| F01 | factual | 190 s (incl. ~60 s one-time embedding cache) | 1 | 5 (sequential) | E1 chunk, 77 tok | correct: 8 heads, d_model 512, d_k=d_v=64 |
| C01 v1 (before fix) | comparison | 102 s | 3 (hit max) | 13 | 3 sections, **7545 tok > 6000 budget** | answer good, but budget overrun and critic looped 3× claiming Contriever missing |
| I01 | figure | 32 s | 1 | 2 | E1 Figure 1 + image | mostly correct; image reached composer (images=1). Error: lists decoder FFN before encoder-decoder attention |
| C01 v2 (after fix) | comparison | 75 s | 1 | 10 | 2 sections + 1 summary, 5719 tok | good, within budget; one wrong claim ("DPR and Contriever use early interaction") and omits Contriever's unsupervised contrastive pre-training |

## Problems found and fixes

1. **Budget overrun with parallel tool calls (C9).** The researcher issued three `get_section` calls in one turn; each
   checked `_remaining(state)` against the same pre-batch state, so all three passed and the ledger reached 7545/6000.
   Every later evidence call was then refused (round 2 added nothing). **Fix** (`src/sar/agent/graph.py`, ledger node):
   store artifacts in order and skip any that no longer fit, and tell the researcher in the stub what was not stored.
   In v2 the model reacted by calling `summarize` on the dropped Contriever section.
2. **Critic did not know "Unsupervised Dense Information Retrieval with Contrastive Learning" is Contriever.**
   It kept saying Contriever was missing, wasting 2 rounds. **Fix**: evidence items carry the paper's catalog aliases
   (`src/sar/agent/tools.py`, `ev()`), `_ledger_view` prints `paper <doc_id> aka <aliases>`, and `list_papers` returns aliases.
3. New test `tests/test_agent.py::test_parallel_sections_respect_budget`.

### Diff

```diff
--- src/sar/agent/graph.py (before)
+++ src/sar/agent/graph.py
@@ _ledger_view
-        lines.append(f"[{e['id']}] ({e['kind']}, {e['tokens']} tok) {e['breadcrumb']}{img}\n{body}")
+        paper = f"paper {e.get('doc_id', '?')}" + (f" aka {', '.join(e['aliases'])}" if e.get("aliases") else "")
+        lines.append(f"[{e['id']}] ({e['kind']}, {e['tokens']} tok; {paper}) {e['breadcrumb']}{img}\n{body}")
@@ ledger node
+        budget = state["budget"]["context_tokens"]
         for m in reversed(tail):
             arts = m.artifact or []
             if arts:
-                ids = []
+                ids, over = [], []
                 for a in arts:
+                    # C9 enforced here too: parallel tool calls each see the same remaining budget,
+                    # so drop anything that no longer fits once earlier calls of this batch are stored.
+                    if used + a["tokens"] > budget:
+                        over.append(f"{a['breadcrumb'][-70:]} ({a['tokens']} tok)")
+                        continue
                     n += 1
@@
-                stub = f"{m.content}. Stored as evidence: " + "; ".join(ids)
+                stub = f"{m.content}. Stored as evidence: " + ("; ".join(ids) or "none")
+                if over:
+                    stub += (f". NOT stored (C9, over budget {budget}): " + "; ".join(over) +
+                             ". Use summarize or get_chunks for these.")

--- src/sar/agent/tools.py (before)
+++ src/sar/agent/tools.py
     aliases = _load_aliases(corpus)
+    doc_aliases: dict[str, list[str]] = {}          # doc_id -> short names ("contriever", "dpr") for the critic
+    for a, d in aliases.items():
+        if a != corpus.documents[d]["title"].lower() and len(a) <= 40:
+            doc_aliases.setdefault(d, []).append(a)
     def ev(...):
-        return {"kind": kind, "ref": ref, "doc_id": doc_id, "breadcrumb": breadcrumb, "text": text,
+        return {"kind": kind, "ref": ref, "doc_id": doc_id, "aliases": doc_aliases.get(doc_id, []),
+                "breadcrumb": breadcrumb, "text": text,
@@ list_papers
-                out.append({"doc_id": d, "title": doc["title"], "year": y, ...
+                out.append({"doc_id": d, "title": doc["title"], "aliases": doc_aliases.get(d, []), "year": y, ...
```

## Open problems

- Researcher mostly issues one tool call per turn on single-paper questions (F01: 5 sequential LLM turns for a 1-chunk
  fact); each turn re-sends the whole conversation. Latency is dominated by these turns (~20–30 s each on 8B locally).
- Factual slips by the 8B composer (I01 decoder order, C01 "early interaction"); no verifier pass checks claims vs evidence.
- `method="function_calling"` structured output is unusable on LM Studio; keep the default json_schema.
- Trace lines are truncated to 300 chars by `ask.py`; tool arguments are not in the trace (only tool names).
- Only 3 of 25 eval cases run; no automatic scoring against `must_include` yet.

## Full outputs

### F01

`python scripts/ask.py "How many attention heads and what model dimension does the base Transformer use?" --trace`

```text
The base Transformer uses $ h = 8 $ attention heads and a model dimension where $ d_{model} = 512 $, since each head has $ d_k = d_v = d_{model}/h = 64 $ [E1]. 

Thus, the number of attention heads is **8**, and the model dimension is **512**.

Sources:
  [E1] Attention Is All You Need > 3 Model Architecture > 3.2 Attention > 3.2.2 Multi-Head Attention

Trace:
  {"node": "planner", "strategy": "lookup", "sub_questions": ["What are the number of attention heads in the base Transformer?", "What is the model dimension (hidden size) of the base Transformer?"], "target_papers": [], "needs_image": false, "notes": "This question refers to standard architectural pa
  {"node": "researcher", "round": 0, "tool_calls": ["list_papers"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 0}
  {"node": "researcher", "round": 0, "tool_calls": ["get_outline"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 0}
  {"node": "researcher", "round": 0, "tool_calls": ["search_sections"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 0}
  {"node": "researcher", "round": 0, "tool_calls": ["search_chunks"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 0}
  {"node": "researcher", "round": 0, "tool_calls": ["get_chunks"], "note": ""}
  {"node": "ledger", "added": ["E1"], "tokens_used": 77}
  {"node": "researcher", "round": 0, "tool_calls": [], "note": "The base Transformer uses **8 attention heads** and a model dimension of **512**.\n\nEvidence:\n- [E1]: \"In this work we employ $h = 8$ parallel attention layers, or heads. For each of these we use $d_{k"}
  {"node": "critic", "sufficient": true, "missing": [], "dropped": []}
  {"node": "composer", "cited": ["E1"], "removed_unknown": [], "images": 0, "context_tokens": 77}
real 190.09
user 6.70
sys 0.48
```

### C01

`python scripts/ask.py "Compare how DPR, ColBERT and Contriever represent queries and documents." --trace`

```text
DPR represents queries and documents using two independent BERT-based encoders, where each produces a fixed-size vector (d=768) via the [CLS] token representation. The similarity is computed as an inner product between query and passage vectors, which is optimized during training to rank relevant passages higher than irrelevant ones [E1].

ColBERT represents queries and documents using BERT-based encoders with contextualized embeddings for each token in a bag-of-embeddings format. Query tokens are augmented with masked tokens ([mask]) to allow BERT to learn query expansion, while document tokens are filtered (e.g., punctuation removed). The relevance score is computed via late interaction: the maximum cosine similarity between each query term and all document terms, summed across all query terms [E2].

Contriever represents queries and documents using a single transformer network $f_{\theta}$ to encode both independently. The representation for each is obtained by averaging hidden states from the last layer. The relevance score is computed as the dot product between query and document representations [E3]. Contriever also uses contrastive learning with positive pairs generated via data augmentations (e.g., Inverse Cloze Task) and negatives sampled either within a batch or across batches using MoCo-style momentum encoders.

In summary:
- DPR: Two independent BERT encoders, inner product similarity.
- ColBERT: BERT-based contextualized embeddings, late interaction with MaxSim scoring.
- Contriever: Single transformer encoder for both, dot-product similarity via contrastive learning.

Sources:
  [E1] Dense Passage Retrieval for Open-Domain Question Answering > 3 Dense Passage Retriever (DPR)
  [E2] ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT > 3 COLBERT
  [E3] Unsupervised Dense Information Retrieval with Contrastive Learning > 3 Method

Trace:
  {"node": "planner", "strategy": "compare", "sub_questions": ["How does DPR represent queries and documents?", "How does ColBERT represent queries and documents?", "How does Contriever represent queries and documents?"], "target_papers": [], "needs_image": false, "notes": "Since the question asks for
  {"node": "researcher", "round": 0, "tool_calls": ["list_papers", "list_papers", "list_papers"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 0}
  {"node": "researcher", "round": 0, "tool_calls": ["get_outline", "get_outline", "get_outline"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 0}
  {"node": "researcher", "round": 0, "tool_calls": ["get_section", "get_section", "get_section"], "note": ""}
  {"node": "ledger", "added": ["E1", "E2", "E3"], "tokens_used": 7545}
  {"node": "researcher", "round": 0, "tool_calls": [], "note": "The comparison of how DPR, ColBERT, and Contriever represent queries and documents is as follows:\n\n- **DPR (Dense Passage Retrieval)**: As described in its paper [E1], DPR uses a two-tower architectur"}
  {"node": "critic", "sufficient": false, "missing": ["Contriever is not addressed in the ledger. The only evidence provided (E3) discusses unsupervised dense retrieval with contrastive learning, which is a general method and not specific to Contriever."], "dropped": []}
  {"node": "researcher", "round": 1, "tool_calls": ["search_chunks"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 7545}
  {"node": "researcher", "round": 1, "tool_calls": ["get_chunks"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 7545}
  {"node": "researcher", "round": 1, "tool_calls": ["get_section"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 7545}
  {"node": "researcher", "round": 1, "tool_calls": ["summarize"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 7545}
  {"node": "researcher", "round": 1, "tool_calls": [], "note": "The comparison of how DPR, ColBERT, and Contriever represent queries and documents is as follows:\n\n- **DPR (Dense Passage Retrieval)**: As described in its paper [E1], DPR uses a two-tower architectur"}
  {"node": "critic", "sufficient": false, "missing": ["Contriever is not addressed in the ledger. The only evidence provided (E3) discusses unsupervised dense retrieval with contrastive learning, which is a general method and does not specifically describe Contriever\u2019s query/document representati
  {"node": "researcher", "round": 2, "tool_calls": [], "note": "The question requires comparing how DPR, ColBERT, and Contriever represent queries and documents. While evidence exists for DPR [E1] and ColBERT [E2], there is no specific information in the ledger ab"}
  {"node": "critic", "sufficient": false, "missing": ["Contriever is not addressed in the ledger. The only evidence provided (E3) discusses unsupervised dense retrieval with contrastive learning, which is a general method and does not specifically describe Contriever\u2019s query/document representati
  {"node": "composer", "cited": ["E1", "E2", "E3"], "removed_unknown": [], "images": 0, "context_tokens": 7545}
real 101.96
user 1.97
sys 0.34
```

### I01

`python scripts/ask.py "Describe the Transformer architecture figure: what is on the encoder side and what is on the decoder side?" --trace`

```text
The Transformer architecture in Figure 1 consists of two main components: an encoder (left) and a decoder (right).

On the **encoder side**:
- It begins with "Input Embedding" which takes the input tokens.
- Positional Encoding is added to the embedded inputs to provide information about token order.
- The encoder contains N identical layers, each composed of two main sub-layers: Multi-Head Attention followed by a Feed Forward network. Both sub-layers are connected via Add & Norm operations.

On the **decoder side**:
- It begins with "Output Embedding" which takes the target tokens (shifted right for autoregressive generation).
- Positional Encoding is also added to these output embeddings.
- The decoder contains N identical layers, each composed of three sub-layers: Masked Multi-Head Attention (to prevent future token leakage), a Feed Forward network, and another Multi-Head Attention layer that attends to the encoder's outputs. All sub-layers are connected via Add & Norm operations.
- Finally, the output from the decoder is passed through a Linear layer followed by Softmax to produce "Output Probabilities".

This structure enables the Transformer to process input sequences and generate output sequences using self-attention mechanisms in both encoder and decoder components [E1].

Sources:
  [E1] Attention Is All You Need > Figure 1

Trace:
  {"node": "planner", "strategy": "locate", "sub_questions": ["What components are shown on the encoder side of the Transformer architecture figure?", "What components are shown on the decoder side of the Transformer architecture figure?"], "target_papers": [], "needs_image": true, "notes": "Since thi
  {"node": "researcher", "round": 0, "tool_calls": ["search_assets"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 0}
  {"node": "researcher", "round": 0, "tool_calls": ["get_figure"], "note": ""}
  {"node": "ledger", "added": ["E1"], "tokens_used": 9}
  {"node": "researcher", "round": 0, "tool_calls": [], "note": "The Transformer architecture figure (E1) shows the encoder and decoder components clearly:\n\n- **Encoder Side**: The encoder consists of a stack of identical layers. Each layer includes two sub-layers:"}
  {"node": "critic", "sufficient": true, "missing": [], "dropped": []}
  {"node": "composer", "cited": ["E1"], "removed_unknown": [], "images": 1, "context_tokens": 9}
real 32.31
user 1.77
sys 0.27
```

### C01_v2

`python scripts/ask.py "Compare how DPR, ColBERT and Contriever represent queries and documents." --trace`

```text
DPR represents queries and documents using two independent BERT (base, uncased) encoders, taking the [CLS] token representation as output for both; query embeddings are computed at run-time while document embeddings are pre-computed offline via FAISS indexing, with similarity measured by dot product of vectors [E1].

ColBERT uses a single shared BERT model for both queries and documents, but employs contextualized late interaction: each token in the query or document is encoded into a bag of embeddings (via BERT), which are then normalized. Relevance scores are computed via MaxSim — summing maximum cosine similarities between query and document term embeddings — enabling efficient pruning during retrieval [E2].

Contriever uses a bi-encoder architecture with a single transformer model $f_{\theta}$ (BERT base uncased) to encode both queries and documents independently; representations are obtained by averaging final-layer hidden states, and relevance is computed as the dot product of these averaged vectors. This avoids re-encoding documents for every query, enabling scalability [E3].

In summary:
- DPR: Two independent BERT encoders → [CLS] token output → dot product similarity.
- ColBERT: Shared BERT encoder with late interaction (MaxSim) → contextualized term embeddings → sum of max similarities.
- Contriever: Single shared BERT encoder → average final-layer states → dot product similarity.

All three use BERT-based encoders, but differ in architecture (DPR and Contriever use early interaction; ColBERT uses late interaction), representation aggregation (CLS token vs. averaging hidden states), and scoring mechanisms (dot product vs. MaxSim).

Sources:
  [E1] Dense Passage Retrieval for Open-Domain Question Answering > 3 Dense Passage Retriever (DPR)
  [E2] ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT > 3 COLBERT
  [E3] Unsupervised Dense Information Retrieval with Contrastive Learning > 3 Method

Trace:
  {"node": "planner", "strategy": "compare", "sub_questions": ["How does DPR represent queries and documents?", "How does ColBERT represent queries and documents?", "How does Contriever represent queries and documents?"], "target_papers": [], "needs_image": false, "notes": "Since the question asks for
  {"node": "researcher", "round": 0, "tool_calls": ["list_papers", "list_papers", "list_papers"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 0}
  {"node": "researcher", "round": 0, "tool_calls": ["get_outline", "get_outline", "get_outline"], "note": ""}
  {"node": "ledger", "added": [], "tokens_used": 0}
  {"node": "researcher", "round": 0, "tool_calls": ["get_section", "get_section", "get_section"], "note": ""}
  {"node": "ledger", "added": ["E1", "E2"], "tokens_used": 5344}
  {"node": "researcher", "round": 0, "tool_calls": ["summarize"], "note": ""}
  {"node": "ledger", "added": ["E3"], "tokens_used": 5719}
  {"node": "researcher", "round": 0, "tool_calls": [], "note": "DPR represents queries and documents using dense embeddings learned through a contrastive learning framework. The model encodes both queries and passages into continuous vector spaces, enabling effici"}
  {"node": "critic", "sufficient": true, "missing": [], "dropped": []}
  {"node": "composer", "cited": ["E1", "E2", "E3"], "removed_unknown": [], "images": 0, "context_tokens": 5719}
real 74.84
user 1.86
sys 0.30
```
