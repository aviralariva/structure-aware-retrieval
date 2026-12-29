# Figure-reading test (local Inkling, 2026-12-23)

8 images; 26 questions. I fixed each answer from the page image or the paper text before asking
(`eval/figure_reading.yaml`). Each question was asked with the image only: no caption and no surrounding text.
- Model: thinkingmachines/inkling-2-mini on the local server, reasoning effort medium.
- Sizes:
  - orig: the file the agent sends first.
  - 768: the agent's downscaled retry, used only after a timeout.
  - hires: the PDF region re-rendered with the long side at 1400 px or more. Used only for the least precise readings, because nothing was wrong.

Answers: `figure_reading_answers.jsonl`. Script: `figure_reading_run.py`. No code changes.

| Q | image | question | truth | orig | 768 | hires | verdict |
|---|---|---|---|---|---|---|---|
| C1.1 | Kraken 2 Fig 2 bars (960 px) | Kraken 2 speed | 93 Mreads/min | ≈90 (−3) | ≈95 (+2) | ≈93 (0) | approximate |
| C1.2 | | Kraken 1 memory | ≈69 GB | ≈65 (−4) | ≈70 (+1) | ≈68 (−1) | approximate |
| C1.3 | | highest viral sensitivity | Kaiju, ≈78% | Kaiju 77-78% | Kaiju ≈78% | | right |
| C1.4 | | threads used | not shown (text: 16) | says not shown | says not shown | | right |
| C2.1 | RAPTOR Fig 3 line (517 px) | collapsed-tree peak | 2000, F1 ≈59 | 2000-2050, ≈59 | same | | right |
| C2.2 | | traversal F1 at 2000 | ≈58 | ≈58 | ≈58 | | right |
| C2.3 | | which LM | not shown | says not shown | says not shown | | right |
| C3.1 | RAPTOR Fig 7 panel (278 px) | SBERT layer 0 | 81.51% | ≈81 | ≈82 | ≈81 | right (±1) |
| C3.2 | | DPR layer 1 | 21.88% | ≈22 | ≈22 | ≈22 | right |
| C3.3 | | BM25 layer 3 | not shown | says only layers 0-2 | same | | right |
| D1.1 | Transformer Fig 1 | attention blocks per decoder layer | 2, lower one masked | right | right | | right |
| D1.2 | | before softmax | Linear | Linear | Linear | | right |
| D1.3 | | N | not shown (N×) | says not shown | says not shown | | right |
| D2.1 | RAPTOR Fig 1 | node 8 children | 2, 3 | 2, 3 | 2, 3 | | right |
| D2.2 | | root layer | 9, 10 | 9, 10 | 9, 10 | | right |
| D2.3 | | clustering algorithm | not shown (text: GMM) | says not shown | says not shown | | right |
| T1.1 | ResNet Table 1 (MinerU HTML garbled) | conv4_x blocks, 101-layer | 23 | 23 | 23 | | right |
| T1.2 | | conv3_x, 50-layer | 1×1,128; 3×3,128; 1×1,512 | right (+×4) | right | | right |
| T1.3 | | FLOPs, 152-layer | 11.3×10⁹ | 11.3×10⁹ | 11.3×10⁹ | | right |
| T1.4 | | top-1 error | not shown | says not shown | says not shown | | right |
| T2.1 | Transformer Table 3 | best h in (A) | h=16, 25.8 | right | right | | right |
| T2.2 | | d_model 1024 in (C) | 4.66, 168M | right | right | | right |
| T2.3 | | big-model hours | not shown (300K steps) | says not shown | says not shown | | right |
| T3.1 | RAPTOR Table 2 | BM25 w/o, QASPER | 26.47 | 26.47 | 26.47 | | right |
| T3.2 | | DPR QuALITY gain | 1.6 | 1.6 | 1.6 | | right |
| T3.3 | | GPT-4 accuracy | not shown | says not shown | says not shown | | right |

## Results

**Accuracy at the size the agent sends.** 24 of 26 answers are exact. The other 2 are chart values read 3 and 4 units low on a 0-100 axis. Nothing was wrong.

**No invented answers.** On all 8 questions whose answer is not in the image, the model said so at both sizes. It also named what the image does show instead, for example "N×" or "300K steps".

**Tables as images can be trusted.** All 12 table answers were exact at both sizes, including arithmetic across rows (T3.2).
- This includes ResNet Table 1, which MinerU parsed into garbage (`\x1433××33,, 6644`). There the image is the only correct source.

**Reading values from charts is approximate.**
- On bars without value labels, expect an error of up to about 4 units at about 960 px.
- At the higher resolution, the same bars came out within 1 unit.
- The small 278 px panel was read to within 1 unit at every size.

**Timing.** Per question: 6-34 s at the original size, 6-76 s at 768 px. The time is mostly thinking, so it varies a lot from call to call.

**Downscaling.** The agent's 768 px retry did not hurt on this set: every answer at 768 was right or within 2 units. Most of these images are 520-1120 px, so 768 changes little.
- High resolution helped only chart values, by 1-3 units.
- Sending sharper images than MinerU's crops would only matter for chart values. Tables and diagrams were already read exactly.

## Caveats

- This is one pass per question, with the image alone.
- In the agent, the image arrives inside a long prompt with evidence text, and the model may lean on that text instead of the image.
- The chart truths for C1.2 and C2 are my own readings of the bars and lines, not printed numbers.
