# RAG + Episodic Memory for Dialogue

A benchmark comparing 6 retrieval strategies for dialogue response retrieval, with an Ebbinghaus forgetting-curve memory model layered on top. Run on the DailyDialog + PersonaChat datasets.

## The problem

Standard retrieval for dialogue agents treats all past utterances equally. This project asks: what if we weight retrieved memories by how strongly they'd be retained — modeled after human forgetting dynamics?

## Strategies compared

| Strategy | Description |
|---|---|
| Random Baseline | Sanity check |
| BM25 | Sparse keyword retrieval |
| Dense (Bi-encoder) | `all-MiniLM-L6-v2` sentence embeddings + FAISS |
| Hybrid (BM25 + Dense) | Reciprocal rank fusion, α=0.5 |
| Cross-Encoder Rerank | Dense candidates re-ranked by `ms-marco-MiniLM-L-6-v2` |
| **Memory-Augmented (Ours)** | Cross-encoder + Ebbinghaus strength filter |

## Results (500 validation pairs)

```
Strategy                        MRR     P@5   NDCG@10   R@5    Lat(ms)
---------------------------------------------------------------------
Random Baseline               0.0552  0.0196   0.0769  0.0880      1.3
BM25                          0.2520  0.1576   0.2820  0.3480    757.4
Dense (Bi-encoder)            0.3116  0.2260   0.3352  0.3860     16.0
Hybrid (BM25+Dense)           0.3076  0.2192   0.3462  0.3900    772.5
Cross-Encoder Rerank          0.2555  0.1920   0.3035  0.3440     41.2
Memory-Augmented (Ours)       0.2577  0.2056   0.3118  0.3600     34.4
```

Dense bi-encoder achieves best MRR (0.3116); Hybrid achieves best NDCG@10 (0.3462). Memory-augmented trades a small MRR drop for 2× latency improvement over BM25 while maintaining cross-encoder quality.

## Dataset

- **DailyDialog** — 10,875 train dialogues, 74,571 utterances indexed
- **PersonaChat** — 8,939 persona profiles
- Validation: 5,936 non-circular (context → next-turn) pairs

## Memory model

Importance scores are derived from utterance lexical diversity. Memory strength at time *t* follows:

```
R(t) = exp(-0.05 / importance × t)
```

Utterances with strength < 0.5 and importance < 1.5 are filtered before cross-encoder re-ranking. 83.4% of episodes remain above threshold at t=5 min.

## Figures generated

12 figures: dataset statistics, forgetting curves, train/val distribution, MRR/BLEU bars, Precision/Recall@K, NDCG@K, ablation, latency trade-off, emotion/act stratified, violin distributions, radar chart, memory scatter.

## Stack

`faiss-cpu` · `sentence-transformers` · `rank-bm25` · `nltk` · `pandas` · `matplotlib`
