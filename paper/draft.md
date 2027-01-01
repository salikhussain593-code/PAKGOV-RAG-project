# Urdu-English retrieval over Pakistani legal documents (DRAFT)

Author: Salik Hussain

## Question
How well do lexical, dense, hybrid and reranked retrieval find the correct page for English, Urdu and mixed queries?

## Method
Page-aware, article-split chunks; BM25; multilingual MiniLM; RRF (k=60); cross-encoder reranker; Recall@k and MRR at page level.

## Results
Not yet measured. Paste evaluation/retrieval/FINAL_RESULTS.md here after running it.

## Limitations
Small question set; one main document; labels need a second checker.
