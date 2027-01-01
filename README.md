# PAKGOV-RAG

**Urdu and English retrieval over Pakistani government and legal documents, with page citations.**

By [Salik Hussain](https://github.com/salikhussain593-code) · [salikhussain71@gmail.com](mailto:salikhussain71@gmail.com) · MIT License

![tests](https://github.com/salikhussain593-code/PAKGOV-RAG-project/actions/workflows/ci.yml/badge.svg)

## What it does
- Reads PDFs page by page, with OCR for scanned pages.
- Splits text at article headings and keeps the file name and page number.
- Searches with BM25, multilingual embeddings, RRF fusion and an optional reranker.
- Returns extracted sentences from up to 3 sources, or says the evidence is insufficient.

## Results
<!--RESULTS-->
Being re-measured. Earlier figures were withdrawn because the scoring matched the file name instead of the page.
<!--/RESULTS-->

## Run it
```bash
pip install -r requirements.txt
# put official PDFs in data/raw/ (install Tesseract for scanned pages)
python scripts/build_corpus.py
python app/eval/evaluate.py --check-only   # find wrong gold labels
python app/eval/evaluate.py                # writes results into this README
streamlit run app/demo/app.py
uvicorn app.api.main:app
pytest -q
```

Try another embedding model: `python app/eval/evaluate.py --model intfloat/multilingual-e5-base`

## Layout
| Path | Purpose |
|---|---|
| `pakgov/core.py` | cleaning, chunking, retrieval, metrics, answers |
| `scripts/build_corpus.py` | ingestion and OCR |
| `app/` | demo, API, evaluation |
| `tests/` | unit tests |
| `paper/draft.md` | write-up in progress |

## Limitations
- The evaluation set has 50 questions, almost all on the Constitution.
- Refusal uses word overlap, so an Urdu question about English text may be refused.
- Answers are extracted sentences, not legal advice.

## Roadmap
- [ ] Verify all gold page labels and publish page-level results
- [ ] Larger evaluation set, including Senate documents
- [ ] Public demo
- [ ] Finish the write-up
