"""Shared logic: cleaning, chunking, retrieval, metrics and cited extraction."""
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "processed" / "corpus.jsonl"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MARKS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
ARTICLE = re.compile(r"(?m)^(?=\s*\d{1,3}[A-Z]?\.\s+[A-Z])")


def clean(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def tokenize(text):
    return re.findall(r"\w+", MARKS.sub("", unicodedata.normalize("NFC", text)).lower())


def chunk_page(text, size=1000, overlap=200):
    """Split at article/section headings first, then by size."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be smaller than size")
    out = []
    for part in ARTICLE.split(clean(text)):
        start = 0
        while start < len(part):
            piece = part[start:start + size].strip()
            if len(piece) >= 30:
                out.append(piece)
            if start + size >= len(part):
                break
            start += size - overlap
    return out


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self, chunks, dense=False, model=MODEL, rerank=False):
        from rank_bm25 import BM25Okapi
        if not chunks:
            raise ValueError("Corpus is empty. Run: python scripts/build_corpus.py")
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) or ["_"] for c in chunks])
        self.model = self.vectors = self.reranker = None
        if dense:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model)
            self.vectors = self.model.encode(
                [c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True)
        if rerank:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(RERANKER)

    def search(self, query, k=5, method="bm25", depth=50):
        rankings = []
        if method in ("bm25", "hybrid"):
            words = set(tokenize(query))
            scores = self.bm25.get_scores(tokenize(query))
            hits = [i for i in range(len(self.chunks)) if words & set(self.bm25.doc_freqs[i])]
            rankings.append(sorted(hits, key=lambda i: -scores[i])[:depth])
        if method in ("dense", "hybrid"):
            if self.vectors is None:
                raise ValueError("Create the Retriever with dense=True")
            sims = self.vectors @ self.model.encode([query], normalize_embeddings=True)[0]
            rankings.append([int(i) for i in (-sims).argsort()[:depth]])
        ids = rrf(rankings)
        if self.reranker and ids:
            top = ids[:20]
            s = self.reranker.predict([(query, self.chunks[i]["text"]) for i in top])
            ids = [i for _, i in sorted(zip(s, top), key=lambda p: -p[0])] + ids[20:]
        return ids[:k]


def is_relevant(chunk, gold):
    """Same document AND same page. The file name alone never counts."""
    return chunk["source_file"] == gold["source_file"] and int(chunk["page"]) == int(gold["page"])


def metrics(ranks, ks=(1, 3, 5, 10)):
    n = len(ranks) or 1
    return {"total": len(ranks),
            "recall_at_k": {str(k): sum(1 for r in ranks if r and r <= k) / n for k in ks},
            "mrr": sum(1 / r for r in ranks if r) / n}


def answer(query, chunks, ids, min_overlap=0.34, max_sources=3):
    """Extractive answer from several sources; refuses when word overlap is weak."""
    words = {w for w in tokenize(query) if len(w) > 2}
    found = []
    for i in ids[:max_sources]:
        c = chunks[i]
        sentences = re.split(r"(?<=[.!?۔])\s+|\n", c["text"])
        best = max(sentences, key=lambda s: len(words & set(tokenize(s))))
        score = len(words & set(tokenize(best))) / (len(words) or 1)
        if score >= min_overlap:
            found.append({"text": best.strip(), "source": c["source_file"], "page": c["page"]})
    return found
