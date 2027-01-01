"""Page-level evaluation of BM25, dense, hybrid and reranked retrieval."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pakgov.core import (CORPUS, MODEL, ROOT, Retriever, is_relevant, metrics,
                         read_jsonl, tokenize)

OUT = ROOT / "evaluation" / "retrieval"


def check_labels(qa, chunks):
    """List gold labels that do not match the corpus, so a human can fix them."""
    problems = []
    for q in qa:
        words = set(tokenize(q["answer"]))
        page = [c for c in chunks if is_relevant(c, q)]
        if not page:
            problems.append((q["id"], "file or page not in corpus"))
        elif q["answer"].isascii() and words:
            seen = set(tokenize(" ".join(c["text"] for c in page)))
            if len(words & seen) / len(words) < 0.6:
                problems.append((q["id"], f"answer text not found on page {q['page']}"))
    return problems


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--qa", default=str(ROOT / "data" / "eval" / "verified_qa_50.jsonl"))
    p.add_argument("--model", default=MODEL)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    chunks, qa = read_jsonl(CORPUS), read_jsonl(a.qa)
    problems = check_labels(qa, chunks)
    for item in problems:
        print("CHECK", *item)
    if a.check_only:
        return
    if problems:
        sys.exit(f"{len(problems)} gold labels need fixing before any score can be trusted.")
    r = Retriever(chunks, dense=True, model=a.model, rerank=True)
    reranker, r.reranker = r.reranker, None
    results = {}
    for name, method in [("BM25", "bm25"), ("Dense", "dense"), ("Hybrid RRF", "hybrid"),
                         ("Hybrid + reranker", "hybrid")]:
        r.reranker = reranker if "reranker" in name else None
        ranks = []
        for q in qa:
            text = q.get("question") or q.get("question_ur")
            ids = r.search(text, 10, method)
            ranks.append(next((n for n, i in enumerate(ids, 1) if is_relevant(chunks[i], q)), None))
        results[name] = metrics(ranks)
    table = ["| Retriever | R@1 | R@3 | R@5 | R@10 | MRR |", "|---|---|---|---|---|---|"]
    for name, m in results.items():
        cells = " | ".join(f"{v:.3f}" for v in [*m["recall_at_k"].values(), m["mrr"]])
        table.append(f"| {name} | {cells} |")
    text = f"Page-level, {len(qa)} questions, {len(chunks)} chunks, {a.model}\n\n" + "\n".join(table)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "FINAL_RESULTS.md").write_text(text + "\n", encoding="utf-8")
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    readme = ROOT / "README.md"
    head, rest = readme.read_text(encoding="utf-8").split("<!--RESULTS-->")[0:2]
    tail = readme.read_text(encoding="utf-8").split("<!--/RESULTS-->")[1]
    readme.write_text(f"{head}<!--RESULTS-->\n{text}\n<!--/RESULTS-->{tail}", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
