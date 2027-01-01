"""Run: uvicorn app.api.main:app"""
from functools import lru_cache

from fastapi import FastAPI, Query

from pakgov.core import CORPUS, Retriever, answer, read_jsonl

app = FastAPI(title="PAKGOV-RAG")


@lru_cache
def retriever():
    return Retriever(read_jsonl(CORPUS), dense=True)


@app.get("/ask")
def ask(q: str = Query(min_length=2, max_length=500)):
    r = retriever()
    found = answer(q, r.chunks, r.search(q, 5, "hybrid"))
    return {"status": "cited" if found else "insufficient evidence", "evidence": found}
