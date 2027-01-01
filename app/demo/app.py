import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import streamlit as st
from pakgov.core import CORPUS, Retriever, answer, read_jsonl

st.set_page_config(page_title="PAKGOV-RAG", layout="wide")
st.title("PAKGOV-RAG")
st.caption("Urdu and English search over Pakistani government documents. Extracted text only.")


@st.cache_resource(show_spinner="Loading corpus and models...")
def load():
    return Retriever(read_jsonl(CORPUS), dense=True)


if not CORPUS.exists():
    st.error("No corpus yet. Run: python scripts/build_corpus.py")
    st.stop()
r = load()
k = st.sidebar.slider("Results", 1, 10, 5)
q = st.text_input("Ask a question (English or اردو)")
if q:
    ids = r.search(q, k, "hybrid")
    found = answer(q, r.chunks, ids)
    if not found:
        st.warning("Insufficient evidence (word-overlap rule; cross-language questions may be refused).")
    for n, item in enumerate(found, 1):
        st.write(f"{item['text']} [{n}]")
        st.caption(f"[{n}] {item['source']}, page {item['page']}")
    for i in ids:
        c = r.chunks[i]
        with st.expander(f"{c['source_file']} | page {c['page']}"):
            st.write(c["text"])
