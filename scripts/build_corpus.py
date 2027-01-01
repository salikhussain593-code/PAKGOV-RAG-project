"""PDFs in data/raw/ (any subfolder) -> one page-aware corpus. Scanned pages are OCRed."""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fitz
from pakgov.core import CORPUS, ROOT, chunk_page, write_jsonl


def page_text(page):
    text = page.get_text()
    if len(text.strip()) >= 100:
        return text
    import pytesseract
    from PIL import Image
    png = page.get_pixmap(dpi=300).tobytes("png")
    return pytesseract.image_to_string(Image.open(io.BytesIO(png)), lang="eng")


def main():
    pdfs = sorted((ROOT / "data" / "raw").rglob("*.pdf"))
    if not pdfs:
        sys.exit("No PDFs found. Put your official PDFs in data/raw/ first.")
    rows, failed = [], []
    for pdf in pdfs:
        with fitz.open(pdf) as doc:
            for number, page in enumerate(doc, 1):
                try:
                    text = page_text(page)
                except Exception as error:
                    failed.append(f"{pdf.name} p.{number}: {error}")
                    continue
                for j, piece in enumerate(chunk_page(text)):
                    rows.append({"chunk_id": f"{pdf.stem}_{number}_{j}", "source_file": pdf.name,
                                 "page": number, "text": piece})
        print(f"done: {pdf.name}")
    write_jsonl(CORPUS, rows)
    print(f"{len(pdfs)} PDFs, {len(rows)} chunks -> {CORPUS}")
    if failed:
        print(f"{len(failed)} pages FAILED (is Tesseract installed?):", *failed[:10], sep="\n")


if __name__ == "__main__":
    main()
