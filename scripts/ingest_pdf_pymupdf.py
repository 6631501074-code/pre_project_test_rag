import os
import pytesseract
import re
import json
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import fitz  # PyMuPDF
from rapidfuzz import fuzz

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"

RAW_DIR = Path("data/raw")
OUT_PAGES_DIR = Path("data/processed/pages")
OUT_DOCS_DIR = Path("data/processed/docs")

OUT_PAGES_DIR.mkdir(parents=True, exist_ok=True)
OUT_DOCS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------
# Text cleaning (ไทย/ทั่วไป)
# ---------------------------
def normalize_text(text: str) -> str:
    if not text:
        return ""
    # normalize line breaks
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # remove excessive whitespace
    text = re.sub(r"[ \t]+", " ", text)
    # fix too many newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # trim lines
    text = "\n".join([ln.strip() for ln in text.split("\n")])
    text = text.strip()
    return text

def strip_repeating_header_footer(page_text: str, header: str, footer: str) -> str:
    t = page_text
    # remove header if exists near top
    if header and t.startswith(header):
        t = t[len(header):].lstrip("\n ").lstrip()
    # remove footer if exists near bottom
    if footer and t.endswith(footer):
        t = t[: -len(footer)].rstrip("\n ").rstrip()
    return t

def pick_repeating_line(candidates):
    """
    candidates: list[str] of first-line/last-line across pages
    returns the most common-ish line if it repeats enough
    """
    # Count exact matches first
    freq = {}
    for c in candidates:
        c2 = c.strip()
        if not c2:
            continue
        freq[c2] = freq.get(c2, 0) + 1
    if not freq:
        return ""

    # choose the most frequent
    best_line, best_count = max(freq.items(), key=lambda x: x[1])

    # heuristic: must repeat on >= 30% pages and length not too long
    total = len(candidates)
    if best_count >= max(3, int(total * 0.3)) and len(best_line) <= 180:
        return best_line
    return ""

def get_first_nonempty_line(text: str) -> str:
    for ln in text.split("\n"):
        s = ln.strip()
        if s:
            return s
    return ""

def get_last_nonempty_line(text: str) -> str:
    for ln in reversed(text.split("\n")):
        s = ln.strip()
        if s:
            return s
    return ""

def infer_effective_date(text: str) -> str:
    """
    พยายามดึงวันที่แบบง่าย ๆ (ไทย/สากล) จากหน้าแรกๆ
    คืนค่าเป็น string เดิมที่เจอ หรือ "" ถ้าไม่เจอ
    """
    # ตัวอย่างแพทเทิร์น: 1 มกราคม 2566, 01/01/2024, 2024-01-01
    patterns = [
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b",
        r"\b\d{4}-\d{1,2}-\d{1,2}\b",
        r"\b\d{1,2}\s+(มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)\s+\d{2,4}\b",
        r"\bพ\.ศ\.\s*\d{4}\b",
        r"\bค\.ศ\.\s*\d{4}\b",
    ]
    for p in patterns:
        m = re.search(p, text)
        if m:
            return m.group(0)
    return ""

def ocr_page(page, lang="tha+eng", dpi=600, crop_ratio=(0.20, 0.52)):
    import io
    from PIL import Image
    import pytesseract

    pix = page.get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png")))

    w, h = img.size
    if crop_ratio:
        top, bottom = crop_ratio
        crop = img.crop((0, int(h * top), w, int(h * bottom)))
    else:
        crop = img

    config = "--oem 1 --psm 6"
    text = pytesseract.image_to_string(crop, lang=lang, config=config)
    return (text or "").strip()




def extract_pdf(pdf_path: Path):
    doc = fitz.open(pdf_path)
    doc_title = (doc.metadata.get("title") or pdf_path.stem).strip()

    page_texts_raw = []

    for i in range(len(doc)):
        page = doc.load_page(i)

        # 1) อ่าน text layer
        text = (page.get_text("text") or "").strip()

        # 2) ถ้าไม่มี text → OCR
        used_ocr = False
        if len(text) < 20:
            # try full-page OCR to catch cover/title pages
            text = ocr_page(page, lang="tha+eng", dpi=600, crop_ratio=None)
            used_ocr = True

        text = normalize_text(text)
        print(f"page {i+1}: {'OCR' if used_ocr else 'TEXT'} len={len(text)}")
        page_texts_raw.append(text)



    # detect repeating header/footer (simple but useful)
    first_lines = [get_first_nonempty_line(t) for t in page_texts_raw]
    last_lines = [get_last_nonempty_line(t) for t in page_texts_raw]

    header = pick_repeating_line(first_lines)
    footer = pick_repeating_line(last_lines)

    # If header/footer are "similar but not exact", optional: fuzzy check
    # (we keep it simple; exact is often enough in Thai PDFs)

    pages_out = []
    for i, raw_text in enumerate(page_texts_raw, start=1):
        cleaned = strip_repeating_header_footer(raw_text, header, footer)
        cleaned = normalize_text(cleaned)

        meta = {
            "doc_title": doc_title,
            "doc_type": "pdf",
            "effective_date": "",  # filled below
            "source_path": str(pdf_path.as_posix()),
            "page": i,
            "extracted_at": datetime.now().isoformat(timespec="seconds"),
        }

        pages_out.append({
            "id": f"{pdf_path.stem}::p{i}",
            "text": cleaned,
            "metadata": meta
        })

    # infer effective date from first ~2 pages
    first_text = "\n\n".join([p["text"] for p in pages_out[:2]])
    eff = infer_effective_date(first_text)
    for p in pages_out:
        p["metadata"]["effective_date"] = eff

    # write outputs
    # 1) pages jsonl
    out_pages = OUT_PAGES_DIR / f"{pdf_path.stem}.pages.jsonl"
    with out_pages.open("w", encoding="utf-8") as f:
        for row in pages_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 2) doc json summary
    out_doc = OUT_DOCS_DIR / f"{pdf_path.stem}.doc.json"
    doc_summary = {
        "doc_title": doc_title,
        "doc_type": "pdf",
        "effective_date": eff,
        "source_path": str(pdf_path.as_posix()),
        "num_pages": len(pages_out),
        "header_removed": header,
        "footer_removed": footer
    }
    out_doc.write_text(json.dumps(doc_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return out_pages, out_doc

def main():
    pdf_files = sorted([p for p in RAW_DIR.glob("*.pdf")])
    if not pdf_files:
        print("ไม่พบไฟล์ PDF ใน data/raw/")
        return

    for pdf in tqdm(pdf_files, desc="Ingest PDFs"):
        try:
            out_pages, out_doc = extract_pdf(pdf)
            print(f"\n✅ {pdf.name}")
            print(f"   - Pages: {out_pages}")
            print(f"   - Doc:   {out_doc}")
        except Exception as e:
            print(f"\n❌ {pdf.name} error: {e}")

if __name__ == "__main__":
    main()

