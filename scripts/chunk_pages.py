import json
import re
from pathlib import Path
from collections import Counter

PAGES_DIR = Path("data/processed/pages")
CHUNKS_DIR = Path("data/processed/chunks")
CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

# ปรับได้
TARGET_CHARS = 900
MAX_CHARS = 1400
MIN_CHARS = 200
JOIN_WITH = "\n\n"

def normalize_ws(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_paragraphs(text: str):
    """
    แยกเป็นย่อหน้า: ใช้บรรทัดว่างเป็นตัวคั่น
    """
    text = normalize_ws(text)
    if not text:
        return []
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]

def hard_split(text: str, max_chars: int):
    """
    ถ้ายาวเกิน: ตัดเป็นช่วงๆ แบบไม่ซับซ้อน
    """
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    out = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        out.append(text[start:end].strip())
        start = end
    return [x for x in out if x]

def load_pages_jsonl(path: Path):
    pages = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            pages.append(obj)
    # sort by page just in case
    pages.sort(key=lambda x: x.get("metadata", {}).get("page", 0))
    return pages

def chunk_document(pages, doc_stem: str):
    """
    สร้าง chunks จาก pages (list of {id,text,metadata})
    """
    chunks = []
    chunk_text_parts = []
    page_start = None
    page_end = None
    methods = Counter()

    def flush_chunk():
        nonlocal chunk_text_parts, page_start, page_end, methods
        if not chunk_text_parts:
            return
        full_text = normalize_ws(JOIN_WITH.join(chunk_text_parts))
        chunk_text_parts = []

        if len(full_text) < MIN_CHARS:
            # ทิ้ง noise
            page_start = None
            page_end = None
            methods = Counter()
            return

        # ถ้ายาวเกิน ให้ hard split
        pieces = hard_split(full_text, MAX_CHARS)

        for piece in pieces:
            if len(piece) < MIN_CHARS:
                continue
            chunk_index = len(chunks)
            meta0 = pages[0].get("metadata", {}) if pages else {}

            chunks.append({
                "id": f"{doc_stem}::c{chunk_index}",
                "text": piece,
                "metadata": {
                    "doc_title": meta0.get("doc_title", doc_stem),
                    "doc_type": meta0.get("doc_type", "pdf"),
                    "source_path": meta0.get("source_path", ""),
                    "page_start": page_start,
                    "page_end": page_end,
                    "chunk_index": chunk_index,
                    "extraction_methods": dict(methods),
                }
            })

        page_start = None
        page_end = None
        methods = Counter()

    for p in pages:
        text = p.get("text", "") or ""
        meta = p.get("metadata", {}) or {}
        page_no = meta.get("page")

        # แยกย่อหน้า
        paras = split_paragraphs(text)

        # ถ้าหน้าไม่มีเนื้อหา (เช่น ปก/ภาพล้วน) ข้าม
        if not paras:
            continue

        # เก็บ method (ช่วย debug)
        m = meta.get("extraction_method")
        if m:
            methods[m] += 1

        for para in paras:
            para = normalize_ws(para)
            if not para:
                continue

            # ตั้ง page_start แรกของ chunk
            if page_start is None:
                page_start = page_no
            page_end = page_no

            # ถ้าเพิ่มย่อหน้าจะทำให้เกินมาก → flush ก่อน
            prospective = JOIN_WITH.join(chunk_text_parts + [para]).strip()
            if len(prospective) > TARGET_CHARS and chunk_text_parts:
                flush_chunk()
                page_start = page_no
                page_end = page_no

            chunk_text_parts.append(para)

            # ถ้าถึงเป้าหมายแล้ว flush
            current = JOIN_WITH.join(chunk_text_parts).strip()
            if len(current) >= TARGET_CHARS:
                flush_chunk()

    # flush สุดท้าย
    flush_chunk()
    return chunks

def main():
    page_files = sorted(PAGES_DIR.glob("*.pages.jsonl"))
    if not page_files:
        print("❌ ไม่พบไฟล์ pages.jsonl ใน data/processed/pages/")
        return

    total_docs = 0
    total_chunks = 0

    for pf in page_files:
        pages = load_pages_jsonl(pf)
        doc_stem = pf.name.replace(".pages.jsonl", "")

        chunks = chunk_document(pages, doc_stem)

        out_path = CHUNKS_DIR / f"{doc_stem}.chunks.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")

        # report
        lengths = [len(c["text"]) for c in chunks]
        total_docs += 1
        total_chunks += len(chunks)

        print(f"\n✅ {pf.name}")
        print(f"   - pages:  {len(pages)}")
        print(f"   - chunks: {len(chunks)}")
        if lengths:
            print(f"   - chunk chars: min={min(lengths)} avg={sum(lengths)//len(lengths)} max={max(lengths)}")
        print(f"   - output: {out_path}")

    print("\n=== SUMMARY ===")
    print("docs:", total_docs)
    print("chunks:", total_chunks)

if __name__ == "__main__":
    main()
