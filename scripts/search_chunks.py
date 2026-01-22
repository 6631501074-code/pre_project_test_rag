import json
import re
import sys
from pathlib import Path
from collections import Counter

CHUNKS_DIR = Path("data/processed/chunks")

# คำที่พบบ่อยแต่ไม่ช่วยความหมาย (ปรับเพิ่มได้)
STOPWORDS = {
    "the","a","an","and","or","to","for","of","in","on","at","is","are","be","as","by",
    "can","could","should","will","may","might","also",
    "click","clicking","steps","step","number","show","shown","image","more","details","detail",
    "system","data","view","viewing","page","pages","menu","screen",
    # คำทั่วไปในคู่มือที่ทำให้หลง
    "manual","student","program","programme",
    
}

# กลุ่มคำเหมือน (ทำให้ค้นเจอแม่นขึ้น)
# แนวคิด: ถ้าคำใน query อยู่ในกลุ่มนี้ จะขยายเป็นคำอื่นในกลุ่มด้วย
SYN_GROUPS = [
    {"add", "adding", "enroll", "enrollment", "register", "registration", "enrol"},
    {"drop", "dropping", "withdraw", "withdrawal", "remove"},
    {"invoice", "receipt", "payment", "bill"},
    {"print", "printing", "download", "export"},
    {"grade", "gpa", "trial"},
    {"debt", "scholarship"},
    {"add/drop", "add", "drop", "withdraw", "withdrawal", "remove"}
]

# วลีสำคัญที่ควร boost
PHRASE_BOOSTS = [
    
    (r"\badd\s*\/\s*drop\b", 10),      # add/drop
    (r"\badd\s+drop\b", 8),            # add drop
    (r"\badd-drop\b", 8),
    (r"\bwithdraw\s+course\b", 8),
    (r"\badd\s+course\b", 6),
    (r"\bdrop\s+course\b", 6),
    
]
PHRASE_BOOSTS.append((r"\badd\s*\/\s*drop\b", 12))
PHRASE_BOOSTS.append((r"\bdrop\b", 4))
PHRASE_BOOSTS.append((r"\bwithdraw\b", 4))

# โทษคำที่ทำให้หลง (เช่น replace course ไม่ใช่ add/drop)
PENALTY_PHRASES = [
    (r"\breplace\s+course\b", 4),
    (r"\breplaced\s+course\b", 4),
]

def normalize(s: str) -> str:
    s = s.lower()
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def tokenize(s: str):
    s = normalize(s)
    # อังกฤษ/ตัวเลข และ ไทยเป็นช่วงตัวอักษร
    tokens = re.findall(r"[a-z0-9]+|[\u0E00-\u0E7F]+", s)
    tokens = [t for t in tokens if len(t) >= 2 and t not in STOPWORDS]
    return tokens

def expand_tokens(tokens):
    """
    ขยาย token ด้วย synonyms group (ถ้ามีคำใดคำหนึ่งอยู่ในกลุ่ม)
    """
    expanded = set(tokens)
    for g in SYN_GROUPS:
        if any(t in g for t in tokens):
            expanded.update(g)
    return list(expanded)

def load_chunks(file_path: Path):
    chunks = []
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks

def phrase_score(text: str):
    """
    ให้คะแนนเพิ่ม/ลดตามวลี
    """
    s = 0
    for pat, bonus in PHRASE_BOOSTS:
        if re.search(pat, text):
            s += bonus
    for pat, pen in PENALTY_PHRASES:
        if re.search(pat, text):
            s -= pen
    return s

def score_chunk(query_tokens, chunk_text: str):
    """
    scoring แบบ: token frequency + phrase boost + coverage bonus
    """
    text = normalize(chunk_text)

    c_tokens = tokenize(text)
    freq = Counter(c_tokens)

    # base score: นับจำนวนครั้งที่ token ใน query ปรากฏ
    base = 0
    matched = set()
    for t in query_tokens:
        hit = freq.get(t, 0)
        if hit > 0:
            base += hit
            matched.add(t)

    # coverage bonus: ยิ่ง match หลาย token ยิ่งดี
    coverage = len(matched)
    base += coverage * 2

    # phrase boost/penalty
    base += phrase_score(text)

    return base, sorted(matched)

def search(query: str, file_filter: str = None, top_k: int = 5):
    q_tokens = tokenize(query)
    if not q_tokens:
        print("❌ Query ว่าง/สั้นเกินไป")
        return

    q_tokens = expand_tokens(q_tokens)

    files = sorted(CHUNKS_DIR.glob("*.chunks.jsonl"))
    if not files:
        print("❌ ไม่พบไฟล์ .chunks.jsonl ใน data/processed/chunks/")
        return

    if file_filter:
        files = [f for f in files if file_filter in f.name]
        if not files:
            print(f"❌ ไม่พบไฟล์ที่ match: {file_filter}")
            return

    scored = []
    for fp in files:
        chunks = load_chunks(fp)
        for c in chunks:
            txt = (c.get("text") or "").strip()
            if not txt:
                continue

            s, matched = score_chunk(q_tokens, txt)
            if s > 0:
                scored.append((s, matched, c, fp.name))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = scored[:top_k]

    if not results:
        print("ไม่พบผลลัพธ์ที่ match (ลองใช้คำค้นอื่น)")
        return

    print("\n=== RESULTS ===")
    print("query tokens (expanded):", q_tokens)

    for rank, (s, matched, c, fname) in enumerate(results, start=1):
        meta = c.get("metadata", {}) or {}
        pages = f'{meta.get("page_start")}-{meta.get("page_end")}'
        title = meta.get("doc_title", fname)
        snippet = (c.get("text", "") or "").strip().replace("\n", " ")
        snippet = snippet[:240] + ("..." if len(snippet) > 240 else "")

        print(f"\n#{rank} score={s}  file={fname}")
        print(f"   title: {title}")
        print(f"   pages: {pages}  chunk_id: {c.get('id')}")
        print(f"   matched: {matched}")
        print(f"   snippet: {snippet}")

def main():
    # 1) python scripts/search_chunks.py "add drop course"
    # 2) python scripts/search_chunks.py "add/drop" 002StudentManualENG
    if len(sys.argv) < 2:
        print('Usage: python scripts/search_chunks.py "your query" [optional_file_filter]')
        return

    query = sys.argv[1]
    file_filter = sys.argv[2] if len(sys.argv) >= 3 else None
    search(query, file_filter=file_filter, top_k=5)

if __name__ == "__main__":
    main()
