import json
import re
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict
from sentence_transformers import SentenceTransformer

CHUNKS_DIR = Path("data/processed/chunks")
EMB_DIR = Path("data/processed/embeddings_local")

MODEL_NAME = "intfloat/multilingual-e5-small"

TOP_K = 5

# น้ำหนักรวมคะแนน (ปรับได้)
W_SEM = 0.65
W_KW  = 0.35

TH2EN_HINTS = {
    "ใบแจ้งหนี้": ["invoice", "print invoice"],
    "ใบเสร็จ": ["receipt", "print receipt", "download receipt"],
    "ดาวน์โหลด": ["download"],
    "พิมพ์": ["print"],
    "ค่าเทอม": ["tuition", "fee", "payment"],
    "ชำระ": ["payment", "pay"],
    "จ่าย": ["payment", "pay"],
}

def expand_query_hints(query: str) -> str:
    q = query
    for th, ens in TH2EN_HINTS.items():
        if th in query:
            q += " " + " ".join(ens)
    return q

def is_noise_chunk(text: str) -> bool:
    t = (text or "").lower()
    # กันสารบัญ/overview/ลิสต์เมนูยาว ๆ
    if "overview of system" in t: return True
    if re.search(r"\btable of contents\b", t): return True
    if t.count("  ") > 40 and ("|" in t or "...." in t): return True
    return False

def penalize_offtopic(text: str, query: str) -> float:
    t = (text or "").lower()
    q = (query or "").lower()

    penalty = 0.0
    wants_bill = any(k in q for k in ["invoice", "receipt", "payment", "tuition"])
    if wants_bill:
        if "refund" in t:
            penalty += 0.25
        if "programme structure" in t:
            penalty += 0.25
        if "enrollment results" in t:
            penalty += 0.10
    return penalty

def semantic_search(query: str, file_filter: str = None, top_k: int = 30):
    model = SentenceTransformer(MODEL_NAME)
    q_vec = model.encode("query: " + query, normalize_embeddings=True)

    scored = []
    files = sorted(EMB_DIR.glob("*.embeddings.jsonl"))
    if file_filter:
        files = [f for f in files if file_filter in f.name]

    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                text = (row.get("text") or "").strip()
                if not text:
                    continue
                if is_noise_chunk(text):
                    continue

                vec = np.array(row["embedding"], dtype=np.float32)
                score = float(np.dot(q_vec, vec))  # cosine (normalize แล้ว)
                scored.append((score, row, fp.name))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]

def keyword_search(query: str, file_filter: str = None):
    # reuse จากของคุณ
    from search_chunks import tokenize, expand_tokens, load_chunks, score_chunk

    q_tokens = expand_tokens(tokenize(query))
    results = []

    files = sorted(CHUNKS_DIR.glob("*.chunks.jsonl"))
    if file_filter:
        files = [f for f in files if file_filter in f.name]

    for fp in files:
        chunks = load_chunks(fp)
        for c in chunks:
            txt = (c.get("text") or "").strip()
            if not txt:
                continue
            if is_noise_chunk(txt):
                continue
            s, matched = score_chunk(q_tokens, txt)
            if s > 0:
                results.append((s, matched, c, fp.name))

    results.sort(key=lambda x: x[0], reverse=True)
    return results

def normalize_scores(d):
    # min-max normalize เป็น 0..1
    if not d:
        return {}
    vals = list(d.values())
    mn, mx = min(vals), max(vals)
    if mx - mn < 1e-9:
        return {k: 1.0 for k in d}
    return {k: (v - mn) / (mx - mn) for k, v in d.items()}

def pretty_meta(row):
    meta = row.get("metadata", {}) or {}
    title = meta.get("doc_title", "document")
    ps = meta.get("page_start")
    pe = meta.get("page_end")
    pages = f"{ps}-{pe}" if ps and pe else "-"
    return title, pages

def search_hybrid_results(query: str, file_filter: str = None, top_k: int = TOP_K):
    query_expanded = expand_query_hints(query)

    sem = semantic_search(query_expanded, file_filter=file_filter, top_k=30)
    sem_scores = {row["id"]: s for (s, row, fname) in sem}
    sem_rows   = {row["id"]: (row, fname) for (s, row, fname) in sem}

    kw = keyword_search(query_expanded, file_filter=file_filter)
    kw_scores = {c["id"]: float(s) for (s, matched, c, fname) in kw}
    kw_rows   = {c["id"]: (c, fname, matched) for (s, matched, c, fname) in kw}

    sem_n = normalize_scores(sem_scores)
    kw_n  = normalize_scores(kw_scores)

    all_ids = set(sem_n.keys()) | set(kw_n.keys())

    merged = []
    for cid in all_ids:
        s_sem = sem_n.get(cid, 0.0)
        s_kw  = kw_n.get(cid, 0.0)
        if cid in sem_rows:
            row, fname = sem_rows[cid]
        else:
            row, fname, _ = kw_rows[cid]

        score = W_SEM * s_sem + W_KW * s_kw
        score -= penalize_offtopic(row.get("text", ""), query_expanded)

        matched = kw_rows.get(cid, (None, None, []))[2]
        merged.append({
            "score": score,
            "score_sem": s_sem,
            "score_kw": s_kw,
            "chunk": row,
            "file": fname,
            "matched": matched,
        })

    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[:top_k]

def main():
    if len(sys.argv) < 2:
        print('Usage: python scripts/search_hybrid.py "query" [optional_file_filter]')
        return

    query = sys.argv[1]
    file_filter = sys.argv[2] if len(sys.argv) >= 3 else None
    query_expanded = expand_query_hints(query)

    # 1) semantic
    sem = semantic_search(query_expanded, file_filter=file_filter, top_k=30)
    sem_scores = {row["id"]: s for (s, row, fname) in sem}
    sem_rows   = {row["id"]: (row, fname) for (s, row, fname) in sem}

    # 2) keyword
    kw = keyword_search(query_expanded, file_filter=file_filter)
    kw_scores = {c["id"]: float(s) for (s, matched, c, fname) in kw}
    kw_rows   = {c["id"]: (c, fname, matched) for (s, matched, c, fname) in kw}

    # normalize
    sem_n = normalize_scores(sem_scores)
    kw_n  = normalize_scores(kw_scores)

    # 3) merge ids
    all_ids = set(sem_n.keys()) | set(kw_n.keys())

    merged = []
    for cid in all_ids:
        s_sem = sem_n.get(cid, 0.0)
        s_kw  = kw_n.get(cid, 0.0)
        # เลือกแหล่ง row
        if cid in sem_rows:
            row, fname = sem_rows[cid]
        else:
            row, fname, _ = kw_rows[cid]

        score = W_SEM * s_sem + W_KW * s_kw
        score -= penalize_offtopic(row.get("text", ""), query_expanded)

        matched = kw_rows.get(cid, (None, None, []))[2]
        merged.append((score, s_sem, s_kw, row, fname, matched))

    merged.sort(key=lambda x: x[0], reverse=True)
    top = merged[:TOP_K]

    print("\n=== HYBRID RESULTS ===")
    for i, (score, s_sem, s_kw, row, fname, matched) in enumerate(top, 1):
        title, pages = pretty_meta(row)
        snippet = (row.get("text") or "").replace("\n", " ")
        snippet = snippet[:240] + ("..." if len(snippet) > 240 else "")
        print(f"\n#{i} score={score:.3f} (sem={s_sem:.3f}, kw={s_kw:.3f}) file={fname}")
        print(f"   title: {title}")
        print(f"   pages: {pages}  chunk_id: {row.get('id')}")
        if matched:
            print(f"   matched_kw: {matched}")
        print(f"   snippet: {snippet}")

if __name__ == "__main__":
    main()
