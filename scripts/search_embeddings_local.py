import json
import numpy as np
import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-small"
EMB_DIR = Path("data/processed/embeddings_local")

def search(query: str, file_filter: str = None, top_k: int = 5):
    model = SentenceTransformer(MODEL_NAME)
    q_vec = model.encode("query: " + query, normalize_embeddings=True)

    scored = []
    files = sorted(EMB_DIR.glob("*.embeddings.jsonl"))
    if file_filter:
        files = [f for f in files if file_filter in f.name]

    if not files:
        print("❌ ไม่พบไฟล์ embeddings ใน data/processed/embeddings_local (ให้รัน build_embeddings_local.py ก่อน)")
        return []

    for fp in files:
        with fp.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                vec = np.array(row["embedding"], dtype=np.float32)
                score = float(np.dot(q_vec, vec))  # cosine (เพราะ normalize แล้ว)

                meta = row.get("metadata", {}) or {}
                scored.append((score, row, fp.name, meta))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]

def main():
    if len(sys.argv) < 2:
        print('Usage: python scripts/search_embeddings_local.py "query" [optional_file_filter]')
        return

    query = sys.argv[1]
    file_filter = sys.argv[2] if len(sys.argv) >= 3 else None

    results = search(query, file_filter=file_filter, top_k=5)
    if not results:
        return

    print("\n=== SEMANTIC RESULTS ===")
    for i, (s, row, fname, meta) in enumerate(results, start=1):
        pages = f'{meta.get("page_start")}-{meta.get("page_end")}'
        snippet = (row.get("text") or "").replace("\n", " ")
        snippet = snippet[:240] + ("..." if len(snippet) > 240 else "")
        print(f"\n#{i} score={s:.3f} file={fname}")
        print(f"   pages: {pages}  chunk_id: {row.get('id')}")
        print(f"   snippet: {snippet}")

if __name__ == "__main__":
    main()
