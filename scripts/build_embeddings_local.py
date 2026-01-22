import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

# โมเดล multilingual รองรับไทยดี
MODEL_NAME = "intfloat/multilingual-e5-small"

CHUNKS_DIR = Path("data/processed/chunks")
OUT_DIR = Path("data/processed/embeddings_local")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    model = SentenceTransformer(MODEL_NAME)

    for fp in sorted(CHUNKS_DIR.glob("*.chunks.jsonl")):
        out = OUT_DIR / f"{fp.stem}.embeddings.jsonl"
        print(f"Embedding: {fp.name}")

        with fp.open("r", encoding="utf-8") as f, out.open("w", encoding="utf-8") as w:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                text = (row.get("text") or "").strip()
                if not text:
                    continue

                # E5 แนะนำให้ใส่ prefix เพื่อคุณภาพดีขึ้น
                vec = model.encode(
                    "passage: " + text,
                    normalize_embeddings=True
                ).tolist()

                row["embedding"] = vec
                w.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(f"→ saved: {out}")

if __name__ == "__main__":
    main()
