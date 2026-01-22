import os
import sys
import re
from pathlib import Path
from typing import List, Dict

from search_hybrid import search_hybrid_results
try:
    from google import genai
except Exception:
    genai = None

CHUNKS_DIR = Path("data/processed/chunks")

TOP_K = 5
MIN_SCORE = 14
MIN_COVERAGE = 2
MAX_REFERENCES = 3
MAX_STEPS = 12

# ---------- text helpers ----------
def normalize(s: str) -> str:
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()

def pretty_ref(meta: Dict) -> str:
    title = meta.get("doc_title", "document")
    ps = meta.get("page_start")
    pe = meta.get("page_end")
    if ps and pe:
        return f"{title} หน้า {ps}-{pe}"
    return title

def _is_noise_chunk(text: str) -> bool:
    t = (text or "").lower()
    noise_hits = [
        "overview of system",
        "main menu",
        "table of contents",
        "menu for see more details",
    ]
    return any(k in t for k in noise_hits)

# ---------- intent detection ----------
def detect_intent(question: str) -> str:
    q = (question or "").lower()
    if any(k in q for k in ["invoice", "receipt", "print invoice", "print receipt", "ใบแจ้งหนี้", "ใบเสร็จ"]):
        return "invoice"
    if any(k in q for k in ["debt", "scholarship", "หนี้", "ทุนการศึกษา"]):
        return "debt"
    if any(k in q for k in ["registration", "enroll", "enrollment", "pre registration", "ลงทะเบียนล่วงหน้า", "ลงทะเบียน"]):
        return "enrollment"
    return "general"

def chunk_matches_intent(chunk_text: str, intent: str) -> bool:
    t = (chunk_text or "").lower()
    if intent == "invoice":
        return any(k in t for k in ["invoice", "receipt", "print invoice", "print receipt", "ใบแจ้งหนี้", "ใบเสร็จ"])
    if intent == "debt":
        return any(k in t for k in ["debt", "scholarship", "หนี้", "ทุนการศึกษา"])
    if intent == "enrollment":
        return any(k in t for k in ["enrollment", "registration", "pre registration", "pre-registration", "ลงทะเบียนล่วงหน้า", "ลงทะเบียน"])
    return True

def step_matches_intent(step: str, intent: str) -> bool:
    s = (step or "").lower()
    if intent == "invoice":
        return any(k in s for k in ["invoice", "receipt", "print", "download", "ใบแจ้งหนี้", "ใบเสร็จ"])
    if intent == "debt":
        return any(k in s for k in ["debt", "scholarship", "หนี้", "ทุนการศึกษา"])
    if intent == "enrollment":
        return any(k in s for k in ["registration", "enrollment", "pre registration", "ลงทะเบียนล่วงหน้า", "ลงทะเบียน"])
    return True

# ---------- step extraction & cleaning ----------
def _looks_like_step_line(line: str) -> bool:
    l = line.strip()
    if not l:
        return False
    if re.search(r"\bsteps\b", l, re.I):
        return True
    if re.search(r"\bnumber\s*\d+\b", l, re.I):
        return True
    if "●" in l and re.search(r"\d+", l):
        return True
    return False

def clean_step_line(line: str) -> str:
    """
    ทำให้ step สั้นและสะอาดขึ้น:
    - ลบคำว่า Steps / ":" ที่เกิน
    - ลบ bullet ●
    - ลบเลขหน้า/สัญลักษณ์ที่รก
    """
    l = re.sub(r"\s+", " ", line).strip()
    l = l.replace("●", "").strip()
    l = re.sub(r"^Number\s*\d+\s*", "", l, flags=re.I)
    l = re.sub(r"^\s*Steps?\s*:?\s*", "", l, flags=re.I)   # remove "Steps:" prefix
    l = re.sub(r"\bImage of\b.*$", "", l, flags=re.I).strip()  # cut "Image of ..."
    l = re.sub(r"\s+\|\s+\d+\s*$", "", l).strip()  # cut " | 53" at end
    l = re.sub(r"\s+\d+\s*\|\s*$", "", l).strip()
    l = re.sub(r"^Clicking\b", "Click", l, flags=re.I)
    l = re.sub(r"\bdownload receipt for download receipt\b", "download the receipt", l, flags=re.I)
    l = re.sub(r"^Searching result", "Check the search results", l, flags=re.I)
    return l

def is_good_step(line: str) -> bool:
    """
    ตัดบรรทัดที่ไม่สมบูรณ์/สั้นเกินไป:
    - "Steps" เฉย ๆ
    - "Clicking at" ไม่มีปลายทาง
    """
    l = line.strip()
    if not l:
        return False
    # สั้นเกิน/ไม่มีสาระ
    if len(l) < 12:
        return False
    # "Clicking at" แต่ไม่มีอะไรต่อ
    if re.search(r"\bclicking at\b\s*$", l, re.I):
        return False
    # "Number 1" เฉยๆ
    if re.fullmatch(r"(Number\s*\d+)", l, flags=re.I):
        return False
    return True

def extract_steps_from_text(text: str) -> List[str]:
    text = normalize(text)
    if not text:
        return []

    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    raw_steps = [ln for ln in lines if _looks_like_step_line(ln)]

    cleaned = []
    for ln in raw_steps:
        ln2 = clean_step_line(ln)
        if not is_good_step(ln2):
            continue
        cleaned.append(ln2)

    # กันซ้ำ
    uniq = []
    for x in cleaned:
        if x not in uniq:
            uniq.append(x)

    return uniq[:MAX_STEPS]

def extract_steps(text: str) -> List[str]:
    t = (text or "").replace("\r\n", "\n")
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]

    steps = []
    for ln in lines:
        low = ln.lower()

        if re.match(r"^\d+(\.\d+)*\s*\|\s*", ln):
            continue

        if any(k in low for k in ["steps", "number", "click", "enter keyword", "confirm", "scan qr", "download", "print"]):
            ln = re.sub(r"^[●\-\*]\s*", "", ln)
            ln = re.sub(r"^number\s*\d+\s*", "", ln, flags=re.I)
            ln = re.sub(r"^steps?\s*[:\-]?\s*", "", ln, flags=re.I)

            if 8 <= len(ln) <= 200:
                steps.append(ln)

    out = []
    seen = set()
    for s in steps:
        s2 = re.sub(r"\s+", " ", s).strip()
        if s2.lower() in seen:
            continue
        seen.add(s2.lower())
        out.append(s2)

    return out[:12]

def soften_step_th(step: str) -> str:
    s = step
    s = re.sub(r"\bClick(ing)?\s+at\b", "คลิกที่", s, flags=re.I)
    s = re.sub(r"\bEnter keyword to search\b", "พิมพ์คำค้นเพื่อค้นหา", s, flags=re.I)
    s = re.sub(r"\bShowing result(s)?\b", "ระบบจะแสดงผลลัพธ์", s, flags=re.I)
    s = re.sub(r"\bConfirm\b", "ยืนยัน", s, flags=re.I)
    s = re.sub(r"\bDownload receipt\b", "ดาวน์โหลดใบเสร็จ", s, flags=re.I)
    s = re.sub(r"\bPrint Invoice\b", "พิมพ์ใบแจ้งหนี้", s, flags=re.I)
    s = re.sub(r"\bPrint Receipt\b", "พิมพ์ใบเสร็จ", s, flags=re.I)
    s = re.sub(r"\bInvoice\b", "ใบแจ้งหนี้", s, flags=re.I)
    s = re.sub(r"\bReceipt\b", "ใบเสร็จ", s, flags=re.I)
    s = re.sub(r"\bPrint\b", "พิมพ์", s, flags=re.I)
    s = re.sub(r"\bDownload\b", "ดาวน์โหลด", s, flags=re.I)
    s = re.sub(r"\bScan QR Code\b", "สแกนคิวอาร์โค้ด", s, flags=re.I)
    s = re.sub(r"\bEnter\b", "กรอก", s, flags=re.I)
    s = re.sub(r"\bKeyword\b", "คำค้น", s, flags=re.I)
    s = re.sub(r"\bSearch(ing)?\b", "ค้นหา", s, flags=re.I)
    s = re.sub(r"\bClick\b", "คลิก", s, flags=re.I)
    s = re.sub(r"\bSelect\b", "เลือก", s, flags=re.I)
    s = re.sub(r"\bMenu\b", "เมนู", s, flags=re.I)
    s = re.sub(r"\bGo to\b", "ไปที่", s, flags=re.I)
    s = re.sub(r"\bCheck\b", "ตรวจสอบ", s, flags=re.I)
    s = re.sub(r"\bResult(s)?\b", "ผลลัพธ์", s, flags=re.I)
    s = re.sub(r"\bSystem\b", "ระบบ", s, flags=re.I)
    s = re.sub(r"[A-Za-z]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def build_llm_prompt(question: str, steps: List[str], refs: List[tuple]) -> str:
    steps_block = "\n".join([f"{i+1}. {s}" for i, s in enumerate(steps, 1)])
    refs_block = "\n".join([f"- {title} หน้า {pages}" for title, pages in refs])
    if not steps_block:
        steps_block = "ไม่มีขั้นตอนที่ชัดเจนจากข้อมูลที่ค้นได้"
    if not refs_block:
        refs_block = "- ไม่มี"

    return (
        "บทบาท: ผู้ช่วยสรุปคำตอบจากคู่มือของมหาวิทยาลัยแม่ฟ้าหลวง\n"
        "ข้อกำหนดสำคัญ:\n"
        "1) ตอบเป็นภาษาไทยล้วนเท่านั้น (ห้ามมีคำอังกฤษ ยกเว้นชื่อเมนูที่จำเป็นจริงๆ)\n"
        "2) ห้ามแต่งเติมข้อมูลที่ไม่มีในข้อมูลที่ค้นได้\n"
        "3) ตอบให้เป็นขั้นตอนกระชับ เข้าใจง่าย และอ้างอิงหน้าเอกสาร\n\n"
        f"คำถาม: {question}\n\n"
        "ข้อมูลที่ค้นได้:\n"
        "ขั้นตอนดิบ:\n"
        f"{steps_block}\n\n"
        "อ้างอิง:\n"
        f"{refs_block}\n\n"
        "รูปแบบคำตอบที่ต้องการ:\n"
        "คำตอบสรุป (1-2 บรรทัด)\n"
        "ขั้นตอน:\n"
        "1. ...\n"
        "2. ...\n"
        "อ้างอิง:\n"
        "- เอกสาร หน้า x-y\n"
    )

def generate_with_gemini(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or genai is None:
        return ""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="models/gemini-2.5-flash",
        contents=prompt
    )
    return (response.text or "").strip()

# ---------- summary ----------
def build_summary(question: str, top_text: str) -> str:
    q = (question or "").lower()
    t = (top_text or "").lower()

    if any(k in q for k in ["invoice", "receipt", "print"]):
        if "invoice / receipt" in t or "invoice" in t or "receipt" in t:
            return "ไปที่เมนู **Invoice / Receipt** แล้วเลือก **Print Invoice** หรือ **Print Receipt** จากนั้นดาวน์โหลด/พิมพ์เอกสาร"
    return "พบส่วนที่เกี่ยวข้องในเอกสารแล้ว ด้านล่างคือขั้นตอนจากคู่มือ"

# ---------- retrieve ----------
def retrieve(question: str, file_filter: str = None, top_k: int = TOP_K) -> List[Dict]:
    from search_hybrid import search_hybrid_results

    return search_hybrid_results(question, file_filter=file_filter, top_k=top_k)

def is_confident(results: List[Dict]) -> bool:
    if not results:
        return False
    top = results[0]
    if top["score"] < MIN_SCORE:
        return False
    if len(top["matched"]) < MIN_COVERAGE:
        return False
    return True

def filter_noise(results: List[Dict]) -> List[Dict]:
    if not results:
        return results
    top_score = results[0]["score"]
    out = []
    for r in results:
        txt = r["chunk"].get("text", "") or ""
        if _is_noise_chunk(txt) and r["score"] < top_score * 0.65:
            continue
        out.append(r)
    return out

def filter_by_intent(results: List[Dict], intent: str) -> List[Dict]:
    if intent == "general":
        return results
    kept = [r for r in results if chunk_matches_intent(r["chunk"].get("text",""), intent)]
    return kept

# ---------- compose answer ----------
def compose_answer(question: str, results: List[Dict]) -> str:

    
    if not results:
        return "❌ **ไม่พบข้อมูลในเอกสารชุดนี้** ที่เกี่ยวข้องกับคำถาม"

    results = filter_noise(results)

    intent = detect_intent(question)
    results = filter_by_intent(results, intent)

    

    if not is_confident(results):
        hints = []
        for r in results[:3]:
            meta = r["chunk"].get("metadata", {}) or {}
            hints.append(f"- {pretty_ref(meta)} (score={r['score']}, matched={r['matched']})")
        hint_text = "\n".join(hints) if hints else "- (ไม่มีผลลัพธ์ที่มั่นใจ)"
        return (
            "❌ **ไม่พบข้อมูลในเอกสารชุดนี้** ที่ตอบคำถามได้โดยตรง (ความมั่นใจต่ำ)\n\n"
            "**ผลลัพธ์ใกล้เคียงที่เจอ:**\n"
            f"{hint_text}\n\n"
            "คำแนะนำ:\n"
            "- ลองใช้คำค้นที่เป็นชื่อเมนูในระบบ เช่น `Invoice / Receipt`, `Debt / Scholarship`\n"
            "- หรือเพิ่มเอกสารเฉพาะเรื่อง (เช่น ระเบียบ Add/Drop)\n"
        )

    top = results[0]["chunk"]
    top_text = top.get("text", "") or ""
    summary = build_summary(question, top_text)

    # ดึง steps จากผลลัพธ์ที่ผ่าน intent filter (เอา 1–3 chunks) เพื่อไม่ปนหัวข้ออื่น
    steps = []
    for r in results[:3]:
        st = extract_steps(r["chunk"].get("text", "") or "")
        for x in st:
            if not step_matches_intent(x, intent):
                continue
            if x not in steps:
                steps.append(x)
        if len(steps) >= MAX_STEPS:
            break

    if steps:
        if intent == "invoice":
            nav1 = "Go to menu: Invoice / Receipt"
            nav2 = "Select Print Invoice (invoice) or Print Receipt (receipt)"
            joined = " ".join(steps).lower()

            if "invoice / receipt" not in joined:
                steps.insert(0, nav1)
            if "print invoice" not in joined and "print receipt" not in joined:
                steps.insert(1, nav2)

            has_invoice = any("print invoice" in s.lower() for s in steps)
            has_receipt = any("print receipt" in s.lower() for s in steps)
            if has_invoice and has_receipt:
                steps = [
                    s for s in steps
                    if "print invoice" not in s.lower() and "print receipt" not in s.lower()
                ]
                steps.append("Click Print Invoice (invoice) or Print Receipt (receipt)")

            steps = steps[:MAX_STEPS]
        else:
            steps = steps[:MAX_STEPS]
        steps_block = "\n".join([f"{i+1}. {s}" for i, s in enumerate(steps)])
    else:
        # fallback เป็น snippet สั้น
        snip = normalize(top_text).replace("\n", " ")
        snip = snip[:420] + ("..." if len(snip) > 420 else "")
        steps_block = f"- {snip}"

    refs = []
    for r in results:
        meta = r["chunk"].get("metadata", {}) or {}
        txt = (r["chunk"].get("text") or "").lower()
        if _is_noise_chunk(txt) or "graduation check" in txt or "overview" in txt:
            continue
        ref = pretty_ref(meta)
        if ref not in refs:
            refs.append(ref)
        if len(refs) >= MAX_REFERENCES:
            break

    return (
        f"### คำตอบ: {question}\n\n"
        f"**สรุป:** {summary}\n\n"
        f"**ขั้นตอน (จากคู่มือ):**\n{steps_block}\n\n"
        f"**อ้างอิง:**\n" + "\n".join([f"- {x}" for x in refs])
    )

def main():
    if len(sys.argv) < 2:
        print('Usage: python scripts/rag_answer.py "your question" [optional_file_filter]')
        return

    query = sys.argv[1]
    file_filter = sys.argv[2] if len(sys.argv) >= 3 else None

    results = search_hybrid_results(query, file_filter, top_k=3)
    if not results:
        print("❌ ไม่พบข้อมูลในเอกสารชุดนี้")
        return

    intent = detect_intent(query)
    results = filter_by_intent(results, intent)
    if not results:
        print("❌ ไม่พบข้อมูลที่ตรงกับคำถามในอกสารชุดนี้")
        return

    print(f"\n### คำตอบ: {query}\n")

    all_steps = []
    refs = []

    for r in results:
        row = r["chunk"]
        meta = row.get("metadata", {})
        pages = f'{meta.get("page_start")}-{meta.get("page_end")}'
        title = meta.get("doc_title") or "เอกสาร"
        if re.search(r"[A-Za-z]", title):
            title = "เอกสาร"
        refs.append((title, pages))

        steps = extract_steps(row.get("text", ""))
        for s in steps:
            if step_matches_intent(s, intent):
                all_steps.append(s)

    final_steps = []
    seen = set()
    for s in all_steps:
        if s not in seen:
            seen.add(s)
            final_steps.append(s)

    steps_th = []
    for s in final_steps[:8]:
        s_th = soften_step_th(s)
        if s_th:
            steps_th.append(s_th)

    uniq_refs = list(dict.fromkeys(refs))

    prompt = build_llm_prompt(query, steps_th, uniq_refs)
    llm_text = generate_with_gemini(prompt)

    if llm_text:
        print("\n" + llm_text + "\n")
        return

    print("**ขั้นตอน (จากคู่มือ):**")
    for i, s in enumerate(steps_th, 1):
        print(f"{i}. {s}")

    print("\n**อ้างอิง:**")
    for title, pages in uniq_refs:
        print(f"- {title} หน้า {pages}")

if __name__ == "__main__":
    main()
