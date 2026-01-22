import os
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

for m in client.models.list():
    # บางเวอร์ชันชื่อ field อาจต่างกัน เลยพิมพ์ทั้ง object
    print(m)

