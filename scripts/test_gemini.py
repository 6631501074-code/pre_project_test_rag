import os
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

response = client.models.generate_content(
    model="models/gemini-2.5-flash",
    contents="อธิบาย LLM แบบสั้น ๆ สำหรับนักศึกษา มฟล."
)

print(response.text)
