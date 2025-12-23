import os
from google import genai

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

MODEL_NAME = "models/gemini-pro-latest"


def ask_gemini(question, excel_hits, pdf_hits):
    context = ""

    if excel_hits:
        context += "FIELD EXPERIENCE:\n"
        for hit in excel_hits:
            context += (
                f"- Tool: {hit.get('tool')}\n"
                f"  Problem: {hit.get('problem')}\n"
                f"  Solution: {hit.get('solution')}\n\n"
            )

    if pdf_hits:
        context += "REFERENCE KNOWLEDGE:\n"
        for hit in pdf_hits:
            if hit.get("type") == "troubleshooting":
                context += f"- Alarm Code: {hit.get('alarm_code')} (from {hit.get('file')})\n"
            else:
                context += f"- Manual: {hit.get('file')}\n"

    prompt = f"""
You are a semiconductor field service engineer.

Rules:
- Prefer field-proven fixes first
- Give step-by-step actions
- Mention safety precautions
- Be concise and practical
- If data is insufficient, say so clearly

Context:
{context}

Technician Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text
