from query_engine import search
from gemini_llm import ask_gemini

question = "RF match not tuning, reflected power high"

excel_hits, pdf_hits = search(question)
answer = ask_gemini(question, excel_hits, pdf_hits)

print(answer)
