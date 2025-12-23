import faiss
import json
import numpy as np
import os
from google import genai

# ---------------- CONFIG ----------------
EXCEL_INDEX_PATH = "embeddings/excel.index"
PDF_INDEX_PATH   = "embeddings/pdf.index"

EXCEL_META_PATH = "metadata/excel_meta.json"
PDF_META_PATH   = "metadata/pdf_meta.json"

TOP_K_EXCEL = 3
TOP_K_PDF = 2

EMBED_MODEL = "models/text-embedding-004"
# --------------------------------------

# Create Gemini client (NEW SDK)
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# Load FAISS indexes
excel_index = faiss.read_index(EXCEL_INDEX_PATH)
pdf_index = faiss.read_index(PDF_INDEX_PATH)

# Load metadata
with open(EXCEL_META_PATH, "r") as f:
    excel_meta = json.load(f)

with open(PDF_META_PATH, "r") as f:
    pdf_meta = json.load(f)


def embed_query(text: str) -> np.ndarray:
    """
    Embed user query using Gemini (MUST match ingestion model)
    """
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text
    )

    vec = np.array(result.embeddings[0].values).astype("float32")

    return vec.reshape(1, -1)


def search(query: str, k_excel=TOP_K_EXCEL, k_pdf=TOP_K_PDF):
    """
    Search Excel + PDF FAISS indexes
    """
    qvec = embed_query(query)

    # Excel search (field experience)
    _, excel_ids = excel_index.search(qvec, k_excel)
    excel_hits = [excel_meta[i] for i in excel_ids[0]]

    # PDF search (reference knowledge)
    _, pdf_ids = pdf_index.search(qvec, k_pdf)
    pdf_hits = [pdf_meta[i] for i in pdf_ids[0]]

    return excel_hits, pdf_hits


# ---------------- TEST MODE ----------------
if __name__ == "__main__":
    test_query = "RF match not tuning, reflected power high"

    excel_results, pdf_results = search(test_query)

    print("\n--- EXCEL (FIELD EXPERIENCE) ---")
    for r in excel_results:
        print(r)

    print("\n--- PDF (REFERENCE KNOWLEDGE) ---")
    for r in pdf_results:
        print(r)
