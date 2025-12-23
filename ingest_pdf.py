from pathlib import Path
import json
import numpy as np
import os
from google import genai
import pdfplumber

from pdf_classifier import classify_pdf
from ingest_reference_pdf import extract_reference_chunks
from ingest_troubleshooting_pdf import extract_alarm_blocks, alarm_to_text

# ---------------- CONFIG ----------------
PDF_DIR = Path("data/pdf")
VECTOR_OUT = "embeddings/pdf_vectors.npy"
META_OUT = "metadata/pdf_meta.json"

EMBED_MODEL = "models/text-embedding-004"
# --------------------------------------

# Create Gemini client (NEW SDK)
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

texts = []
metadata = []

for pdf in PDF_DIR.glob("*.pdf"):
    with pdfplumber.open(pdf) as p:
        preview = " ".join(page.extract_text() or "" for page in p.pages[:2])

    pdf_type = classify_pdf(pdf.name, preview)
    print(f"{pdf.name} → {pdf_type}")

    if pdf_type in ("reference", "procedure"):
        chunks = extract_reference_chunks(pdf)
        for chunk in chunks:
            texts.append(chunk)
            metadata.append({
                "source": "pdf",
                "type": pdf_type,
                "file": pdf.name
            })

    elif pdf_type == "troubleshooting":
        alarms = extract_alarm_blocks(pdf)
        for alarm_code, raw_text in alarms:
            text = alarm_to_text("UNITY II", alarm_code, raw_text)
            texts.append(text)
            metadata.append({
                "source": "pdf",
                "type": "troubleshooting",
                "alarm_code": alarm_code,
                "file": pdf.name
            })

    else:
        print(f"Skipping embedding for parts PDF: {pdf.name}")

# -------- GEMINI EMBEDDINGS --------
vectors = []

print(f"Creating Gemini embeddings for {len(texts)} PDF chunks...")

for i, text in enumerate(texts):
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text
    )

    vectors.append(result.embeddings[0].values)


    if (i + 1) % 10 == 0:
        print(f"Embedded {i + 1}/{len(texts)}")

vectors = np.array(vectors).astype("float32")

# Save outputs
np.save(VECTOR_OUT, vectors)

with open(META_OUT, "w") as f:
    json.dump(metadata, f, indent=2)

print("✅ PDF ingestion complete")
