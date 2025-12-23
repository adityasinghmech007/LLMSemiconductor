import pandas as pd
import json
import numpy as np
import os
from google import genai

# ---------------- CONFIG ----------------
EXCEL_PATH = "data/excel/AllofRepairLog.xlsx"
VECTOR_OUT = "embeddings/excel_vectors.npy"
META_OUT = "metadata/excel_meta.json"

EMBED_MODEL = "models/text-embedding-004"
# --------------------------------------

# Create Gemini client (NEW SDK)
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# Load Excel
df = pd.read_excel(EXCEL_PATH)

texts = []
metadata = []

for idx, row in df.iterrows():
    text = f"""
Type: Field Troubleshooting Record
Tool: {row['Tool']}
Problem: {row['Problem']}
Solution: {row['Solution']}
""".strip()

    texts.append(text)

    metadata.append({
        "source": "excel",
        "row_id": idx,
        "tool": row["Tool"],
        "problem": row["Problem"],
        "solution": row["Solution"]
    })

# -------- GEMINI EMBEDDINGS --------
vectors = []

print(f"Creating Gemini embeddings for {len(texts)} rows...")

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

print(f"✅ Ingested {len(texts)} Excel rows successfully")
