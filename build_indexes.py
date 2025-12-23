import faiss
import numpy as np
from pathlib import Path

def build_index(vec_path, index_path):
    vectors = np.load(vec_path).astype("float32")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(index_path))
    print(f"Built {index_path}")

build_index("embeddings/excel_vectors.npy", "embeddings/excel.index")
build_index("embeddings/pdf_vectors.npy", "embeddings/pdf.index")
