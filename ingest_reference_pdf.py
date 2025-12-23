import pdfplumber

def extract_reference_chunks(pdf_path, max_words=500):
    chunks = []
    buffer = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue

            if "warranty" in text.lower():
                continue

            buffer += " " + text
            words = buffer.split()

            if len(words) >= max_words:
                chunks.append(" ".join(words[:max_words]))
                buffer = " ".join(words[max_words:])

    if buffer.strip():
        chunks.append(buffer.strip())

    return chunks
