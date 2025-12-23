
def classify_pdf(filename: str, preview_text: str) -> str:
    name = filename.lower()
    text = preview_text.lower()

    if "parts" in name or "identifier" in name or "schematic" in name:
        return "parts"

    if "troubleshoot" in name or "alarm" in text:
        return "troubleshooting"

    if "process" in name or "theory" in text:
        return "reference"

    if "setup" in name or "check" in name:
        return "procedure"

    return "unknown"

