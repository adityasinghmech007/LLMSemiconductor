import pdfplumber
import re

def extract_alarm_blocks(pdf_path):
    alarms = []
    current_alarm = None
    buffer = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if not text:
                continue

            match = re.search(r'Alarm Code\s+([0-9A-Za-z]+)', text)
            if match:
                if current_alarm:
                    alarms.append((current_alarm, buffer.strip()))
                current_alarm = match.group(1)
                buffer = ""

            buffer += "\n" + text

        if current_alarm:
            alarms.append((current_alarm, buffer.strip()))

    return alarms


def alarm_to_text(tool, alarm_code, raw_text):
    """
    Normalize alarm troubleshooting content into embedding-ready text
    """
    return f"""
Type: Troubleshooting Alarm
Tool: {tool}
Alarm Code: {alarm_code}

Details:
{raw_text}
""".strip()
