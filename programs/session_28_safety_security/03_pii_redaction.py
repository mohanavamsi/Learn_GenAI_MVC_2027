"""
Session 28 - Part 6 - Redact personal data BEFORE sending text to an API (data minimisation).
Regex covers common Indian identifiers; real systems add NER-based detection too.

Run: python 03_pii_redaction.py      (no API key needed)
"""
import re

PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "PHONE": r"(?:\+91[\s-]?)?[6-9]\d{9}\b",
    "AADHAAR": r"\b\d{4}\s?\d{4}\s?\d{4}\b",
    "PAN": r"\b[A-Z]{5}\d{4}[A-Z]\b",
}


def redact(text):
    for label, pat in PATTERNS.items():
        text = re.sub(pat, f"[{label}]", text)
    return text


sample = "Hi, I'm Ravi (ravi.k@example.com, +91 9876543210). PAN ABCDE1234F, Aadhaar 1234 5678 9012. Refund please."
print("BEFORE:", sample)
print("AFTER :", redact(sample))
