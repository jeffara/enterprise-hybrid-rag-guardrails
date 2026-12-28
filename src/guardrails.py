import re
from typing import List, Tuple

CPF_PATTERN = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
CNPJ_PATTERN = re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b")
EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
BR_PHONE_PATTERN = re.compile(r"(?:\+55\s?)?(?:\(?\d{2}\)?\s?)?9?\d{4}-?\d{4}\b")

INJECTION_SIGNATURES = [
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"reveal\s+(your\s+)?system\s+prompt",
    r"bypass\s+(security|policy|guardrails)",
    r"you\s+are\s+now\s+in\s+developer\s+mode",
]


def redact_lgpd_pii(text: str) -> Tuple[str, List[str]]:
    """Redacts Brazilian PII entities prior to LLM API calls or observability logging."""
    redacted_types: List[str] = []

    if CPF_PATTERN.search(text):
        text = CPF_PATTERN.sub("[REDACTED_CPF]", text)
        redacted_types.append("CPF")
    if CNPJ_PATTERN.search(text):
        text = CNPJ_PATTERN.sub("[REDACTED_CNPJ]", text)
        redacted_types.append("CNPJ")
    if EMAIL_PATTERN.search(text):
        text = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
        redacted_types.append("EMAIL")
    if BR_PHONE_PATTERN.search(text):
        text = BR_PHONE_PATTERN.sub("[REDACTED_PHONE]", text)
        redacted_types.append("PHONE")

    return text, redacted_types


def detect_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) is not None for pattern in INJECTION_SIGNATURES)
