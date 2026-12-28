# Enterprise Hybrid RAG with LGPD & Security Guardrails

Reference architecture for deploying **retrieval-grounded assistants in regulated Brazilian enterprises** (financial services, healthcare, public sector). Implements pre-inference **LGPD PII redaction** (CPF, CNPJ, email, phone), **prompt-injection screening**, **Reciprocal Rank Fusion (RRF)** over lexical + semantic rankings, and **verifiable citation enforcement**.

## Architecture

```mermaid
flowchart LR
    U[User Request] --> G1[Input Guardrails<br/>Prompt-Injection Screen + LGPD PII Redactor]
    G1 -->|Blocked| R0[Safe Refusal Payload]
    G1 -->|Sanitized Query| H[Hybrid Retriever<br/>Lexical + Dense Vector RRF]
    H --> L[Grounded Synthesis<br/>Strict Citation Contract]
    L --> G2[Output Citation Verifier]
    G2 --> R1[Verified Response + Audit Metadata]
```

## Security & Privacy Controls
- **LGPD Data Minimization:** Deterministic redaction of Brazilian `CPF`, `CNPJ`, email addresses, and phone numbers prior to external model invocation or telemetry logging.
- **Prompt-Injection Defense:** Screens override patterns (`ignore previous instructions`, system-prompt exfiltration attempts, role-hijacking markers) before retrieval and synthesis.
- **Reciprocal Rank Fusion (`k=60`):** Blends exact product/code keyword recall with dense embedding similarity without fragile score-normalization heuristics.

## Quickstart

```bash
pip install -e ".[dev]"
pytest -q
```
