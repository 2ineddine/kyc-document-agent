"""KYC assistant: reads identity documents, payslips and bank statements with a local model,
checks them against AML rules and sends every exception to a person.

Packages, in the order a document goes through them:
    datasets/    synthetic customers and MIDV-2020 (the test data)
    reading/     OCR, the local model, MRZ parsing: image -> validated Pydantic record
    rules/       the KYC checks, sanctions screening, IBAN/SIRET validators
    agent/       the LangGraph workflow, human review (interrupt), hash-chained audit trail
    evaluation/  field-level metrics and figure style
    pipeline/    the six steps run by the Makefile (step1 ... step6)
"""
