"""Document classification and field extraction: OCR text in, validated Pydantic object out."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from pydantic import BaseModel

from kyc_assistant.reading.llm import CallMeta, LLMClient
from kyc_assistant.reading.schemas import SCHEMAS, DocumentClass

PROMPT_VERSION = "v1"

SYSTEM = """You extract data from the OCR text of a customer's document for a bank's KYC (know your \
customer) check. Answer with one JSON object that follows the given schema.
Rules:
- Copy values as printed. Never invent a value: use null when a field is absent or unreadable.
- Dates: YYYY-MM-DD. European documents print the day before the month.
- Amounts: plain numbers with a dot as decimal separator and no thousands separator \
("2 916,37" becomes 2916.37).
- The OCR text keeps one printed row per line; " | " separates cells that are far apart on the row."""

GUIDES = {
    "identity": """Document: an identity card or passport (any country).
- document_type: "id_card" for an identity card (carte d'identité, identity card; its machine-readable \
zone, if any, has 3 lines of 30 characters), "passport" for a passport (2 lines of 44 characters \
starting with P).
- surname, given_names: the holder's names in Latin characters as printed in the visual zone. When a \
name is printed in two scripts, take the Latin one. Keep accents and hyphens.
- document_number: the number of the card or passport itself (the number repeated in the MRZ), not \
the holder's personal or national identification number, which goes in personal_number.
- nationality, issuing_country: ISO 3166-1 alpha-3 codes; convert names (HELLENIC -> GRC, UTOPIAN -> UTO).
- sex: M or F. Local markers may precede the English one ("K/M", "V/M", "M/M"); "N" (Finnish nainen) \
and "Ž" (žena) mean F.
- The machine-readable zone (lines of capitals, digits and "<") repeats the document number, dates \
(YYMMDD) and names: use it to confirm values, but report the visual zone's values.""",
    "payslip": """Document: a French payslip (bulletin de paie / de salaire).
- employer_name: the employer's company name, printed at the top above its address and SIRET; keep \
its legal form (SAS, SARL, S.A., ET FILS...).
- employee_name: as printed, without the title (M., Mme).
- employee_address: the employee's address on one line (street, postcode and city), printed under the \
employee's name, often after " | " on the next rows. Not the employer's address, printed under the \
company name.
- gross_pay: SALAIRE BRUT.
- employee_contributions: the row "TOTAL DES COTISATIONS" holds two amounts: the employee's \
(salarié) total first, then the employer's (employeur) total. employee_contributions is the first, \
the employee's; never the employer's.
- net_before_tax: NET À PAYER AVANT IMPÔT SUR LE REVENU.
- income_tax: the row "Impôt sur le revenu prélevé à la source" holds three numbers: the base (about \
the size of the net pay), the rate in %, then the amount withheld. income_tax is the third number, \
the amount withheld (0 when the rate is 0), never the base.
- net_pay: the final amount paid to the employee after tax (NET PAYÉ, NET À PAYER, net versé).
- employer_siret: the 14 digits of the SIRET, without spaces.""",
    "bank_statement": """Document: a French bank account statement (relevé de compte).
- account_holder: the holder's name as printed (keep a title such as M or MME if printed).
- iban: as printed, without spaces. bic: as printed.
- opening_balance: SOLDE PRÉCÉDENT / solde at the start of the period. closing_balance: NOUVEAU SOLDE / \
solde at the end. Negative if the balance is "débiteur".
- transactions: every operation row, in order. Not the balances and not the totals. Each with:
  date (YYYY-MM-DD; when only day/month is printed, take the year from the statement period),
  description (the label as printed), amount signed: debits negative, credits positive.
  Debits: card payments (CB), direct debits (PRLV), cash withdrawals (RETRAIT), transfers sent \
(VIR ... EMIS), amounts in a Débit column or printed with "-". Credits: salaries and transfers \
received, cash deposits (VERSEMENT), amounts in a Crédit column or printed with "+".""",
}

_KEYWORDS = {
    "payslip": [r"BULLETIN DE (PAIE|SALAIRE)", r"SALAIRE BRUT", r"NET [ÀA] PAYER", r"COTISATIONS"],
    "bank_statement": [r"RELEV[ÉE] DE COMPTE", r"\bIBAN\b", r"SOLDE", r"\bBIC\b"],
    "identity": [
        r"PASSPORT|PASSEPORT|PASAPORTE|PASS",
        r"IDENTITY|IDENTIT[ÉE]|IDENTIDAD|HENKIL|TOTOŽ|ISIKUTUNNISTUS",
        r"DATE OF BIRTH|SURNAME|GIVEN NAMES?|NAME",
        r"^(P|I|A|C)[A-Z<][A-Z<]{3}",
    ],
}


@dataclass
class Extraction:
    doc_type: str
    data: BaseModel
    meta: CallMeta
    classified_by: str  # "keywords" or "llm"


def classify_keywords(text: str) -> str | None:
    """Document type from printed keywords, or None when no type clearly wins."""
    upper = text.upper()
    scores = {t: sum(bool(re.search(p, upper, re.MULTILINE)) for p in pats) for t, pats in _KEYWORDS.items()}
    if re.search(r"^[A-Z0-9<]{25,46}$", upper.replace(" ", ""), re.MULTILINE) and upper.count("<<") >= 2:
        scores["identity"] += 2  # a machine-readable zone
    best = max(scores, key=scores.get)
    ranked = sorted(scores.values(), reverse=True)
    return best if ranked[0] >= 2 and ranked[0] > ranked[1] else None


class Extractor:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    @staticmethod
    def prompt_hash(doc_type: str) -> str:
        return hashlib.sha256((PROMPT_VERSION + SYSTEM + GUIDES[doc_type]).encode()).hexdigest()[:12]

    def classify(self, text: str) -> tuple[str, str, CallMeta | None]:
        found = classify_keywords(text)
        if found:
            return found, "keywords", None
        user = (
            "Which kind of document is this? identity (identity card, passport), payslip, "
            f"bank_statement or other.\n\nOCR text:\n{text[:3000]}"
        )
        answer, meta = self.llm.structured(SYSTEM, user, DocumentClass, "document_class")
        return answer.doc_type, "llm", meta

    def extract(self, doc_type: str, text: str) -> tuple[BaseModel, CallMeta]:
        user = f"{GUIDES[doc_type]}\n\nOCR text:\n{text}"
        return self.llm.structured(SYSTEM, user, SCHEMAS[doc_type], doc_type)

    def run(self, text: str, doc_type: str | None = None) -> Extraction:
        how = "given"
        if doc_type is None:
            doc_type, how, _ = self.classify(text)
        if doc_type not in SCHEMAS:
            raise ValueError(f"unsupported document type: {doc_type}")
        data, meta = self.extract(doc_type, text)
        return Extraction(doc_type, data, meta, how)
