"""Pydantic schemas of the extracted documents.

The model's answer must validate against these classes. Their JSON schemas are sent to the
server as a constrained-decoding grammar (``response_format = json_schema``), so the model cannot
produce malformed JSON; Pydantic then checks types and normalises formats.

Dates and amounts accept the formats printed on European documents ("12.03.1985",
"12 MAR 1985", "1 234,56") and are stored as ``date`` and ``Decimal``. Their JSON schema stays
simple (a string, a number), which small models follow more reliably.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, PlainSerializer, WithJsonSchema

_MONTHS = {
    # English, French, and the month abbreviations printed on ICAO documents
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
    "JANV": 1,
    "FEV": 2,
    "FEVR": 2,
    "MARS": 3,
    "AVR": 4,
    "MAI": 5,
    "JUIN": 6,
    "JUIL": 7,
    "AOUT": 8,
    "SEPT": 9,
    "DEC.": 12,
    "JANVIER": 1,
    "FEVRIER": 2,
    "AVRIL": 4,
    "JUILLET": 7,
    "SEPTEMBRE": 9,
    "OCTOBRE": 10,
    "NOVEMBRE": 11,
    "DECEMBRE": 12,
}
_ACCENTS = str.maketrans("ÉÈÊËÛÙÔÎÏÂÀÇ", "EEEEUUOIIAAC")


def parse_date(value: object) -> date | None:
    """ISO dates and the day-first formats of European documents."""
    if value is None or isinstance(value, date):
        return value
    text = str(value).strip().rstrip(".").upper().translate(_ACCENTS)
    if not text or text in {"NULL", "NONE", "N/A", "-"}:
        return None
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    m = re.fullmatch(r"(\d{1,2})\s*[./\s-]\s*(\d{1,2})\s*[./\s-]\s*(\d{4})", text)
    if m:
        return date(int(m[3]), int(m[2]), int(m[1]))
    m = re.fullmatch(
        r"(\d{1,2})\s*[\s/.-]?\s*([A-Z]{3,9})\.?(?:/[A-Z]{3,9}\.?)?\s*[\s/.-]?\s*(\d{2}|\d{4})", text
    )
    if m and m[2] in _MONTHS:
        year = int(m[3])
        if year < 100:
            year += 2000 if year <= 40 else 1900
        return date(year, _MONTHS[m[2]], int(m[1]))
    raise ValueError(f"not a date: {value!r} (expected YYYY-MM-DD)")


def parse_money(value: object) -> Decimal | None:
    """Amounts as numbers or as printed: '1 234,56', '1.234,56 EUR', '-45.10'."""
    if value is None or isinstance(value, Decimal):
        return value
    if isinstance(value, int | float):
        return Decimal(str(round(value, 2)))
    text = re.sub(r"[^\d,.\-+]", "", str(value).replace(" ", "").replace("\xa0", ""))
    if not text:
        return None
    if "," in text and "." in text:  # the last separator is the decimal one
        text = (
            text.replace(".", "").replace(",", ".")
            if text.rfind(",") > text.rfind(".")
            else text.replace(",", "")
        )
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return Decimal(text).quantize(Decimal("0.01"))
    except InvalidOperation as err:
        raise ValueError(f"not an amount: {value!r}") from err


IsoDate = Annotated[
    date | None,
    BeforeValidator(parse_date),
    PlainSerializer(lambda d: d.isoformat() if d else None),
    WithJsonSchema({"anyOf": [{"type": "string", "description": "YYYY-MM-DD"}, {"type": "null"}]}),
]
Money = Annotated[
    Decimal | None,
    BeforeValidator(parse_money),
    PlainSerializer(lambda d: float(d) if d is not None else None),
    WithJsonSchema({"anyOf": [{"type": "number"}, {"type": "null"}]}),
]


class _Doc(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class IdentityDocument(_Doc):
    """Identity card or passport: visual inspection zone and machine-readable zone."""

    document_type: Literal["id_card", "passport", "residence_permit", "other"] | None = Field(
        None, description="Kind of identity document"
    )
    issuing_country: str | None = Field(None, description="Issuing state, ISO 3166-1 alpha-3 code (e.g. FRA)")
    document_number: str | None = Field(None, description="Number of the card or passport booklet")
    personal_number: str | None = Field(
        None, description="National identification / personal number of the holder, if printed separately"
    )
    surname: str | None = Field(None, description="Surname(s), in Latin characters, as printed")
    given_names: str | None = Field(None, description="Given name(s), in Latin characters, as printed")
    sex: Literal["M", "F", "X"] | None = None
    nationality: str | None = Field(None, description="Nationality, ISO 3166-1 alpha-3 code (e.g. FRA)")
    birth_date: IsoDate = None
    birth_place: str | None = None
    issue_date: IsoDate = None
    expiry_date: IsoDate = None


class Payslip(_Doc):
    """French payslip (bulletin de paie)."""

    employer_name: str | None = None
    employer_siret: str | None = Field(None, description="14-digit SIRET number of the employer")
    employee_name: str | None = Field(None, description="Employee's full name as printed")
    employee_address: str | None = Field(None, description="Employee's postal address on one line")
    job_title: str | None = None
    period_start: IsoDate = None
    period_end: IsoDate = None
    payment_date: IsoDate = None
    gross_pay: Money = Field(None, description="Salaire brut")
    employee_contributions: Money = Field(
        None, description="Total des cotisations et contributions salariales"
    )
    net_before_tax: Money = Field(None, description="Net à payer avant impôt sur le revenu")
    income_tax: Money = Field(None, description="Impôt sur le revenu prélevé à la source")
    net_pay: Money = Field(None, description="Net payé / net versé au salarié")


class Transaction(_Doc):
    date: IsoDate = None
    description: str | None = Field(None, description="Libellé, as printed")
    amount: Money = Field(None, description="Signed amount: credits positive, debits negative")


class BankStatement(_Doc):
    """Monthly bank account statement (relevé de compte)."""

    bank_name: str | None = None
    account_holder: str | None = Field(None, description="Account holder's full name as printed")
    holder_address: str | None = Field(None, description="Account holder's postal address on one line")
    iban: str | None = None
    bic: str | None = None
    period_start: IsoDate = None
    period_end: IsoDate = None
    opening_balance: Money = Field(None, description="Solde précédent / ancien solde (negative if debit)")
    closing_balance: Money = Field(None, description="Nouveau solde / solde final (negative if debit)")
    transactions: list[Transaction] = Field(default_factory=list)


DocType = Literal["identity", "payslip", "bank_statement"]
SCHEMAS: dict[str, type[_Doc]] = {
    "identity": IdentityDocument,
    "payslip": Payslip,
    "bank_statement": BankStatement,
}


class DocumentClass(BaseModel):
    """Answer of the classification prompt, used when the keyword rules are not conclusive."""

    doc_type: Literal["identity", "payslip", "bank_statement", "other"]
