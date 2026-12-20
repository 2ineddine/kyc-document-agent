"""Field-level comparison of extracted values with the true ones.

A field is correct when it equals the truth after the normalisation of its kind:

- text (names, addresses, labels): case, accents, punctuation and titles ignored; a full name
  (payslip employee, account holder) has the same words in any order, as French documents print
  "NOM Prénom" or "Prénom NOM" and the rules compare names word by word;
- identifiers (document numbers, IBAN, SIRET, BIC): spaces and separators ignored;
- dates: same calendar date; amounts: within one cent; codes (sex, nationality): exact.

Fields absent from the truth are not scored. A missing prediction counts as wrong. Text fields
also get a similarity (normalised Levenshtein) to tell near misses (one OCR character) from
wrong values. Bank statement operations are matched one to one (same date, same amount,
similar label, a card payment's trailing dd/mm date aside) and scored by precision, recall and F1.
"""

from __future__ import annotations

import re

from rapidfuzz.distance import Levenshtein

from kyc_assistant.reading.normalize import name_tokens, norm_text
from kyc_assistant.rules.validators import compact

KIND = {
    # identity
    "document_type": "code",
    "issuing_country": "code",
    "nationality": "code",
    "sex": "code",
    "document_number": "id",
    "personal_number": "id",
    "surname": "name",
    "given_names": "name",
    "birth_date": "date",
    "issue_date": "date",
    "expiry_date": "date",
    "birth_place": "text",
    # payslip
    "employer_name": "text",
    "employer_siret": "id",
    "employee_name": "full_name",
    "employee_address": "text",
    "job_title": "text",
    "period_start": "date",
    "period_end": "date",
    "payment_date": "date",
    "gross_pay": "amount",
    "employee_contributions": "amount",
    "net_before_tax": "amount",
    "income_tax": "amount",
    "net_pay": "amount",
    # bank statement
    "bank_name": "text",
    "account_holder": "full_name",
    "holder_address": "text",
    "iban": "id",
    "bic": "id",
    "opening_balance": "amount",
    "closing_balance": "amount",
}


def normalise(kind: str, value) -> str | float | None:
    if value is None or value == "":
        return None
    if kind == "amount":
        return round(float(value), 2)
    if kind == "id":
        return compact(str(value)).replace("/", "")
    if kind == "name":
        return " ".join(name_tokens(str(value)))
    if kind == "full_name":
        return " ".join(sorted(name_tokens(str(value))))
    if kind == "text":
        return norm_text(str(value))
    if kind == "code":
        return str(value).strip().upper()
    return str(value)[:10]  # date as ISO string


def compare(field: str, truth, pred) -> tuple[bool, float]:
    """(exact match after normalisation, similarity in [0, 1])."""
    kind = KIND.get(field, "text")
    t, p = normalise(kind, truth), normalise(kind, pred)
    if p is None:
        return False, 0.0
    if kind == "amount":
        ok = abs(t - p) <= 0.011
        return ok, float(ok)
    if t == p:
        return True, 1.0
    return False, Levenshtein.normalized_similarity(str(t), str(p))


def _label(text: str | None) -> str:
    """A label without the date that card payments repeat at its end ("CB MARCHE ROCHE 18/11"): the
    operation's date is scored on its own."""
    return norm_text(re.sub(r"\s+\d{2}/\d{2}\s*$", "", text or ""))


def match_transactions(truth: list[dict], pred: list[dict], min_similarity: float = 0.8) -> dict:
    """One-to-one matching of operations: same date, same signed amount, similar label."""
    used, hits, sign_errors = set(), 0, 0
    for t in truth:
        for j, p in enumerate(pred):
            if j in used or p.get("amount") is None or p.get("date") is None:
                continue
            same_amount = abs(float(p["amount"]) - float(t["amount"])) <= 0.011
            if (
                abs(abs(float(p["amount"])) - abs(float(t["amount"]))) <= 0.011
                and not same_amount
                and str(p["date"])[:10] == str(t["date"])[:10]
            ):
                sign_errors += 1
            if not same_amount or str(p["date"])[:10] != str(t["date"])[:10]:
                continue
            sim = Levenshtein.normalized_similarity(_label(t["description"]), _label(p.get("description")))
            if sim >= min_similarity:
                used.add(j)
                hits += 1
                break
    precision = hits / len(pred) if pred else 0.0
    recall = hits / len(truth) if truth else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n_true": len(truth),
        "n_pred": len(pred),
        "matched": hits,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "sign_errors": sign_errors,
    }


def score_document(truth: dict, pred: dict | None) -> list[dict]:
    """One row per scored field."""
    rows = []
    pred = pred or {}
    for field, value in truth.items():
        if field == "transactions" or value is None:
            continue
        ok, sim = compare(field, value, pred.get(field))
        rows.append(
            {
                "field": field,
                "kind": KIND.get(field, "text"),
                "correct": ok,
                "similarity": sim,
                "truth": value,
                "pred": pred.get(field),
            }
        )
    return rows
