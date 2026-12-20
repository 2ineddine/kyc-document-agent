"""The KYC rules of configs/kyc_rules.yaml, applied to the extracted documents of one case.

Each rule returns a ``CheckResult``:

- ``pass`` / ``fail``: the rule could be run, with the evidence it used;
- ``not_verifiable``: a field the rule needs is missing (unreadable or absent document);
- ``not_applicable``: the rule does not apply (no MRZ on this document, no payslip provided).

The rules are deterministic Python: the language model reads the documents, it never decides
whether a rule passes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal

from kyc_assistant.reading import mrz as mrz_lib
from kyc_assistant.reading.normalize import names_match, norm_text
from kyc_assistant.reading.schemas import BankStatement, IdentityDocument, Payslip
from kyc_assistant.rules.screening import Screener
from kyc_assistant.rules.validators import compact, iban_is_valid, siret_is_valid

REQUIRED = {
    "identity": ["surname", "given_names", "birth_date", "expiry_date", "document_number"],
    "payslip": ["employee_name", "gross_pay", "net_pay", "period_end"],
    "bank_statement": ["account_holder", "iban", "period_end", "opening_balance", "closing_balance"],
}
CASH_WORDS = ("VERSEMENT ESPECES", "VERSEMENT ESP", "DEPOT ESPECES", "CASH DEPOSIT", "VRST ESPECES")
SALARY_WORDS = ("SALAIRE", "PAIE", "REMUNERATION", "SALARY")


@dataclass
class CheckResult:
    rule_id: str
    title: str
    severity: str
    status: str  # pass | fail | not_verifiable | not_applicable
    detail: str
    evidence: dict = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)

    @property
    def routes_to_review(self) -> bool:
        return self.severity in ("high", "medium") and self.status in ("fail", "not_verifiable")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CaseDocuments:
    identity: IdentityDocument | None = None
    payslip: Payslip | None = None
    statement: BankStatement | None = None
    mrz_lines: list[str] = field(default_factory=list)  # MRZ lines found by OCR on the identity document


# Characters OCR confuses in the MRZ font. Document numbers mix letters and digits, so a type-based
# correction is impossible there, and some swaps cancel out in the check digit (S=28 and 5 differ by
# 23: at weights 7 and 3 the sum changes by 230, a multiple of 10). Numbers are compared modulo
# these confusions.
_CONFUSABLE = str.maketrans("OQDIZSBG", "00012586")


def _ocr_key(number: str | None) -> str:
    return compact(number).translate(_CONFUSABLE)


def _d(x: Decimal | None) -> str:
    return f"{x:.2f}" if x is not None else "?"


class RuleEngine:
    def __init__(self, cfg: dict, rules: dict, screener: Screener | None):
        self.kyc = cfg["kyc"]
        self.today: date = self.kyc["onboarding_date"]
        if isinstance(self.today, str):
            self.today = date.fromisoformat(self.today)
        self.rules = rules["rules"]
        self.screener = screener
        hr = cfg["high_risk_jurisdictions"]
        self.high_risk = {norm_text(n): "call for action" for n in hr["call_for_action"]}
        self.high_risk.update({norm_text(n): "increased monitoring" for n in hr["increased_monitoring"]})
        self.tol = Decimal(str(self.kyc["amount_tolerance"]))

    def _result(self, rule_id: str, status: str, detail: str, **evidence) -> CheckResult:
        rule = self.rules[rule_id]
        ev = {k: (str(v) if isinstance(v, Decimal | date) else v) for k, v in evidence.items()}
        return CheckResult(rule_id, rule["title"], rule["severity"], status, detail, ev, rule["sources"])

    # --------------------------------------------------------------------------------------
    def run(self, docs: CaseDocuments) -> list[CheckResult]:
        out = [self.extraction_complete(docs), self.identity_present(docs), self.identity_valid(docs)]
        out += self.mrz_checks(docs)
        out += [
            self.payslip_name(docs),
            self.statement_holder(docs),
            self.same_address(docs),
            self.salary_credited(docs),
            self.payslip_arithmetic(docs),
            self.siret(docs),
            self.iban(docs),
            self.statement_balance(docs),
            self.recency(docs),
            self.sanctions(docs),
            self.high_risk_transfers(docs),
            self.cash_deposits(docs),
        ]
        return out

    def extraction_complete(self, docs: CaseDocuments) -> CheckResult:
        missing = []
        for kind, obj in (
            ("identity", docs.identity),
            ("payslip", docs.payslip),
            ("bank_statement", docs.statement),
        ):
            if obj is None:
                missing.append(f"{kind}: document missing")
                continue
            missing += [f"{kind}.{f}" for f in REQUIRED[kind] if getattr(obj, f) in (None, "")]
        if missing:
            return self._result("EX-01", "not_verifiable", "Missing: " + ", ".join(missing), missing=missing)
        return self._result("EX-01", "pass", "All required fields were read")

    def identity_present(self, docs: CaseDocuments) -> CheckResult:
        idd = docs.identity
        if idd is None:
            return self._result("ID-01", "fail", "No identity document in the case")
        kind = idd.document_type or (
            "passport" if docs.mrz_lines[:1] and docs.mrz_lines[0].startswith("P") else None
        )
        if kind in ("passport", "id_card", "residence_permit"):
            return self._result("ID-01", "pass", f"Identity document: {kind}", document_type=kind)
        return self._result("ID-01", "not_verifiable", f"Document type not recognised: {kind}")

    def identity_valid(self, docs: CaseDocuments) -> CheckResult:
        idd = docs.identity
        if idd is None or idd.expiry_date is None:
            return self._result("ID-02", "not_verifiable", "No expiry date read")
        if idd.expiry_date < self.today:
            return self._result(
                "ID-02",
                "fail",
                f"Expired on {idd.expiry_date} (onboarding {self.today})",
                expiry_date=idd.expiry_date,
            )
        return self._result("ID-02", "pass", f"Valid until {idd.expiry_date}", expiry_date=idd.expiry_date)

    def mrz_checks(self, docs: CaseDocuments) -> list[CheckResult]:
        parsed = mrz_lib.parse(docs.mrz_lines, self.today) if docs.mrz_lines else None
        if parsed is None:
            na = "No machine-readable zone found on the document"
            return [self._result("ID-03", "not_applicable", na), self._result("ID-04", "not_applicable", na)]
        failed = parsed.failed_checks()
        r3 = (
            self._result(
                "ID-03", "fail", "Wrong check digit(s): " + ", ".join(failed), mrz=parsed.lines, failed=failed
            )
            if failed
            else self._result(
                "ID-03", "pass", f"{parsed.format} MRZ, all check digits correct", mrz=parsed.lines
            )
        )
        idd = docs.identity
        if idd is None:
            return [r3, self._result("ID-04", "not_verifiable", "No visual zone extracted")]
        mismatches = []
        if idd.document_number and _ocr_key(idd.document_number) != _ocr_key(parsed.document_number):
            mismatches.append(f"document number {idd.document_number} vs MRZ {parsed.document_number}")
        if idd.birth_date and parsed.birth_date and idd.birth_date != parsed.birth_date:
            mismatches.append(f"birth date {idd.birth_date} vs MRZ {parsed.birth_date}")
        if idd.expiry_date and parsed.expiry_date and idd.expiry_date != parsed.expiry_date:
            mismatches.append(f"expiry date {idd.expiry_date} vs MRZ {parsed.expiry_date}")
        viz_surname = mrz_lib.transliterate(idd.surname or "").replace("<", "")
        mrz_surname = parsed.surname.replace(" ", "")
        if (
            viz_surname
            and mrz_surname
            and not (viz_surname.startswith(mrz_surname) or mrz_surname.startswith(viz_surname))
        ):
            mismatches.append(f"surname {idd.surname} vs MRZ {parsed.surname}")
        if mismatches:
            return [r3, self._result("ID-04", "fail", "; ".join(mismatches), mismatches=mismatches)]
        return [r3, self._result("ID-04", "pass", "Visual zone and MRZ agree")]

    def _name_rule(self, rule_id: str, other: str | None, what: str, docs: CaseDocuments) -> CheckResult:
        idd = docs.identity
        if idd is None or not idd.surname or not other:
            return self._result(
                rule_id, "not_verifiable", f"Missing name on the identity document or the {what}"
            )
        ok = names_match(idd.surname, idd.given_names, other, self.kyc["name_token_similarity"])
        identity_name = f"{idd.given_names or ''} {idd.surname}".strip()
        detail = f"{what}: '{other}' vs identity '{identity_name}'"
        return self._result(rule_id, "pass" if ok else "fail", detail, other=other, identity=identity_name)

    def payslip_name(self, docs: CaseDocuments) -> CheckResult:
        if docs.payslip is None:
            return self._result("XD-01", "not_verifiable", "No payslip")
        return self._name_rule("XD-01", docs.payslip.employee_name, "payslip", docs)

    def statement_holder(self, docs: CaseDocuments) -> CheckResult:
        if docs.statement is None:
            return self._result("XD-02", "not_verifiable", "No bank statement")
        return self._name_rule("XD-02", docs.statement.account_holder, "statement", docs)

    def same_address(self, docs: CaseDocuments) -> CheckResult:
        a = docs.payslip.employee_address if docs.payslip else None
        b = docs.statement.holder_address if docs.statement else None
        if not a or not b:
            return self._result("XD-03", "not_verifiable", "Address missing on the payslip or the statement")
        from rapidfuzz import fuzz

        score = fuzz.token_set_ratio(norm_text(a), norm_text(b))
        return self._result(
            "XD-03",
            "pass" if score >= 85 else "fail",
            f"Address similarity {score:.0f}/100",
            payslip=a,
            statement=b,
        )

    def salary_credited(self, docs: CaseDocuments) -> CheckResult:
        if docs.payslip is None or docs.statement is None or docs.payslip.net_pay is None:
            return self._result("XD-04", "not_verifiable", "Net pay or statement missing")
        net = docs.payslip.net_pay
        credits = [t for t in docs.statement.transactions if t.amount is not None and t.amount > 0]
        same = [t for t in credits if abs(t.amount - net) <= self.tol]
        if same:
            return self._result("XD-04", "pass", f"Net pay {_d(net)} credited on {same[0].date}", net_pay=net)
        salaries = [t for t in credits if any(w in norm_text(t.description) for w in SALARY_WORDS)]
        if salaries:
            amounts = ", ".join(_d(t.amount) for t in salaries)
            return self._result(
                "XD-04",
                "fail",
                f"Payslip net pay {_d(net)}, salary credited {amounts}",
                net_pay=net,
                credited=[_d(t.amount) for t in salaries],
            )
        return self._result(
            "XD-04", "fail", f"No credit of the net pay {_d(net)} on the statement", net_pay=net
        )

    def payslip_arithmetic(self, docs: CaseDocuments) -> CheckResult:
        p = docs.payslip
        if p is None or None in (p.gross_pay, p.employee_contributions, p.net_before_tax, p.net_pay):
            return self._result("DI-01", "not_verifiable", "Payslip totals missing")
        tax = p.income_tax or Decimal("0")
        gaps = []
        if abs(p.gross_pay - p.employee_contributions - p.net_before_tax) > self.tol:
            gaps.append(
                f"gross {_d(p.gross_pay)} - contributions {_d(p.employee_contributions)} "
                f"!= net before tax {_d(p.net_before_tax)}"
            )
        if abs(p.net_before_tax - tax - p.net_pay) > self.tol:
            gaps.append(f"net before tax {_d(p.net_before_tax)} - tax {_d(tax)} != net paid {_d(p.net_pay)}")
        if gaps:
            return self._result("DI-01", "fail", "; ".join(gaps))
        return self._result("DI-01", "pass", "Gross, contributions, tax and net paid add up")

    def siret(self, docs: CaseDocuments) -> CheckResult:
        siret = docs.payslip.employer_siret if docs.payslip else None
        if not siret:
            return self._result("DI-02", "not_verifiable", "No SIRET read")
        ok = siret_is_valid(siret)
        return self._result(
            "DI-02", "pass" if ok else "fail", f"SIRET {siret} {'valid' if ok else 'invalid'}"
        )

    def iban(self, docs: CaseDocuments) -> CheckResult:
        iban = docs.statement.iban if docs.statement else None
        if not iban:
            return self._result("DI-03", "not_verifiable", "No IBAN read")
        ok = iban_is_valid(iban)
        return self._result(
            "DI-03",
            "pass" if ok else "fail",
            f"IBAN {compact(iban)} check digits {'correct' if ok else 'wrong'}",
        )

    def statement_balance(self, docs: CaseDocuments) -> CheckResult:
        s = docs.statement
        if s is None or s.opening_balance is None or s.closing_balance is None or not s.transactions:
            return self._result("DI-04", "not_verifiable", "Balances or operations missing")
        if any(t.amount is None for t in s.transactions):
            return self._result("DI-04", "not_verifiable", "An operation has no amount")
        total = sum((t.amount for t in s.transactions), Decimal("0"))
        expected = s.opening_balance + total
        if abs(expected - s.closing_balance) > self.tol:
            return self._result(
                "DI-04",
                "fail",
                f"Opening {_d(s.opening_balance)} + operations {_d(total)} = "
                f"{_d(expected)}, printed closing balance {_d(s.closing_balance)}",
            )
        return self._result("DI-04", "pass", f"{len(s.transactions)} operations reconcile the balances")

    def recency(self, docs: CaseDocuments) -> CheckResult:
        limit = self.kyc["max_document_age_days"]
        ends = {
            "payslip": docs.payslip.period_end if docs.payslip else None,
            "statement": docs.statement.period_end if docs.statement else None,
        }
        if None in ends.values():
            return self._result(
                "DI-05", "not_verifiable", "End of period missing on the payslip or the statement"
            )
        old = {k: (self.today - d).days for k, d in ends.items() if (self.today - d).days > limit}
        future = [k for k, d in ends.items() if d > self.today]
        if old or future:
            parts = [f"{k} {days} days old" for k, days in old.items()] + [
                f"{k} dated in the future" for k in future
            ]
            return self._result("DI-05", "fail", "; ".join(parts), **{k: str(v) for k, v in ends.items()})
        return self._result("DI-05", "pass", f"Both documents within {limit} days")

    def sanctions(self, docs: CaseDocuments) -> CheckResult:
        idd = docs.identity
        if self.screener is None:
            return self._result("AML-01", "not_verifiable", "Sanctions list not loaded")
        if idd is None or not idd.surname:
            return self._result("AML-01", "not_verifiable", "No name to screen")
        name = f"{idd.given_names or ''} {idd.surname}"
        hits = self.screener.screen(name, idd.birth_date)
        if hits:
            h = hits[0]
            dob = {
                True: "same date of birth",
                False: "different date of birth",
                None: "no date of birth to compare",
            }
            return self._result(
                "AML-01",
                "fail",
                f"Potential match: {h.person.full_name} ({h.person.reference}, {h.person.list_type}), "
                f"name score {h.score:.0f}, {dob[h.birth_date_match]}",
                reference=h.person.reference,
                listed_name=h.person.full_name,
                score=h.score,
                birth_date_match=h.birth_date_match,
                hits=len(hits),
            )
        return self._result(
            "AML-01", "pass", f"No match among {len(self.screener.people)} listed individuals"
        )

    def high_risk_transfers(self, docs: CaseDocuments) -> CheckResult:
        if docs.statement is None:
            return self._result("AML-02", "not_verifiable", "No bank statement")
        flagged = []
        for t in docs.statement.transactions:
            words = f" {norm_text(t.description)} "
            for name, status in self.high_risk.items():
                if f" {name} " in words:
                    flagged.append(
                        {
                            "date": str(t.date),
                            "description": t.description,
                            "amount": _d(t.amount),
                            "jurisdiction": name,
                            "fatf": status,
                        }
                    )
                    break
        if flagged:
            items = "; ".join(
                f"{f['amount']} on {f['date']} ({f['jurisdiction']}, FATF {f['fatf']})" for f in flagged
            )
            return self._result("AML-02", "fail", items, transfers=flagged)
        return self._result("AML-02", "pass", "No operation names a FATF-listed jurisdiction")

    def cash_deposits(self, docs: CaseDocuments) -> CheckResult:
        if docs.statement is None:
            return self._result("AML-03", "not_verifiable", "No bank statement")
        cash = [
            t
            for t in docs.statement.transactions
            if t.amount and t.amount > 0 and any(w in norm_text(t.description) for w in CASH_WORDS)
        ]
        total = sum((t.amount for t in cash), Decimal("0"))
        big = [t for t in cash if t.amount >= Decimal(str(self.kyc["cash_single_deposit"]))]
        net = docs.payslip.net_pay if docs.payslip else None
        ratio = float(total / net) if net else None
        if big or (ratio is not None and ratio > self.kyc["cash_to_income_ratio"]):
            share = f" = {ratio:.0%} of the monthly net pay" if ratio is not None else ""
            return self._result(
                "AML-03",
                "fail",
                f"{len(cash)} cash deposit(s), total {_d(total)}{share}",
                deposits=[_d(t.amount) for t in cash],
                total=total,
            )
        if net is None and cash:
            return self._result("AML-03", "not_verifiable", f"Cash deposits {_d(total)}, income unknown")
        return self._result("AML-03", "pass", f"Cash deposits {_d(total)}" if cash else "No cash deposits")
