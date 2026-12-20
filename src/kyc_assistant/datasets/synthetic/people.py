"""Synthetic customers and the true content of their three documents.

Every customer has an identity document issued by Utopia (UTO, the fictitious state ICAO
Doc 9303 uses for its specimens), a French payslip and a French bank statement, all consistent
with each other. Employers, banks and merchants are invented; identifiers (MRZ, IBAN, RIB key,
SIRET) carry valid check digits.

An anomalous case changes exactly one thing (see ``ANOMALIES``), the way a forger or a risky
customer would, so that each KYC rule can be tested against what it is meant to catch.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from faker import Faker

from kyc_assistant.reading import mrz
from kyc_assistant.rules.validators import luhn_complete, make_iban, rib_key

CENT = Decimal("0.01")
PMSS = Decimal("4005")  # monthly social security ceiling (plafond mensuel), order of magnitude for 2026

# Anomaly -> the rule expected to catch it (configs/kyc_rules.yaml)
ANOMALIES = {
    "expired_id": "ID-02",
    "mrz_tampered": "ID-03",
    "name_mismatch_payslip": "XD-01",
    "name_mismatch_statement": "XD-02",
    "payslip_arithmetic": "DI-01",
    "salary_mismatch": "XD-04",
    "statement_unbalanced": "DI-04",
    "invalid_iban": "DI-03",
    "stale_statement": "DI-05",
    "cash_deposits": "AML-03",
    "high_risk_transfer": "AML-02",
    "sanctions_hit": "AML-01",
}
# For mrz_tampered, either rule shows the tampering: a wrong check digit (ID-03) or a printed
# field that no longer matches the MRZ (ID-04).
ALTERNATIVE_RULES = {"mrz_tampered": {"ID-03", "ID-04"}}

BANKS = [
    # (name, BIC, bank code) - invented; bank codes start with 9, which no French bank uses here
    ("Banque Exemple", "BEXMFRPPXXX", "91240"),
    ("Banque des Tilleuls", "TILLFRP1XXX", "93305"),
    ("Crédit du Val", "CRVAFRPPXXX", "95870"),
    ("Caisse Fictive d'Épargne", "CFEPFRPPXXX", "96012"),
    ("Néobanque Démo", "NEODFRP2XXX", "98810"),
]
JOBS = [
    "Technicien de maintenance",
    "Comptable",
    "Infirmière",
    "Développeur",
    "Chargé de clientèle",
    "Assistante de direction",
    "Chef de projet",
    "Magasinier",
    "Commercial",
    "Professeur des écoles",
    "Agent de sécurité",
    "Pharmacien",
    "Analyste financier",
    "Cuisinier",
    "Responsable logistique",
]
LOCALES = ["fr_FR"] * 6 + ["es_ES", "it_IT", "de_DE", "pt_PT", "nl_NL", "pl_PL"]
SHOPS = ["SUPERMARCHE", "MARCHE", "EPICERIE", "BOULANGERIE"]
MONTHS_FR = [
    "",
    "JANVIER",
    "FEVRIER",
    "MARS",
    "AVRIL",
    "MAI",
    "JUIN",
    "JUILLET",
    "AOUT",
    "SEPTEMBRE",
    "OCTOBRE",
    "NOVEMBRE",
    "DECEMBRE",
]


def money(x: float | Decimal) -> Decimal:
    return Decimal(str(x)).quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass
class Person:
    surname: str
    given_names: str
    sex: str
    birth_date: date
    birth_place: str
    title: str  # M. / Mme
    street: str
    postal_code: str
    city: str

    @property
    def address(self) -> str:
        return f"{self.street}, {self.postal_code} {self.city}"


@dataclass
class Case:
    case_id: str
    person: Person
    anomaly: str | None
    identity: dict
    payslip: dict
    statement: dict
    # what is printed but not extracted: the MRZ lines, the payslip's detail lines
    identity_print: dict = field(default_factory=dict)
    payslip_print: dict = field(default_factory=dict)
    statement_print: dict = field(default_factory=dict)

    @property
    def expected_rules(self) -> set[str]:
        if self.anomaly is None:
            return set()
        return ALTERNATIVE_RULES.get(self.anomaly, {ANOMALIES[self.anomaly]})


class Generator:
    def __init__(
        self,
        seed: int,
        onboarding: date,
        sanctioned: list[dict] | None = None,
        high_risk_countries: list[str] | None = None,
    ):
        self.rng = random.Random(seed)
        self.fakers = {loc: Faker(loc) for loc in sorted(set(LOCALES))}  # sorted: set order changes per run
        for i, f in enumerate(self.fakers.values()):
            f.seed_instance(seed + i)
        self.fr = self.fakers["fr_FR"]
        self.onboarding = onboarding
        self.sanctioned = sanctioned or []
        self.high_risk = high_risk_countries or ["IRAN", "MYANMAR", "COREE DU NORD"]

    # --- people -------------------------------------------------------------------------
    def person(self) -> Person:
        rng = self.rng
        fake = self.fakers[rng.choice(LOCALES)]
        sex = rng.choice("MF")
        first = fake.first_name_male() if sex == "M" else fake.first_name_female()
        given = (
            first
            if rng.random() < 0.6
            else f"{first} {fake.first_name_male() if sex == 'M' else fake.first_name_female()}"
        )
        surname = fake.last_name()
        if rng.random() < 0.08:
            surname = f"{surname}-{fake.last_name()}"
        age_days = rng.randint(19 * 365, 72 * 365)
        return Person(
            surname=surname,
            given_names=given,
            sex=sex,
            birth_date=self.onboarding - timedelta(days=age_days),
            birth_place=self.fr.city().upper(),
            title="M." if sex == "M" else "Mme",
            street=self.fr.street_address().replace(",", ""),
            postal_code=self.fr.postcode(),
            city=self.fr.city(),
        )

    # --- identity document ------------------------------------------------------------
    def identity(self, p: Person, expired: bool = False) -> tuple[dict, dict]:
        rng = self.rng
        kind = rng.choice(["id_card", "passport"])
        if expired:
            expiry = self.onboarding - timedelta(days=rng.randint(20, 700))
        else:
            expiry = self.onboarding + timedelta(days=rng.randint(120, 9 * 365))
        issue = (
            expiry.replace(year=expiry.year - 10)
            if not (expiry.month == 2 and expiry.day == 29)
            else date(expiry.year - 10, 2, 28)
        )
        letters = "ABCDEFGHJKLMNPRSTUVWXYZ"
        number = "".join(rng.choice(letters) for _ in range(2)) + "".join(
            rng.choice("0123456789") for _ in range(7)
        )
        truth = {
            "document_type": kind,
            "issuing_country": "UTO",
            "document_number": number,
            "surname": p.surname.upper(),
            "given_names": p.given_names.upper(),
            "sex": p.sex,
            "nationality": "UTO",
            "birth_date": p.birth_date,
            "birth_place": p.birth_place,
            "issue_date": issue,
            "expiry_date": expiry,
        }
        if kind == "id_card":
            lines = mrz.build_td1(
                "ID", "UTO", number, p.birth_date, p.sex, expiry, "UTO", p.surname, p.given_names
            )
        else:
            lines = mrz.build_td3("UTO", number, p.birth_date, p.sex, expiry, "UTO", p.surname, p.given_names)
        return truth, {"mrz": lines, "date_style": rng.choice(["dots", "spaces", "month"])}

    # --- payslip ----------------------------------------------------------------------
    def employer(self) -> dict:
        rng = self.rng
        siren = luhn_complete("".join(rng.choice("0123456789") for _ in range(8)))
        siret = luhn_complete(siren + "".join(rng.choice("0123456789") for _ in range(4)))
        name = self.fr.company().upper().replace(",", "")
        if not name.endswith((" SA", " SAS", " SARL", " FILS", " S.A.", " S.A.R.L.")):
            name += rng.choice([" SAS", " SARL", ""])
        return {
            "name": name,
            "siret": siret,
            "naf": f"{rng.randint(10, 96)}.{rng.randint(10, 99)}{rng.choice('ABCZ')}",
            "address": f"{self.fr.street_address().replace(',', '')}, {self.fr.postcode()} {self.fr.city()}",
        }

    def payslip(
        self, p: Person, employer: dict, period_end: date, gross: Decimal | None = None
    ) -> tuple[dict, dict]:
        rng = self.rng
        gross = gross or money(
            rng.choice([rng.uniform(1830, 2600), rng.uniform(2600, 4200), rng.uniform(4200, 6500)])
        )
        capped = min(gross, PMSS)
        csg_base = money(gross * Decimal("0.9825"))
        lines = [
            ("Complémentaire santé", None, None, money(rng.choice([22.4, 31.75, 38.2, 45.0]))),
            ("Sécurité sociale plafonnée", capped, Decimal("6.90"), None),
            ("Sécurité sociale déplafonnée", gross, Decimal("0.40"), None),
            ("Complémentaire Tranche 1", capped, Decimal("4.01"), None),
        ]
        if gross > PMSS:
            lines.append(("Complémentaire Tranche 2", gross - PMSS, Decimal("9.72"), None))
        lines += [
            ("CSG déductible de l'impôt sur le revenu", csg_base, Decimal("6.80"), None),
            ("CSG/CRDS non déductible de l'impôt", csg_base, Decimal("2.90"), None),
        ]
        detail = []
        for label, base, rate, amount in lines:
            amount = amount if amount is not None else money(base * rate / 100)
            detail.append(
                {
                    "label": label,
                    "base": base,
                    "rate": rate,
                    "amount": amount,
                    "employer": money(amount * Decimal(str(rng.uniform(1.2, 2.4)))),
                }
            )
        contributions = sum((d["amount"] for d in detail), Decimal("0"))
        net_before_tax = gross - contributions
        csg_nd = detail[-1]["amount"]
        taxable = net_before_tax + csg_nd
        tax_rate = Decimal(rng.choice(["0.0", "1.5", "2.9", "4.2", "5.8", "7.5", "9.1", "11.3"]))
        tax = money(taxable * tax_rate / 100)
        net_pay = net_before_tax - tax
        start = period_end.replace(day=1)
        payment = period_end - timedelta(days=rng.choice([0, 0, 1, 2]))
        truth = {
            "employer_name": employer["name"],
            "employer_siret": employer["siret"],
            "employee_name": f"{p.surname.upper()} {p.given_names.split()[0]}",
            "employee_address": p.address,
            "job_title": rng.choice(JOBS),
            "period_start": start,
            "period_end": period_end,
            "payment_date": payment,
            "gross_pay": gross,
            "employee_contributions": contributions,
            "net_before_tax": net_before_tax,
            "income_tax": tax,
            "net_pay": net_pay,
        }
        printed = {
            "employer": employer,
            "detail": detail,
            "taxable": taxable,
            "tax_rate": tax_rate,
            "title": p.title,
            "entry_date": self.onboarding - timedelta(days=rng.randint(200, 6000)),
            "layout": rng.choice(["classic", "clarified"]),
        }
        return truth, printed

    # --- bank statement ---------------------------------------------------------------
    def statement(
        self,
        p: Person,
        employer: dict,
        period_end: date,
        salary: Decimal,
        salary_date: date,
        holder: str | None = None,
    ) -> tuple[dict, dict]:
        rng = self.rng
        bank_name, bic, bank_code = rng.choice(BANKS)
        branch = f"{rng.randint(1, 99999):05d}"
        account = f"{rng.randint(0, 10**11 - 1):011d}"
        iban = make_iban("FR", bank_code + branch + account + rib_key(bank_code, branch, account))
        start = period_end.replace(day=1)
        days = (period_end - start).days

        def day() -> date:
            return start + timedelta(days=rng.randint(0, days))

        month = MONTHS_FR[salary_date.month]
        tx = [(salary_date, f"VIR SEPA SALAIRE {month} {salary_date.year} /DE {employer['name']}", salary)]
        rent = money(float(salary) * rng.uniform(0.22, 0.38))
        tx.append(
            (
                start + timedelta(days=rng.randint(1, 5)),
                f"PRLV SEPA {self.fr.last_name().upper()} IMMOBILIER LOYER",
                -rent,
            )
        )
        merchants = [self.fr.last_name().upper() for _ in range(6)]
        for _ in range(rng.randint(3, 6)):
            d = day()
            tx.append(
                (
                    d,
                    f"CB {rng.choice(SHOPS)} {rng.choice(merchants)} {d:%d/%m}",
                    -money(rng.uniform(4, 140)),
                )
            )
        tx.append(
            (
                day(),
                f"PRLV SEPA {rng.choice(['ENERGIE', 'ELECTRICITE', 'GAZ'])} {self.fr.last_name().upper()}",
                -money(rng.uniform(35, 140)),
            )
        )
        tx.append((day(), f"PRLV SEPA TELECOM {self.fr.last_name().upper()}", -money(rng.uniform(12, 45))))
        if rng.random() < 0.7:
            tx.append((day(), f"RETRAIT DAB {p.city.upper()}", -money(rng.choice([20, 40, 50, 60, 80, 100]))))
        if rng.random() < 0.5:
            tx.append((day(), "VIR SEPA EMIS VERS LIVRET A", -money(rng.choice([50, 100, 150, 200, 300]))))
        if rng.random() < 0.4:
            tx.append((day(), f"CB ASSURANCE {self.fr.last_name().upper()}", -money(rng.uniform(15, 70))))
        opening = money(rng.uniform(150, 4500))
        tx.sort(key=lambda t: t[0])
        transactions = [{"date": d, "description": desc, "amount": amt} for d, desc, amt in tx]
        closing = opening + sum((t["amount"] for t in transactions), Decimal("0"))
        holder = holder or f"{p.title.upper().rstrip('.')} {p.surname.upper()} {p.given_names.upper()}"
        truth = {
            "bank_name": bank_name,
            "account_holder": holder,
            "holder_address": p.address,
            "iban": iban,
            "bic": bic,
            "period_start": start,
            "period_end": period_end,
            "opening_balance": opening,
            "closing_balance": closing,
            "transactions": transactions,
        }
        return truth, {"layout": rng.choice(["columns", "signed"]), "agency": f"Agence {self.fr.city()}"}

    @staticmethod
    def rebalance(statement: dict) -> None:
        statement["transactions"].sort(key=lambda t: t["date"])
        statement["closing_balance"] = statement["opening_balance"] + sum(
            (t["amount"] for t in statement["transactions"]), Decimal("0")
        )

    # --- cases --------------------------------------------------------------------------
    def case(self, case_id: str, anomaly: str | None = None) -> Case:
        rng = self.rng
        p = self.person()
        if anomaly == "sanctions_hit" and self.sanctioned:
            entry = rng.choice(self.sanctioned)
            p.given_names, p.surname = entry["given_names"].title(), entry["surname"].title()
            if entry.get("birth_date"):
                p.birth_date = entry["birth_date"]
        employer = self.employer()
        month_end = self.onboarding.replace(day=1) - timedelta(days=1)  # last month before onboarding
        identity, id_print = self.identity(p, expired=anomaly == "expired_id")
        payslip, pay_print = self.payslip(p, employer, month_end)
        statement_end = month_end
        if anomaly == "stale_statement":
            statement_end = (month_end.replace(day=1) - timedelta(days=rng.randint(100, 160))).replace(day=1)
            statement_end = (statement_end + timedelta(days=32)).replace(day=1) - timedelta(days=1)
        salary_date = (
            payslip["payment_date"] if anomaly != "stale_statement" else statement_end - timedelta(days=1)
        )
        statement, st_print = self.statement(p, employer, statement_end, payslip["net_pay"], salary_date)

        if anomaly == "mrz_tampered":
            if rng.random() < 0.5:  # the printed birth date was changed, the MRZ was not
                identity["birth_date"] = identity["birth_date"] - timedelta(days=rng.randint(400, 3000))
            else:  # one character of the MRZ was changed: a check digit no longer matches
                lines = id_print["mrz"]
                i = 1 if identity["document_type"] == "passport" else 0
                pos = 3 if i == 1 else 8  # inside the document number
                old = lines[i][pos]
                new = rng.choice([c for c in "0123456789" if c != old])
                lines[i] = lines[i][:pos] + new + lines[i][pos + 1 :]
                # keep the printed number in step with the MRZ: only the check digit is wrong
                identity["document_number"] = (lines[i][:9] if i == 1 else lines[i][5:14]).replace("<", "")
        elif anomaly == "name_mismatch_payslip":
            other = self.person()
            payslip["employee_name"] = f"{other.surname.upper()} {p.given_names.split()[0]}"
        elif anomaly == "name_mismatch_statement":
            other = self.person()
            statement["account_holder"] = (
                f"{other.title.upper().rstrip('.')} {other.surname.upper()} {other.given_names.upper()}"
            )
        elif anomaly == "payslip_arithmetic":
            payslip["net_pay"] = payslip["net_pay"] + money(rng.uniform(300, 900))
        elif anomaly == "salary_mismatch":
            richer, pay_print = self.payslip(
                p, employer, month_end, gross=money(payslip["gross_pay"] * Decimal("1.45"))
            )
            richer["job_title"] = payslip["job_title"]
            payslip = richer  # a well-made fake payslip: consistent, but not what the bank paid in
        elif anomaly == "statement_unbalanced":
            statement["closing_balance"] = statement["closing_balance"] + money(rng.uniform(250, 2500))
        elif anomaly == "invalid_iban":
            iban = statement["iban"]
            pos = rng.randint(8, len(iban) - 1)
            statement["iban"] = (
                iban[:pos] + rng.choice([c for c in "0123456789" if c != iban[pos]]) + iban[pos + 1 :]
            )
        elif anomaly == "cash_deposits":
            net = float(payslip["net_pay"])
            n = rng.randint(3, 4)
            for _ in range(n):
                d = statement["period_start"] + timedelta(days=rng.randint(0, 27))
                statement["transactions"].append(
                    {
                        "date": d,
                        "description": f"VERSEMENT ESPECES {st_print['agency'].upper()}",
                        "amount": money(rng.uniform(0.25, 0.45) * net + rng.choice([0, 500, 900])),
                    }
                )
            self.rebalance(statement)
        elif anomaly == "high_risk_transfer":
            country = rng.choice(self.high_risk)
            other = self.person()
            d = statement["period_start"] + timedelta(days=rng.randint(2, 26))
            statement["transactions"].append(
                {
                    "date": d,
                    "description": f"VIR INTERNATIONAL EMIS /PAYS {country} /BENEF {other.surname.upper()}",
                    "amount": -money(rng.uniform(0.3, 0.9) * float(payslip["net_pay"])),
                }
            )
            self.rebalance(statement)

        for t in statement["transactions"]:  # the statement prints at most 60 characters per label
            t["description"] = t["description"][:60].strip()
        return Case(case_id, p, anomaly, identity, payslip, statement, id_print, pay_print, st_print)
