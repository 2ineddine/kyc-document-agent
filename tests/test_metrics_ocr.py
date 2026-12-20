from datetime import date

from kyc_assistant.datasets.midv2020 import ground_truth, parse_date, parse_sex
from kyc_assistant.evaluation.metrics import compare, match_transactions
from kyc_assistant.reading.extract import classify_keywords
from kyc_assistant.reading.ocr import OcrBox, page_slope, to_rows


def test_compare_by_kind():
    assert compare("surname", "LE GALL-DUPONT", "Le Gall Dupont")[0]
    assert compare("employee_name", "COHEN Lucas", "M. COHEN LUCAS")[0]
    assert compare("iban", "FR7630006000011234567890189", "FR76 3000 6000 0112 3456 7890 189")[0]
    assert compare("net_pay", 2186.68, "2186.68")[0]
    assert not compare("net_pay", 2186.68, 2186.86)[0]
    assert compare("birth_date", "1985-03-12", "1985-03-12")[0]
    ok, sim = compare("surname", "LEMONNIER", "LEMONIER")
    assert not ok and 0.85 < sim < 1
    assert compare("surname", "X", None) == (False, 0.0)


def test_full_names_in_any_order_but_not_incomplete():
    assert compare("employee_name", "SIMÓ Baltasar", "Baltasar Simo")[0]
    assert compare("account_holder", "M SCHNEIDER ALAIN", "Alain SCHNEIDER")[0]
    assert not compare("employee_name", "SIMÓ Baltasar", "Baltasar")[0]
    assert not compare("given_names", "JEAN PAUL", "PAUL JEAN")[0]  # name parts keep their order


def test_match_transactions():
    truth = [
        {"date": "2026-11-03", "description": "PRLV SEPA LOYER", "amount": -692.09},
        {"date": "2026-11-30", "description": "VIR SEPA SALAIRE", "amount": 2186.68},
    ]
    pred = [
        {"date": "2026-11-03", "description": "PRLV SEPA LOYER", "amount": 692.09},  # wrong sign
        {"date": "2026-11-30", "description": "VIR SEPA SALAIRE", "amount": 2186.68},
    ]
    m = match_transactions(truth, pred)
    assert m["matched"] == 1 and m["sign_errors"] == 1 and m["f1"] == 0.5


def test_card_payment_date_suffix_is_not_part_of_the_label():
    truth = [{"date": "2026-11-03", "amount": -48.94, "description": "CB BOULANGERIE CHRÉTIEN 03/11"}]
    same = [{"date": "2026-11-03", "amount": -48.94, "description": "CB BOULANGERIE CHRETIEN"}]
    vague = [{"date": "2026-11-03", "amount": -48.94, "description": "CB"}]
    assert match_transactions(truth, same)["matched"] == 1
    assert match_transactions(truth, vague)["matched"] == 0


def test_rows_and_columns():
    boxes = [
        OcrBox("Date", 1, 10, 100, 60, 120),
        OcrBox("Libellé", 1, 200, 101, 280, 121),
        OcrBox("Montant", 1, 900, 99, 990, 119),
        OcrBox("03/11", 1, 10, 140, 60, 160),
        OcrBox("PRLV SEPA LOYER", 1, 200, 141, 400, 161),
        OcrBox("-692,09", 1, 920, 140, 990, 160),
    ]
    assert to_rows(boxes) == ["Date | Libellé | Montant", "03/11 | PRLV SEPA LOYER | -692,09"]


def statement_rows(tilt_degrees: float, n: int = 12) -> list[OcrBox]:
    """A table of n operations (date, label, amount), rotated about the page's left edge."""
    import math

    slope = math.tan(math.radians(tilt_degrees))
    boxes = []
    for i in range(n):
        y = 100 + 30 * i
        cells = [(f"{i + 1:02d}/11", 10, 60), (f"OPERATION {i}", 200, 420), (f"{i},00", 920, 990)]
        for text, x0, x1 in cells:
            dy = slope * (x0 + x1) / 2
            boxes.append(OcrBox(text, 1, x0, y + dy, x1, y + dy + 20))
    return boxes


def test_rows_follow_a_tilted_page():
    # 2 degrees over 1,000 px moves the amounts by 35 px: more than a row (30 px)
    rows = to_rows(statement_rows(2.0))
    assert rows[0] == "01/11 | OPERATION 0 | 0,00"
    assert all(row.endswith(f"{i},00") for i, row in enumerate(rows))


def test_a_straight_page_keeps_the_plain_grouping():
    boxes = statement_rows(0.0)
    h = 20
    assert page_slope(boxes, h) == 0.0
    assert page_slope(boxes[:9], h) == 0.0  # too few boxes to estimate a slope


def test_keyword_classification():
    assert classify_keywords("BULLETIN DE PAIE\nSALAIRE BRUT 2 000,00\nNET À PAYER") == "payslip"
    assert classify_keywords("RELEVÉ DE COMPTE\nIBAN FR76\nNOUVEAU SOLDE") == "bank_statement"
    assert (
        classify_keywords(
            "PASSPORT\nP<UTOERIKSSON<<ANNA<<<<<<<<<<<<<<<<<<<<<<<<<<\n"
            "L898902C36UTO7408122F1204159ZE184226B<<<<<10"
        )
        == "identity"
    )
    assert classify_keywords("hello world") is None


def test_midv_ground_truth():
    assert parse_date("28.09.1974.", "birth_date") == date(1974, 9, 28)
    assert parse_date("02 Jan 87", "birth_date") == date(1987, 1, 2)
    assert parse_date("17 Mar 23", "expiry_date") == date(2023, 3, 17)
    assert [parse_sex(s) for s in ["K/M", "V/M", "M / M", "N", "Ž", "Q/F"]] == ["M", "M", "M", "F", "F", "F"]
    t = ground_truth(
        "esp_id",
        {
            "surname": "CALERO",
            "surname_second": "CONDE",
            "name": "ALONSO",
            "number": "48518051Y",
            "id_number": "AXT103442",
            "gender": "M",
            "birth_date": "31 01 1971",
            "expiry_date": "14 09 2025",
            "issue_date": "140915",
        },
    )
    assert t["surname"] == "CALERO CONDE" and t["document_number"] == "AXT103442"
    assert t["personal_number"] == "48518051Y" and "issue_date" not in t and t["nationality"] == "ESP"
