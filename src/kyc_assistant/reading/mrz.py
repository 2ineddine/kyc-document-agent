"""Machine-readable zone of identity documents (ICAO Doc 9303, parts 4 to 6).

Builds the MRZ of the synthetic documents, finds it in OCR output, and checks it. The MRZ is
read here by rules, not by the language model: its check digits make it the most reliable field
of an identity document, and comparing it with the printed fields (the visual inspection zone)
is a standard test of tampering.

Formats: TD1 (identity cards, 3 lines of 30 characters) and TD3 (passports, 2 lines of 44).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date

_WEIGHTS = (7, 3, 1)
# OCR confusions corrected according to what a position may hold
_TO_DIGIT = str.maketrans("OQDUIlLZSBGT", "000011125867")
_TO_ALPHA = str.maketrans("012586", "OIZSBG")


def char_value(c: str) -> int:
    if c.isdigit():
        return int(c)
    if "A" <= c <= "Z":
        return ord(c) - ord("A") + 10
    return 0  # filler '<'


def check_digit(data: str) -> str:
    """ICAO 9303 part 3, section 4.9: weights 7-3-1, modulo 10."""
    return str(sum(char_value(c) * _WEIGHTS[i % 3] for i, c in enumerate(data)) % 10)


def transliterate(name: str) -> str:
    """Latin letters without diacritics, separators as fillers (ICAO 9303 part 3, section 6)."""
    special = {"Æ": "AE", "Ø": "OE", "Å": "AA", "Ä": "AE", "Ö": "OE", "Ü": "UE", "ß": "SS", "Ə": "E"}
    out = []
    for c in name.upper():
        if c in special:
            out.append(special[c])
            continue
        base = unicodedata.normalize("NFKD", c)[0]
        if "A" <= base <= "Z":
            out.append(base)
        elif c in " -":
            out.append("<")
        # apostrophes and other marks are dropped
    return "".join(out)


def name_field(surname: str, given_names: str, width: int) -> str:
    text = transliterate(surname) + "<<" + transliterate(given_names)
    return text[:width].ljust(width, "<")


def _yymmdd(d: date) -> str:
    return d.strftime("%y%m%d")


def build_td1(
    doc_code: str,
    state: str,
    number: str,
    birth: date,
    sex: str,
    expiry: date,
    nationality: str,
    surname: str,
    given_names: str,
    optional: str = "",
) -> list[str]:
    """Three 30-character lines of an identity card."""
    number = number.ljust(9, "<")
    line1 = (doc_code.ljust(2, "<") + state + number + check_digit(number) + optional.ljust(15, "<"))[:30]
    head = _yymmdd(birth) + check_digit(_yymmdd(birth)) + sex + _yymmdd(expiry) + check_digit(_yymmdd(expiry))
    line2 = head + nationality + "<" * 11
    composite = line1[5:30] + line2[0:7] + line2[8:15] + line2[18:29]
    line2 += check_digit(composite)
    return [line1, line2, name_field(surname, given_names, 30)]


def build_td3(
    state: str,
    number: str,
    birth: date,
    sex: str,
    expiry: date,
    nationality: str,
    surname: str,
    given_names: str,
    personal_number: str = "",
) -> list[str]:
    """Two 44-character lines of a passport data page."""
    line1 = "P<" + state + name_field(surname, given_names, 39)
    number = number.ljust(9, "<")
    personal = personal_number.ljust(14, "<")[:14]
    personal_check = check_digit(personal) if personal_number else "<"
    line2 = (
        number
        + check_digit(number)
        + nationality
        + _yymmdd(birth)
        + check_digit(_yymmdd(birth))
        + sex
        + _yymmdd(expiry)
        + check_digit(_yymmdd(expiry))
        + personal
        + personal_check
    )
    composite = line2[0:10] + line2[13:20] + line2[21:43]
    return [line1, line2 + check_digit(composite)]


@dataclass
class MrzResult:
    format: str  # "TD1" or "TD3"
    lines: list[str]
    document_code: str = ""
    issuing_state: str = ""
    document_number: str = ""
    birth_date: date | None = None
    sex: str = ""
    expiry_date: date | None = None
    nationality: str = ""
    surname: str = ""
    given_names: str = ""
    optional: str = ""
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return bool(self.checks) and all(self.checks.values())

    def failed_checks(self) -> list[str]:
        return [k for k, ok in self.checks.items() if not ok]


def _clean(line: str) -> str:
    line = line.upper().replace("«", "<<").replace("‹", "<").replace("く", "<")
    return re.sub(r"[^A-Z0-9<]", "", line)


def _digits(s: str) -> str:
    return s.translate(_TO_DIGIT)


def _alpha(s: str) -> str:
    return s.translate(_TO_ALPHA)


def _date(yymmdd: str, birth: bool, today: date | None = None) -> date | None:
    if not re.fullmatch(r"\d{6}", yymmdd):
        return None
    yy, mm, dd = int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:])
    pivot = (today or date.today()).year % 100
    year = (1900 + yy if yy > pivot else 2000 + yy) if birth else 2000 + yy
    try:
        return date(year, mm, dd)
    except ValueError:
        return None


def _names(text: str) -> tuple[str, str]:
    surname, _, given = text.strip("<").partition("<<")
    return surname.replace("<", " ").strip(), given.replace("<", " ").strip()


def find_mrz_lines(lines: list[str]) -> list[str]:
    """The MRZ lines among OCR lines: long runs of [A-Z0-9<] holding at least one filler."""
    candidates = []
    for line in lines:
        compact = _clean(line.replace(" ", ""))
        if len(compact) >= 26 and "<" in compact and len(compact) <= 48:
            candidates.append(compact)
    # A TD3 MRZ is 2 lines of ~44; a TD1 MRZ is 3 lines of ~30. Keep the last block.
    if len(candidates) >= 2 and all(len(c) >= 40 for c in candidates[-2:]):
        return candidates[-2:]
    if len(candidates) >= 3:
        return candidates[-3:]
    return candidates


def _fit(s: str, n: int) -> str:
    return s[:n].ljust(n, "<")


def parse(lines: list[str], today: date | None = None) -> MrzResult | None:
    """Parse and check a TD1 or TD3 MRZ. OCR lines of slightly wrong length are realigned."""
    lines = [_clean(x) for x in lines if _clean(x)]
    if len(lines) == 2 and lines[0].startswith("P"):
        l1 = _fit(lines[0], 44)
        raw2 = lines[1]
        # fixed fields up to the expiry check digit, the 14-character personal number, 2 checks
        l2 = (
            _fit(raw2, 28) + _fit(raw2[28:-2], 14) + _fit(raw2[-2:], 2) if len(raw2) >= 30 else _fit(raw2, 44)
        )
        number = l2[0:9]
        res = MrzResult("TD3", [l1, l2], document_code=l1[0:2], issuing_state=_alpha(l1[2:5]))
        res.surname, res.given_names = _names(_alpha(l1[5:44]))  # names hold no digits
        birth, expiry, personal = _digits(l2[13:19]), _digits(l2[21:27]), l2[28:42]
        res.document_number = number.replace("<", "")
        res.nationality = _alpha(l2[10:13])
        res.sex = l2[20].replace("<", "X")
        res.birth_date, res.expiry_date = _date(birth, True, today), _date(expiry, False, today)
        res.optional = personal.replace("<", "")
        l2_fixed = (
            number
            + _digits(l2[9])
            + res.nationality
            + birth
            + _digits(l2[19])
            + l2[20]
            + expiry
            + _digits(l2[27])
            + personal
            + l2[42]
            + _digits(l2[43])
        )
        res.checks = {
            "document_number": check_digit(number) == l2_fixed[9],
            "birth_date": check_digit(birth) == l2_fixed[19],
            "expiry_date": check_digit(expiry) == l2_fixed[27],
            "composite": check_digit(l2_fixed[0:10] + l2_fixed[13:20] + l2_fixed[21:43]) == l2_fixed[43],
        }
        if personal.strip("<"):
            res.checks["personal_number"] = check_digit(personal) == _digits(l2_fixed[42])
        return res
    if len(lines) == 3:
        l1 = _fit(lines[0], 30)
        raw2 = lines[1]
        # fixed fields up to the nationality, 11 optional characters, the composite check digit
        l2 = _fit(raw2, 18) + _fit(raw2[18:-1], 11) + raw2[-1:] if len(raw2) >= 19 else _fit(raw2, 30)
        l3 = _fit(lines[2], 30)
        res = MrzResult("TD1", [l1, l2, l3], document_code=l1[0:2], issuing_state=_alpha(l1[2:5]))
        number = l1[5:14]
        birth, expiry = _digits(l2[0:6]), _digits(l2[8:14])
        res.document_number = number.replace("<", "")
        res.optional = l1[15:30].replace("<", "")
        res.birth_date, res.expiry_date = _date(birth, True, today), _date(expiry, False, today)
        res.sex = l2[7].replace("<", "X")
        res.nationality = _alpha(l2[15:18])
        res.surname, res.given_names = _names(_alpha(l3))
        l1_fixed = l1[:14] + _digits(l1[14]) + l1[15:]
        l2_fixed = (
            birth
            + _digits(l2[6])
            + l2[7]
            + expiry
            + _digits(l2[14])
            + res.nationality
            + l2[18:29]
            + _digits(l2[29])
        )
        res.checks = {
            "document_number": check_digit(number) == l1_fixed[14],
            "birth_date": check_digit(birth) == l2_fixed[6],
            "expiry_date": check_digit(expiry) == l2_fixed[14],
            "composite": check_digit(l1_fixed[5:30] + l2_fixed[0:7] + l2_fixed[8:15] + l2_fixed[18:29])
            == l2_fixed[29],
        }
        return res
    return None
