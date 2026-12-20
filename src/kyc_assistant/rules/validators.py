"""Check digits of bank and company identifiers.

- IBAN: ISO 13616, modulo 97 (the whole IBAN read as a number must leave remainder 1).
- RIB key: the two-digit key of French bank account numbers, inside French IBANs.
- SIREN / SIRET: INSEE company and establishment numbers, Luhn algorithm.
"""

from __future__ import annotations

import re


def compact(text: str | None) -> str:
    return re.sub(r"[\s.-]", "", text or "").upper()


def _letters_to_digits(text: str) -> str:
    return "".join(str(int(c, 36)) for c in text)


def iban_is_valid(iban: str | None) -> bool:
    iban = compact(iban)
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", iban):
        return False
    if iban.startswith("FR") and len(iban) != 27:
        return False
    return int(_letters_to_digits(iban[4:] + iban[:4])) % 97 == 1


def iban_check_digits(country: str, bban: str) -> str:
    remainder = int(_letters_to_digits(bban + country + "00")) % 97
    return f"{98 - remainder:02d}"


def make_iban(country: str, bban: str) -> str:
    return country + iban_check_digits(country, bban) + bban


def rib_key(bank: str, branch: str, account: str) -> str:
    """Clé RIB: 97 - (89 x bank + 15 x branch + 3 x account) mod 97, letters mapped to digits."""
    letters = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "12345678912345678923456789")
    account_digits = account.upper().translate(letters)
    return f"{97 - (89 * int(bank) + 15 * int(branch) + 3 * int(account_digits)) % 97:02d}"


def format_iban(iban: str) -> str:
    iban = compact(iban)
    return " ".join(iban[i : i + 4] for i in range(0, len(iban), 4))


def luhn_is_valid(number: str | None) -> bool:
    digits = compact(number)
    if not digits.isdigit():
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


def luhn_complete(prefix: str) -> str:
    """Append the digit that makes ``prefix`` Luhn-valid."""
    for d in "0123456789":
        if luhn_is_valid(prefix + d):
            return prefix + d
    raise AssertionError("unreachable")


def siret_is_valid(siret: str | None) -> bool:
    siret = compact(siret)
    return len(siret) == 14 and luhn_is_valid(siret) and luhn_is_valid(siret[:9])
