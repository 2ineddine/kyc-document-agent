from datetime import date
from decimal import Decimal

import pytest

from kyc_assistant.reading.llm import LocalOnlyError, assert_local, decoding_schema
from kyc_assistant.reading.normalize import names_match
from kyc_assistant.reading.schemas import BankStatement, IdentityDocument, parse_date, parse_money
from kyc_assistant.rules.validators import iban_is_valid, make_iban, rib_key, siret_is_valid


def test_iban():
    assert iban_is_valid("FR76 3000 6000 0112 3456 7890 189")
    assert iban_is_valid("GB82WEST12345698765432")
    assert not iban_is_valid("FR76 3000 6000 0112 3456 7890 188")  # one digit changed
    assert not iban_is_valid("FR76 3000 6000 0112 3456")  # French IBANs have 27 characters
    bban = "30006" + "00001" + "12345678901" + rib_key("30006", "00001", "12345678901")
    assert iban_is_valid(make_iban("FR", bban))


def test_siret_luhn():
    assert siret_is_valid("732 829 320 00074")
    assert not siret_is_valid("73282932000075")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("2026-11-30", date(2026, 11, 30)),
        ("30/11/2026", date(2026, 11, 30)),
        ("30.11.2026.", date(2026, 11, 30)),
        ("01. 04. 1981", date(1981, 4, 1)),
        ("12 MARS/MAR 1985", date(1985, 3, 12)),
        ("20 AOÛT/AUG 1971", date(1971, 8, 20)),
        ("02 Jan 87", date(1987, 1, 2)),
        ("17 Mar 23", date(2023, 3, 17)),
        (None, None),
        ("null", None),
    ],
)
def test_parse_date(text, expected):
    assert parse_date(text) == expected


def test_parse_date_rejects_garbage():
    with pytest.raises(ValueError):
        parse_date("next tuesday")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("2 916,37", "2916.37"),
        ("1.234,56 EUR", "1234.56"),
        ("-45.10", "-45.10"),
        (2916.37, "2916.37"),
        ("1 234,5", "1234.50"),
        ("+2 918,01", "2918.01"),
    ],
)
def test_parse_money(text, expected):
    assert parse_money(text) == Decimal(expected)


def test_decoding_schema_requires_every_key():
    schema = decoding_schema(BankStatement)
    assert set(schema["required"]) == set(schema["properties"])
    tx = schema["$defs"]["Transaction"]
    assert set(tx["required"]) == {"date", "description", "amount"}
    # values stay nullable
    assert IdentityDocument.model_validate({k: None for k in IdentityDocument.model_fields}).surname is None


def test_local_only_guard():
    for url in [
        "http://localhost:11434/v1",
        "http://127.0.0.1:8000/v1",
        "http://10.0.0.5:8000/v1",
        "http://192.168.1.20/v1",
    ]:
        assert_local(url)
    for url in ["http://8.8.8.8/v1", "https://1.1.1.1/v1"]:
        with pytest.raises(LocalOnlyError):
            assert_local(url)


def test_names_match():
    assert names_match("LE GALL-DUPONT", "MARIE-HÉLÈNE ZOÉ", "Mme LE GALL-DUPONT Marie")
    assert names_match("COHEN", "LUCAS", "M COHEM LUCAS")  # one OCR error
    assert not names_match("COHEN", "LUCAS", "M BERNARD LUCAS")
    assert not names_match("COHEN", "LUCAS", "M COHEN PAUL")
