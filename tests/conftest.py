from __future__ import annotations

import copy
from datetime import date

import pytest

from kyc_assistant.config import load_config, load_rules
from kyc_assistant.rules.screening import ListedPerson, Screener


@pytest.fixture(scope="session")
def cfg() -> dict:
    return copy.deepcopy(load_config())


@pytest.fixture(scope="session")
def rules() -> dict:
    return load_rules()


@pytest.fixture(scope="session")
def screener() -> Screener:
    """A two-entry stand-in for the UN list."""
    people = [
        ListedPerson("QDi.999", "Al-Qaida", "JOHN", "DOE EXAMPLE", ["JOHN DOE EXAMPLE"], [date(1970, 1, 1)]),
        ListedPerson("KPi.998", "DPRK", "KIM", "TEST PERSON", ["KIM TEST PERSON", "KIM T PERSON"], []),
    ]
    return Screener(people, threshold=88, min_tokens=2)
