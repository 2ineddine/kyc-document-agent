"""Every anomaly of the generator is caught by its rule; clean cases pass every rule."""

from datetime import date

import pytest

from kyc_assistant.datasets.synthetic.people import ANOMALIES, Generator
from kyc_assistant.reading.schemas import BankStatement, IdentityDocument, Payslip
from kyc_assistant.rules.engine import CaseDocuments, RuleEngine

SANCTIONED = [{"given_names": "JOHN", "surname": "DOE EXAMPLE", "birth_date": date(1970, 1, 1)}]


def run(case, engine):
    docs = CaseDocuments(
        IdentityDocument.model_validate(case.identity),
        Payslip.model_validate(case.payslip),
        BankStatement.model_validate(case.statement),
        case.identity_print["mrz"],
    )
    return engine.run(docs)


@pytest.fixture(scope="module")
def engine(cfg, rules, screener):
    return RuleEngine(cfg, rules, screener)


@pytest.fixture(scope="module")
def generator(cfg):
    return Generator(7, date(2026, 12, 7), SANCTIONED, ["IRAN", "MYANMAR"])


def test_clean_cases_pass(engine, generator):
    for i in range(15):
        results = run(generator.case(f"c{i}"), engine)
        flagged = [(r.rule_id, r.detail) for r in results if r.routes_to_review]
        assert not flagged, flagged


@pytest.mark.parametrize("anomaly", list(ANOMALIES))
def test_anomaly_is_caught_by_its_rule(engine, generator, anomaly):
    for i in range(3):
        case = generator.case(f"a{i}", anomaly)
        failed = {r.rule_id for r in run(case, engine) if r.routes_to_review}
        assert case.expected_rules & failed, (anomaly, failed)


def test_missing_document_is_not_verifiable(engine, generator):
    case = generator.case("m1")
    docs = CaseDocuments(
        IdentityDocument.model_validate(case.identity),
        None,
        BankStatement.model_validate(case.statement),
        case.identity_print["mrz"],
    )
    by_id = {r.rule_id: r for r in engine.run(docs)}
    assert by_id["EX-01"].status == "not_verifiable" and by_id["EX-01"].routes_to_review
    assert by_id["XD-01"].status == "not_verifiable"


def test_every_rule_has_a_source(rules):
    for rule_id, rule in rules["rules"].items():
        assert rule["sources"] and rule["severity"] in ("high", "medium", "low"), rule_id
