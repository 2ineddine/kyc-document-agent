"""The LangGraph workflow end to end, with a fake OCR engine and a fake model."""

from __future__ import annotations

import json
from datetime import date

import pytest

from kyc_assistant.agent.audit import AuditLog
from kyc_assistant.agent.graph import (
    Services,
    briefing_schema,
    build_graph,
    clean_briefing,
    decide,
    pending_review,
    sqlite_checkpointer,
    start_case,
)
from kyc_assistant.datasets.synthetic.people import Generator
from kyc_assistant.reading.extract import Extractor
from kyc_assistant.reading.llm import CallMeta, decoding_schema
from kyc_assistant.reading.ocr import OcrResult
from kyc_assistant.rules.engine import RuleEngine

HEADERS = {
    "identity": "UTOPIA CARTE D'IDENTITÉ / IDENTITY CARD\nNom / Surname\nDate of birth",
    "payslip": "BULLETIN DE PAIE\nSALAIRE BRUT | 2 000,00\nTOTAL DES COTISATIONS\nNET À PAYER",
    "bank_statement": "RELEVÉ DE COMPTE COURANT\nIBAN : FR76\nBIC : X\nSOLDE PRÉCÉDENT",
}


class FakeOcr:
    """Returns, for each file, a text whose keywords give its type, plus the MRZ lines."""

    def __init__(self, texts: dict[str, str]):
        self.texts = texts

    def read(self, path):
        lines = self.texts[str(path)].splitlines()
        return OcrResult(boxes=[], lines=lines, seconds=0.0)


class FakeLLM:
    """Answers the extraction prompt with the true fields of the document named in the OCR text."""

    def __init__(self, fields: dict[str, dict]):
        self.fields = fields

    def structured(self, system, user, schema, name, max_tokens=None):
        doc_id = user.rsplit("DOC_ID=", 1)[1].split()[0]
        return schema.model_validate(self.fields[doc_id]), CallMeta(model="fake", seconds=0.1)


def _jsonable(d):
    return json.loads(json.dumps(d, default=str))


@pytest.fixture
def make_graph(tmp_path, cfg, rules, screener):
    def factory(cases, briefing_llm=None):
        texts, fields, docs_by_case = {}, {}, {}
        for case in cases:
            docs = []
            for kind, truth in [
                ("identity", case.identity),
                ("payslip", case.payslip),
                ("bank_statement", case.statement),
            ]:
                doc_id = f"{case.case_id}_{kind}"
                path = tmp_path / f"{doc_id}.png"
                path.write_bytes(doc_id.encode())  # the agent hashes the file
                mrz = "\n".join(case.identity_print["mrz"]) if kind == "identity" else ""
                texts[str(path)] = f"{HEADERS[kind]}\n{mrz}\nDOC_ID={doc_id}"
                fields[doc_id] = _jsonable(truth)
                docs.append({"doc_id": doc_id, "path": str(path)})
            docs_by_case[case.case_id] = docs
        audit = AuditLog(tmp_path / "audit.sqlite")
        services = Services(
            ocr=FakeOcr(texts),
            extractor=Extractor(FakeLLM(fields)),
            rules=RuleEngine(cfg, rules, screener),
            audit=audit,
            llm=briefing_llm,
            model_name="fake",
        )
        graph = build_graph(services, sqlite_checkpointer(tmp_path / "checkpoints.sqlite"))
        return graph, audit, docs_by_case

    return factory


def test_clean_case_is_approved_straight_through(make_graph):
    case = Generator(3, date(2026, 12, 7)).case("C1")
    graph, audit, docs = make_graph([case])
    state = start_case(graph, "C1", docs["C1"])
    assert pending_review(graph, "C1") is None
    assert state["decision"]["outcome"] == "approve" and state["decision"]["by"] == "system"
    assert len(state["processed"]) == 3
    events = [e["event"] for e in audit.events("C1")]
    assert events[0] == "case_opened" and events[-1] == "decision" and events.count("document_extracted") == 3


def test_anomaly_waits_for_a_human_then_resumes(make_graph):
    case = Generator(4, date(2026, 12, 7)).case("C2", "invalid_iban")
    graph, audit, docs = make_graph([case])
    state = start_case(graph, "C2", docs["C2"])
    payload = pending_review(graph, "C2")
    assert payload is not None and "decision" not in state
    assert "DI-03" in {f["rule_id"] for f in payload["flagged"]}
    state = decide(graph, "C2", "request_documents", "alice", "IBAN does not validate: ask for a RIB")
    assert state["decision"]["outcome"] == "request_documents"
    assert state["decision"]["by"] == "reviewer:alice"
    assert pending_review(graph, "C2") is None
    decisions = [e for e in audit.events("C2") if e["event"] == "decision"]
    assert decisions[0]["actor"] == "reviewer:alice"


def test_a_decision_needs_a_reason(make_graph):
    case = Generator(5, date(2026, 12, 7)).case("C3", "expired_id")
    graph, _, docs = make_graph([case])
    start_case(graph, "C3", docs["C3"])
    with pytest.raises(ValueError):
        decide(graph, "C3", "approve", "bob", "")
    assert pending_review(graph, "C3") is not None  # still waiting


def test_audit_chain_detects_tampering(make_graph):
    case = Generator(6, date(2026, 12, 7)).case("C4")
    graph, audit, docs = make_graph([case])
    start_case(graph, "C4", docs["C4"])
    assert audit.verify() == (True, None)
    with pytest.raises(Exception, match="append-only"):
        audit.conn.execute("UPDATE audit SET payload = '{}' WHERE seq = 2")
    audit.conn.execute("DROP TRIGGER audit_no_update")  # an attacker with write access to the file
    audit.conn.execute("UPDATE audit SET payload = '{}' WHERE seq = 2")
    assert audit.verify() == (False, 2)


class DownLLM:
    """A model server that fails on every request."""

    def structured(self, system, user, schema, name, max_tokens=None):
        raise ConnectionError("model server down")


def test_the_review_does_not_depend_on_the_model(make_graph):
    case = Generator(7, date(2026, 12, 7)).case("C5", "invalid_iban")
    graph, audit, docs = make_graph([case], briefing_llm=DownLLM())
    state = start_case(graph, "C5", docs["C5"])
    assert pending_review(graph, "C5") is not None
    briefing = state["briefing"]
    assert briefing["written_by"].startswith("template (model unavailable")
    assert any(p.startswith("[DI-03]") for p in briefing["points_to_check"])
    request = next(e for e in audit.events("C5") if e["event"] == "review_requested")
    assert request["payload"]["briefing"] == briefing


def test_briefing_has_one_point_per_failed_check_and_no_other():
    schema = briefing_schema(["DI-03", "XD-01"])
    grammar = decoding_schema(schema)
    points = grammar["$defs"]["PointsToCheck"]
    assert points["required"] == ["DI-03", "XD-01"] and points["additionalProperties"] is False
    assert grammar["properties"]["documents_to_request"]["maxItems"] == 3
    answer = schema.model_validate(
        {
            "summary": "**Two checks** failed.",
            "points_to_check": {"DI-03": "- the IBAN key", "XD-01": "`M. DUPONT` on the payslip"},
            "documents_to_request": ["* a RIB", " "],
        }
    )
    assert clean_briefing(answer) == {
        "summary": "Two checks failed.",
        "points_to_check": ["[DI-03] the IBAN key", "[XD-01] M. DUPONT on the payslip"],
        "documents_to_request": ["a RIB"],
    }
