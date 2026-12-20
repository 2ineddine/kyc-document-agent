"""The KYC workflow as a LangGraph graph.

    intake ──Send×n──> process_document ──> run_checks ──> auto_approve ──> END
                       (OCR, classify,           │
                        extract, per doc)        └──> brief ──> human_review ──> END
                                                                 (interrupt)

- ``process_document`` runs once per document, in parallel (``Send``); a model server that
  handles several requests at once (OLLAMA_NUM_PARALLEL) serves them together.
- ``run_checks`` applies the rules of configs/kyc_rules.yaml; the model never decides a rule.
- A case with no failed check is approved straight through. Any failed or unverifiable check of
  medium or high severity sends it to a human: the model writes a briefing from the check
  results, then the graph stops at ``interrupt()``. The state is saved in SQLite, so the review
  can happen hours later, from another process (``kyc review``). No case is rejected without a
  human (GDPR Art. 22: no decision based solely on automated processing).
- Every node writes to the hash-chained audit trail.
"""

from __future__ import annotations

import hashlib
import operator
import re
import sqlite3
import threading
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field, create_model

from kyc_assistant.agent.audit import AuditLog
from kyc_assistant.reading.extract import PROMPT_VERSION, Extractor
from kyc_assistant.reading.llm import LLMClient
from kyc_assistant.reading.mrz import find_mrz_lines
from kyc_assistant.reading.ocr import OcrEngine
from kyc_assistant.reading.schemas import BankStatement, IdentityDocument, Payslip
from kyc_assistant.rules.engine import CaseDocuments, CheckResult, RuleEngine

OUTCOMES = ("approve", "reject", "request_documents", "escalate")


class CaseState(TypedDict, total=False):
    case_id: str
    documents: list[dict]  # [{"doc_id": ..., "path": ..., "doc_type": optional}]
    processed: Annotated[list[dict], operator.add]
    checks: list[dict]
    route: str  # "auto_approve" or "human_review"
    briefing: dict
    decision: dict


def briefing_schema(rule_ids: list[str]) -> type[BaseModel]:
    """The briefing's schema for one case. ``points_to_check`` has one required key per failed
    check: the decoding grammar then makes the model write a point for each failed check, and for
    no other. The list of documents is bounded (a small model can extend a list until it runs out
    of tokens)."""
    points = create_model(
        "PointsToCheck",
        **{
            f"p{i}": (str, Field(alias=rule_id, description=f"What to verify for check {rule_id}"))
            for i, rule_id in enumerate(rule_ids)
        },
    )
    return create_model(
        "ReviewBriefing",
        summary=(str, Field(description="One or two sentences: why this case needs a human decision")),
        points_to_check=(points, Field(description="One point per failed check, under its rule id")),
        documents_to_request=(
            list[str],
            Field(max_length=3, description="Documents that would settle the doubts; empty if none"),
        ),
    )


BRIEF_SYSTEM = """You prepare a KYC case for a compliance analyst at a bank. You get the checks that \
failed, each with what the rule expects and what was found, and the fields read from the customer's \
documents.
Rules:
- The failed checks are the only findings. Do not add findings of your own, do not invent facts, \
and do not decide whether to accept the customer.
- Quote names, dates and amounts exactly as given, and do not contradict a finding.
- A failed check can come from an altered document or from a misreading by the automatic system: \
say what the analyst should compare or verify, not which of the two it is.
- summary: one sentence naming the failed checks.
- points_to_check: under the rule id of each failed check, one or two sentences on what to verify, \
with the values involved.
- documents_to_request: at most three documents that would settle the doubts; none if the \
documents at hand suffice.
- Plain sentences in English, no markdown."""
BRIEF_MAX_TOKENS = 700


def flagged_checks(checks: list[dict]) -> list[dict]:
    return [c for c in checks if c["status"] in ("fail", "not_verifiable") and c["severity"] != "low"]


RESULT = {"fail": "FAILED", "not_verifiable": "COULD NOT BE CHECKED (a field was not read)"}


def briefing_request(flagged: list[dict], processed: list[dict]) -> str:
    """The model's input: each failed check (the rule's title states what is expected, so the result
    is spelled out), then the fields read, one per line (without the statement's operations, long
    and not needed here)."""
    checks = "\n".join(
        f"[{c['rule_id']}] Expected: {c['title']}. Result: {RESULT[c['status']]}. Finding: {c['detail']}"
        for c in flagged
    )
    fields = "\n".join(
        f"{r['doc_type']}.{k}: {v}"
        for r in processed
        if r.get("fields")
        for k, v in r["fields"].items()
        if k != "transactions" and v is not None
    )
    return f"Failed checks:\n{checks}\n\nFields read from the documents:\n{fields}"


def template_briefing(flagged: list[dict], note: str = "") -> dict:
    """Written by code from the failed checks: without a model, or when the model fails."""
    return {
        "summary": f"{len(flagged)} check(s) need a decision: "
        + ", ".join(c["rule_id"] for c in flagged)
        + ".",
        "points_to_check": [f"[{c['rule_id']}] {c['detail']}" for c in flagged],
        "documents_to_request": [],
        "written_by": "template" + (f" ({note})" if note else ""),
    }


def _plain(text: str) -> str:
    text = re.sub(r"\*\*|__|`", "", text)
    return re.sub(r"^\s*[-*•]\s+", "", text).strip()


def clean_briefing(answer: BaseModel) -> dict:
    """The model's answer as the reviewer sees it: one "[rule id] ..." point per failed check, and
    no markdown markers (the briefing is shown as plain text)."""
    points = answer.points_to_check.model_dump(by_alias=True)
    return {
        "summary": _plain(answer.summary),
        "points_to_check": [f"[{rule_id}] {_plain(text)}" for rule_id, text in points.items()],
        "documents_to_request": [d for d in map(_plain, answer.documents_to_request) if d],
    }


@dataclass
class Services:
    ocr: OcrEngine
    extractor: Extractor
    rules: RuleEngine
    audit: AuditLog
    llm: LLMClient | None = None  # for the reviewer briefing; None = template briefing
    model_name: str = ""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(processed: list[dict]) -> tuple[CaseDocuments, list[str]]:
    """One document of each type for the rules; notes about extra or failed documents."""
    docs, notes = CaseDocuments(), []
    models = {"identity": IdentityDocument, "payslip": Payslip, "bank_statement": BankStatement}
    attr = {"identity": "identity", "payslip": "payslip", "bank_statement": "statement"}
    for r in sorted(processed, key=lambda r: r["doc_id"]):
        if r.get("error") or r.get("fields") is None:
            notes.append(f"{r['doc_id']}: extraction failed ({r.get('error')})")
            continue
        kind = r["doc_type"]
        if kind not in models:
            notes.append(f"{r['doc_id']}: not a KYC document ({kind})")
            continue
        if getattr(docs, attr[kind]) is not None:
            notes.append(f"{r['doc_id']}: second {kind}, ignored")
            continue
        setattr(docs, attr[kind], models[kind].model_validate(r["fields"]))
        if kind == "identity":
            docs.mrz_lines = r.get("mrz_lines", [])
    return docs, notes


def build_graph(services: Services, checkpointer: Any = None):
    ocr_lock = threading.Lock()  # one OCR at a time: the CPU is the bottleneck anyway

    def intake(state: CaseState) -> dict:
        files = [{"doc_id": d["doc_id"], "sha256": _sha256(Path(d["path"]))} for d in state["documents"]]
        services.audit.append(state["case_id"], "system:intake", "case_opened", {"documents": files})
        return {}

    def fan_out(state: CaseState) -> list[Send]:
        return [Send("process_document", {"case_id": state["case_id"], "doc": d}) for d in state["documents"]]

    def process_document(inp: dict) -> dict:
        doc, case_id = inp["doc"], inp["case_id"]
        path = Path(doc["path"])
        with ocr_lock:
            ocr = services.ocr.read(path)
        result: dict = {
            "doc_id": doc["doc_id"],
            "sha256": _sha256(path),
            "ocr_seconds": round(ocr.seconds, 2),
            "ocr_confidence": round(ocr.mean_confidence, 4),
            "ocr_lines": len(ocr.lines),
            "mrz_lines": find_mrz_lines(ocr.lines),
            "prompt_version": PROMPT_VERSION,
        }
        try:
            ext = services.extractor.run(ocr.text, doc.get("doc_type"))
            result.update(
                doc_type=ext.doc_type,
                classified_by=ext.classified_by,
                prompt_hash=services.extractor.prompt_hash(ext.doc_type),
                fields=ext.data.model_dump(mode="json"),
                llm=asdict(ext.meta),
                error=None,
            )
        except Exception as err:  # an unreadable document goes to review, it does not stop the case
            meta = getattr(err, "meta", None)
            result.update(
                doc_type=doc.get("doc_type", "unknown"),
                fields=None,
                error=str(err)[:500],
                llm=asdict(meta) if meta else None,
            )
        services.audit.append(case_id, f"llm:{services.model_name}", "document_extracted", result)
        return {"processed": [result]}

    def run_checks(state: CaseState) -> dict:
        docs, notes = assemble(state["processed"])
        results = services.rules.run(docs)
        route = "human_review" if notes or any(r.routes_to_review for r in results) else "auto_approve"
        payload = {"results": [r.to_dict() for r in results], "notes": notes, "route": route}
        services.audit.append(state["case_id"], "system:rules", "checks_completed", payload)
        return {
            "checks": [r.to_dict() for r in results]
            + [
                {
                    "rule_id": "DOC",
                    "title": n,
                    "severity": "medium",
                    "status": "not_verifiable",
                    "detail": n,
                    "evidence": {},
                    "sources": [],
                }
                for n in notes
            ],
            "route": route,
        }

    def auto_approve(state: CaseState) -> dict:
        decision = {"outcome": "approve", "by": "system", "reason": "all KYC checks passed", "at": _now()}
        services.audit.append(state["case_id"], "system:router", "decision", decision)
        return {"decision": decision}

    def brief(state: CaseState) -> dict:
        flagged = flagged_checks(state["checks"])
        if services.llm is not None:
            user = briefing_request(flagged, state["processed"])
            try:
                schema = briefing_schema([c["rule_id"] for c in flagged])
                answer, meta = services.llm.structured(
                    BRIEF_SYSTEM, user, schema, "review_briefing", max_tokens=BRIEF_MAX_TOKENS
                )
                briefing = {
                    **clean_briefing(answer),
                    "written_by": f"llm:{services.model_name}",
                    "seconds": round(meta.seconds, 1),
                }
            except Exception as err:  # the review must not depend on the model
                briefing = template_briefing(flagged, f"model unavailable: {str(err)[:120]}")
        else:
            briefing = template_briefing(flagged)
        services.audit.append(
            state["case_id"],
            "system:router",
            "review_requested",
            {"flagged": [c["rule_id"] for c in flagged], "briefing": briefing},
        )
        return {"briefing": briefing}

    def human_review(state: CaseState) -> dict:
        answer = interrupt(
            {
                "case_id": state["case_id"],
                "briefing": state.get("briefing"),
                "flagged": [c for c in state["checks"] if c["status"] in ("fail", "not_verifiable")],
                "allowed_outcomes": list(OUTCOMES),
            }
        )
        outcome, reviewer = answer.get("outcome"), (answer.get("reviewer") or "").strip()
        reason = (answer.get("reason") or "").strip()
        if outcome not in OUTCOMES or not reviewer or not reason:
            raise ValueError(f"a decision needs an outcome in {OUTCOMES}, a reviewer and a reason")
        decision = {"outcome": outcome, "by": f"reviewer:{reviewer}", "reason": reason, "at": _now()}
        services.audit.append(state["case_id"], f"reviewer:{reviewer}", "decision", decision)
        return {"decision": decision}

    graph = StateGraph(CaseState)
    graph.add_node("intake", intake)
    graph.add_node("process_document", process_document)
    graph.add_node("run_checks", run_checks)
    graph.add_node("auto_approve", auto_approve)
    graph.add_node("brief", brief)
    graph.add_node("human_review", human_review)
    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", fan_out, ["process_document"])
    graph.add_edge("process_document", "run_checks")
    graph.add_conditional_edges(
        "run_checks", lambda s: s["route"], {"auto_approve": "auto_approve", "human_review": "brief"}
    )
    graph.add_edge("brief", "human_review")
    graph.add_edge("auto_approve", END)
    graph.add_edge("human_review", END)
    return graph.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: Path) -> SqliteSaver:
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))


def thread(case_id: str) -> dict:
    return {"configurable": {"thread_id": case_id}}


def start_case(graph, case_id: str, documents: list[dict]) -> dict:
    """Run a case until it is decided or waits for a reviewer. Returns the state."""
    graph.invoke({"case_id": case_id, "documents": documents, "processed": []}, thread(case_id))
    return graph.get_state(thread(case_id)).values


def pending_review(graph, case_id: str) -> dict | None:
    """The interrupt payload of a case waiting for a reviewer, or None."""
    snapshot = graph.get_state(thread(case_id))
    for task in snapshot.tasks:
        for intr in task.interrupts:
            return intr.value
    return None


def decide(graph, case_id: str, outcome: str, reviewer: str, reason: str) -> dict:
    graph.invoke(
        Command(resume={"outcome": outcome, "reviewer": reviewer, "reason": reason}), thread(case_id)
    )
    return graph.get_state(thread(case_id)).values


def check_results(state: dict) -> list[CheckResult]:
    return [
        CheckResult(**{k: c[k] for k in CheckResult.__dataclass_fields__}) for c in state.get("checks", [])
    ]
