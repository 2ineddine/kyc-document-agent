"""Wiring: OCR engine, model client, rules, audit trail and the compiled graph."""

from __future__ import annotations

from kyc_assistant.agent.audit import AuditLog
from kyc_assistant.agent.graph import Services, build_graph, sqlite_checkpointer
from kyc_assistant.config import get_paths, load_rules
from kyc_assistant.reading.extract import Extractor
from kyc_assistant.reading.llm import LLMClient
from kyc_assistant.reading.ocr import OcrEngine
from kyc_assistant.rules.engine import RuleEngine
from kyc_assistant.rules.screening import Screener, load_list


def make_llm(cfg: dict, paths: dict) -> LLMClient:
    c = cfg["llm"]
    return LLMClient(
        c["base_url"],
        c["model"],
        temperature=c["temperature"],
        max_tokens=c["max_tokens"],
        timeout_s=c["timeout_s"],
        max_retries=c["max_retries"],
        cache_dir=paths["llm_cache"],
        allow_remote=c["allow_remote"],
        seed=cfg["seed"],
    )


def make_screener(cfg: dict, paths: dict) -> Screener | None:
    path = paths["sanctions"] / "un_consolidated.xml"
    if not path.exists():
        return None
    return Screener(load_list(path), cfg["kyc"]["sanctions_threshold"], cfg["kyc"]["sanctions_min_tokens"])


def build(cfg: dict, briefing: bool = True):
    """(compiled graph, services). The graph's state is checkpointed in SQLite."""
    paths = get_paths(cfg)
    llm = make_llm(cfg, paths)
    services = Services(
        ocr=OcrEngine(paths["ocr_cache"]),
        extractor=Extractor(llm),
        rules=RuleEngine(cfg, load_rules(), make_screener(cfg, paths)),
        audit=AuditLog(paths["audit_db"]),
        llm=llm if briefing else None,
        model_name=cfg["llm"]["model"],
    )
    return build_graph(services, sqlite_checkpointer(paths["checkpoints_db"])), services
