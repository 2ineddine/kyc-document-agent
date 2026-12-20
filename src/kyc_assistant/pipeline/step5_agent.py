"""Step 5: the KYC agent on every synthetic case; does each anomaly reach a human, for the right reason?

    python -m kyc_assistant.pipeline.step5_agent

Each case runs through the LangGraph graph (OCR and model answers come from the caches of
step 3). A case is *referred* when the graph stops at the human-review interrupt. An anomalous
case is *caught* when it is referred and the rule written for its anomaly failed. A clean case
that is referred is a *false referral*: work for the reviewers, not a wrong decision, since no
case is rejected without a human.

The same rules are also run on the true field values ("oracle"): this measures the rules alone,
and the gap to the agent is the cost of extraction errors.

The briefing of each referred case is checked for one thing code can check: does it cite a rule
that did not fail (a finding of the model's own, which its instructions forbid)?

A re-run starts a new audit trail and new checkpoints (the previous files are renamed).
Outputs (artifacts/results): agent_cases.csv, agent_rules.csv, agent_summary.json
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections import Counter
from datetime import datetime

import pandas as pd

from kyc_assistant.agent import services as svc
from kyc_assistant.agent.graph import pending_review, start_case
from kyc_assistant.config import ROOT, get_paths, load_config, load_rules, setup_logging
from kyc_assistant.pipeline.step4_evaluate import wilson
from kyc_assistant.reading.schemas import BankStatement, IdentityDocument, Payslip
from kyc_assistant.rules.engine import CaseDocuments, RuleEngine

log = logging.getLogger(__name__)

RULE_ID = re.compile(r"\b(?:EX|ID|XD|DI|AML)-\d{2}\b")


def oracle_checks(case: dict, engine: RuleEngine) -> list:
    t = {d["doc_type"]: d["truth"] for d in case["documents"]}
    docs = CaseDocuments(
        IdentityDocument.model_validate(t["identity"]),
        Payslip.model_validate(t["payslip"]),
        BankStatement.model_validate(t["bank_statement"]),
        case["mrz"],
    )
    return engine.run(docs)


def briefing_summary(referred: pd.DataFrame) -> dict:
    by_model = referred[referred["briefing_by"].str.startswith("llm:")]
    return {
        "referred": len(referred),
        "by_model": len(by_model),
        "by_template": len(referred) - len(by_model),
        "cite_a_rule_that_did_not_fail": int((by_model["briefing_other_rules"].fillna("") != "").sum()),
        "median_seconds": float(by_model["briefing_seconds"].median()) if len(by_model) else None,
    }


def rotate(path) -> None:
    if path.exists():
        path.rename(path.with_name(f"{path.stem}-{datetime.now():%Y%m%d-%H%M%S}{path.suffix}"))


def main(cfg: dict, briefing: bool = True) -> dict:
    paths = get_paths(cfg)
    rotate(paths["audit_db"])
    rotate(paths["checkpoints_db"])
    graph, services = svc.build(cfg, briefing=briefing)
    engine = RuleEngine(cfg, load_rules(), svc.make_screener(cfg, paths))
    cases = json.loads((paths["synthetic"] / "cases.json").read_text())
    case_rows, rule_rows = [], []
    for case in cases:
        t0 = time.perf_counter()
        docs = [{"doc_id": d["doc_id"], "path": str(ROOT / d["path"])} for d in case["documents"]]
        state = start_case(graph, case["case_id"], docs)
        seconds = time.perf_counter() - t0
        referred = pending_review(graph, case["case_id"]) is not None
        checks = state.get("checks", [])
        failed = sorted(
            {
                c["rule_id"]
                for c in checks
                if c["status"] in ("fail", "not_verifiable") and c["severity"] != "low"
            }
        )
        brief = state.get("briefing") or {}
        brief_text = " ".join(
            [
                brief.get("summary", ""),
                *brief.get("points_to_check", []),
                *brief.get("documents_to_request", []),
            ]
        )
        oracle = oracle_checks(case, engine)
        oracle_failed = sorted({c.rule_id for c in oracle if c.routes_to_review})
        expected = set(case["expected_rules"])
        case_rows.append(
            {
                "case_id": case["case_id"],
                "anomaly": case["anomaly"] or "clean",
                "expected_rules": " ".join(sorted(expected)),
                "referred": referred,
                "caught": referred and bool(expected & set(failed)),
                "failed_rules": " ".join(failed),
                "oracle_referred": bool(oracle_failed),
                "oracle_caught": bool(expected & set(oracle_failed)),
                "oracle_failed_rules": " ".join(oracle_failed),
                "seconds": round(seconds, 1),
                "briefing": brief.get("summary", ""),
                "briefing_by": brief.get("written_by", ""),
                "briefing_seconds": brief.get("seconds"),
                # rules the briefing cites although they did not fail (the model's own findings)
                "briefing_other_rules": " ".join(sorted(set(RULE_ID.findall(brief_text)) - set(failed))),
                "qualities": " ".join(d["quality"] for d in case["documents"]),
            }
        )
        for c in checks:
            rule_rows.append(
                {
                    "case_id": case["case_id"],
                    "anomaly": case["anomaly"] or "clean",
                    **{k: c[k] for k in ("rule_id", "severity", "status", "detail")},
                }
            )
        log.info(
            "%s %-24s referred=%-5s caught=%-5s failed=%s (oracle: %s)",
            case["case_id"],
            case["anomaly"] or "clean",
            referred,
            case_rows[-1]["caught"],
            failed,
            oracle_failed,
        )

    res = paths["results"]
    df = pd.DataFrame(case_rows)
    df.to_csv(res / "agent_cases.csv", index=False)
    pd.DataFrame(rule_rows).to_csv(res / "agent_rules.csv", index=False)
    clean, anomalous = df[df["anomaly"] == "clean"], df[df["anomaly"] != "clean"]

    def rate(k: int, n: int) -> dict:
        lo, hi = wilson(k, n)
        return {"k": int(k), "n": int(n), "rate": k / n if n else None, "ci95": [lo, hi]}

    by_anomaly = (
        anomalous.groupby("anomaly")
        .agg(
            n=("case_id", "size"),
            referred=("referred", "sum"),
            caught=("caught", "sum"),
            oracle_caught=("oracle_caught", "sum"),
        )
        .reset_index()
    )
    false_reasons = Counter(
        r for rules in clean.loc[clean["referred"], "failed_rules"] for r in rules.split()
    )
    intact, broken_at = services.audit.verify()
    summary = {
        "cases": len(df),
        "clean": len(clean),
        "anomalous": len(anomalous),
        "anomalies_referred": rate(anomalous["referred"].sum(), len(anomalous)),
        "anomalies_caught": rate(anomalous["caught"].sum(), len(anomalous)),
        "false_referrals": rate(clean["referred"].sum(), len(clean)),
        "straight_through": rate((~clean["referred"]).sum(), len(clean)),
        "oracle_anomalies_caught": rate(anomalous["oracle_caught"].sum(), len(anomalous)),
        "oracle_false_referrals": rate(clean["oracle_referred"].sum(), len(clean)),
        "false_referral_rules": dict(false_reasons.most_common()),
        "by_anomaly": by_anomaly.to_dict(orient="records"),
        "audit": {"events": len(services.audit.events()), "chain_intact": intact, "broken_at": broken_at},
        "median_case_seconds": float(df["seconds"].median()),
        "briefing": briefing,
        "briefings": briefing_summary(df[df["referred"]]),
    }
    (res / "agent_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log.info(
        "Anomalies caught %d/%d, false referrals %d/%d, audit chain intact: %s",
        summary["anomalies_caught"]["k"],
        len(anomalous),
        summary["false_referrals"]["k"],
        len(clean),
        intact,
    )
    return summary


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-briefing", action="store_true", help="template briefings instead of the model's"
    )
    args = parser.parse_args()
    main(load_config(), briefing=not args.no_briefing)
