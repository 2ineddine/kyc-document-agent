"""Command line of the KYC assistant.

kyc run --case-id C42 id.jpg payslip.png statement.png   # run a case
kyc review list                                             # cases waiting for a reviewer
kyc review show C42                                         # briefing, failed checks, fields
kyc review decide C42 --outcome approve --reviewer alice --reason "..."
kyc audit show C42                                          # every event of the case
kyc audit verify                                            # recompute the hash chain
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from kyc_assistant.agent.graph import OUTCOMES, decide, pending_review, start_case, thread
from kyc_assistant.config import load_config, setup_logging

STATUS = {"pass": "ok  ", "fail": "FAIL", "not_verifiable": "????", "not_applicable": " -  "}


def _graph(cfg: dict, briefing: bool = True):
    from kyc_assistant.agent import services

    return services.build(cfg, briefing=briefing)


def _print_checks(checks: list[dict], only_flagged: bool = False) -> None:
    for c in checks:
        if only_flagged and c["status"] not in ("fail", "not_verifiable"):
            continue
        print(f"  [{STATUS.get(c['status'], c['status'])}] {c['rule_id']:7s} {c['title']}")
        if c["status"] != "pass":
            print(textwrap.indent(textwrap.fill(c["detail"], 96), " " * 18))


def cmd_run(args, cfg) -> int:
    graph, _ = _graph(cfg, briefing=not args.no_briefing)
    docs = [
        {"doc_id": f"{args.case_id}_{i}_{Path(p).stem}", "path": str(Path(p).resolve())}
        for i, p in enumerate(args.files, start=1)
    ]
    state = start_case(graph, args.case_id, docs)
    for r in state.get("processed", []):
        print(
            f"{r['doc_id']}: {r.get('doc_type')} ({r.get('classified_by')}), "
            f"{(r.get('llm') or {}).get('seconds', 0):.0f} s"
            + (f", ERROR {r['error']}" if r.get("error") else "")
        )
    _print_checks(state.get("checks", []))
    if pending_review(graph, args.case_id):
        print(f"\n-> sent to human review: kyc review show {args.case_id}")
    else:
        print(f"\n-> {state['decision']['outcome']} by {state['decision']['by']}")
    return 0


def cmd_review(args, cfg) -> int:
    graph, services = _graph(cfg)
    if args.action == "list":
        cases = sorted({e["case_id"] for e in services.audit.events() if e["event"] == "review_requested"})
        waiting = [c for c in cases if pending_review(graph, c)]
        print(f"{len(waiting)} case(s) waiting for a reviewer")
        for c in waiting:
            payload = pending_review(graph, c)
            rules = sorted({f["rule_id"] for f in payload["flagged"]})
            print(f"  {c}: {', '.join(rules)}")
        return 0
    payload = pending_review(graph, args.case_id)
    if payload is None:
        state = graph.get_state(thread(args.case_id)).values
        print(
            f"{args.case_id} is not waiting for a reviewer"
            + (
                f" (decision: {state['decision']['outcome']} by {state['decision']['by']})"
                if state.get("decision")
                else ""
            )
        )
        return 1
    if args.action == "show":
        b = payload.get("briefing") or {}
        print(f"Case {args.case_id} - briefing ({b.get('written_by', '?')}):")
        print(textwrap.indent(textwrap.fill(b.get("summary", ""), 96), "  "))
        for p in b.get("points_to_check", []):
            print(textwrap.indent(textwrap.fill(f"- {p}", 94), "  "))
        if b.get("documents_to_request"):
            print("  Documents that could resolve it: " + "; ".join(b["documents_to_request"]))
        print("\nChecks that need a decision:")
        _print_checks(payload["flagged"], only_flagged=True)
        state = graph.get_state(thread(args.case_id)).values
        print("\nFields read from the documents:")
        for r in state.get("processed", []):
            fields = {
                k: v for k, v in (r.get("fields") or {}).items() if k != "transactions" and v is not None
            }
            print(f"  {r['doc_type']}: {json.dumps(fields, ensure_ascii=False)}")
        print(
            f"\nDecide with: kyc review decide {args.case_id} --outcome {{{','.join(OUTCOMES)}}} "
            "--reviewer NAME --reason TEXT"
        )
        return 0
    state = decide(graph, args.case_id, args.outcome, args.reviewer, args.reason)
    d = state["decision"]
    print(f"{args.case_id}: {d['outcome']} by {d['by']} at {d['at']} - recorded in the audit trail")
    return 0


def cmd_audit(args, cfg) -> int:
    from kyc_assistant.agent.audit import AuditLog
    from kyc_assistant.config import get_paths

    audit = AuditLog(get_paths(cfg)["audit_db"])
    if args.action == "verify":
        ok, seq = audit.verify()
        n = len(audit.events())
        print(f"{n} events, hash chain {'intact' if ok else f'BROKEN at event {seq}'}")
        return 0 if ok else 2
    for e in audit.events(args.case_id):
        p = e["payload"]
        if e["event"] == "document_extracted":
            what = (
                f"{p['doc_id']} -> {p.get('doc_type')}, prompt {p.get('prompt_hash')}, "
                f"sha256 {p['sha256'][:12]}"
            )
        elif e["event"] == "checks_completed":
            failed = [r["rule_id"] for r in p["results"] if r["status"] in ("fail", "not_verifiable")]
            what = f"route={p['route']}, failed={failed}"
        elif e["event"] == "decision":
            what = f"{p['outcome']} by {p['by']}: {p['reason']}"
        else:
            what = json.dumps(p, ensure_ascii=False)[:110]
        print(f"{e['seq']:5d} {e['ts'][:19]} {e['actor']:28s} {e['event']:18s} {what}  [{e['hash'][:10]}]")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kyc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", help="configuration file (default configs/config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a KYC case on document images")
    run.add_argument("--case-id", required=True)
    run.add_argument("--no-briefing", action="store_true")
    run.add_argument("files", nargs="+")
    review = sub.add_parser("review", help="human review of flagged cases")
    rsub = review.add_subparsers(dest="action", required=True)
    rsub.add_parser("list")
    rsub.add_parser("show").add_argument("case_id")
    d = rsub.add_parser("decide")
    d.add_argument("case_id")
    d.add_argument("--outcome", required=True, choices=OUTCOMES)
    d.add_argument("--reviewer", required=True)
    d.add_argument("--reason", required=True)
    audit = sub.add_parser("audit", help="audit trail")
    asub = audit.add_subparsers(dest="action", required=True)
    asub.add_parser("show").add_argument("case_id")
    asub.add_parser("verify")
    args = parser.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    return {"run": cmd_run, "review": cmd_review, "audit": cmd_audit}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
