"""Step 6: figures, tables and numbers of the results report (report/generated).

    python -m kyc_assistant.pipeline.step6_report

Every number of report/report.tex is a macro of generated/numbers.tex, written here from the
result files of steps 4 and 5; nothing is typed by hand.
"""

from __future__ import annotations

import json
import logging
import textwrap
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from kyc_assistant.config import ROOT, get_paths, load_config, load_rules, setup_logging
from kyc_assistant.evaluation.figures import BLUE, CONDITION_COLORS, INK, INK_2, NEUTRAL, ORANGE, plt, save
from kyc_assistant.pipeline.step4_evaluate import wilson
from kyc_assistant.rules.screening import load_list

log = logging.getLogger(__name__)

PANELS = [
    ("synthetic", "identity", "Synthetic identity documents"),
    ("synthetic", "payslip", "Payslips"),
    ("synthetic", "bank_statement", "Bank statements"),
    ("midv", "identity", "MIDV-2020 identity documents"),
]
FIELD_LABELS = {
    "document_type": "document type",
    "issuing_country": "issuing state",
    "document_number": "document no.",
    "personal_number": "personal no.",
    "given_names": "given names",
    "birth_date": "date of birth",
    "birth_place": "place of birth",
    "issue_date": "date of issue",
    "expiry_date": "date of expiry",
    "employer_name": "employer",
    "employer_siret": "SIRET",
    "employee_name": "employee name",
    "employee_address": "address",
    "job_title": "job title",
    "period_start": "period start",
    "period_end": "period end",
    "payment_date": "payment date",
    "gross_pay": "gross pay",
    "employee_contributions": "contributions",
    "net_before_tax": "net before tax",
    "income_tax": "income tax",
    "net_pay": "net paid",
    "bank_name": "bank",
    "account_holder": "account holder",
    "holder_address": "address",
    "opening_balance": "opening balance",
    "closing_balance": "closing balance",
    "iban": "IBAN",
    "bic": "BIC",
}
ANOMALY_LABELS = {
    "expired_id": "Expired identity document",
    "mrz_tampered": "Altered MRZ or printed field",
    "name_mismatch_payslip": "Payslip in another name",
    "name_mismatch_statement": "Statement in another name",
    "payslip_arithmetic": "Payslip totals altered",
    "salary_mismatch": "Salary not the one paid in",
    "statement_unbalanced": "Statement balance altered",
    "invalid_iban": "IBAN altered",
    "stale_statement": "Statement over 90 days old",
    "cash_deposits": "Large cash deposits",
    "high_risk_transfer": "Transfer with FATF-listed country",
    "sanctions_hit": "Name on UN sanctions list",
}
CONDITION_ORDER = {"synthetic": ["clean", "scan", "photo"], "midv": ["templates", "scan_upright", "photo"]}
CONDITION_NAME = {
    "clean": "clean",
    "scan": "scan",
    "photo": "photo",
    "templates": "clean",
    "scan_upright": "scan",
}


def long_date(value) -> str:
    d = date.fromisoformat(str(value))
    return f"{d.day} {d:%B %Y}"


def pct(x: float | None, digits: int = 0) -> str:
    return "n/a" if x is None or x != x else f"{100 * x:.{digits}f}\\%"


def fig_fields(fields: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 4.6), sharex=True)
    for ax, (group, doc_type, title) in zip(axes, PANELS, strict=True):
        df = fields[(fields["group"] == group) & (fields["doc_type"] == doc_type)]
        if df.empty:
            ax.set_visible(False)
            continue
        acc = df.groupby("field")["correct"].agg(["mean", "size"]).sort_values("mean")
        y = np.arange(len(acc))
        ax.barh(y, acc["mean"], color=BLUE, height=0.62)
        for yi, m in zip(y, acc["mean"], strict=True):
            ax.text(m + 0.02, yi, f"{100 * m:.0f}%", va="center", fontsize=7.5, color=INK)
        ax.set_yticks(y, [FIELD_LABELS.get(f, f) for f in acc.index], fontsize=8)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.grid(axis="y", visible=False)
        n_docs = df["doc_id"].nunique()
        ax.set_title(f"{title}\n{n_docs} documents", fontsize=9)
    fig.suptitle(
        "Share of documents whose field was read exactly right",
        x=0.01,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout(w_pad=1.6)
    save(fig, out, "field_accuracy")


def fig_conditions(fields: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    for group, doc_type, title in PANELS:
        for cond in CONDITION_ORDER[group]:
            df = fields[
                (fields["group"] == group) & (fields["doc_type"] == doc_type) & (fields["quality"] == cond)
            ]
            if df.empty:
                continue
            k, n = int(df["correct"].sum()), len(df)
            lo, hi = wilson(k, n)
            rows.append(
                {
                    "panel": title,
                    "condition": CONDITION_NAME[cond],
                    "k": k,
                    "n": n,
                    "acc": k / n,
                    "lo": lo,
                    "hi": hi,
                    "docs": df["doc_id"].nunique(),
                }
            )
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    width = 0.26
    titles = [p[2] for p in PANELS if p[2] in set(table["panel"])]
    for j, cond in enumerate(["clean", "scan", "photo"]):
        sub = table[table["condition"] == cond].set_index("panel").reindex(titles)
        x = np.arange(len(titles)) + (j - 1) * width
        ax.bar(x, sub["acc"], width=width - 0.03, color=CONDITION_COLORS[cond], label=cond)
        ax.errorbar(
            x,
            sub["acc"],
            yerr=[(sub["acc"] - sub["lo"]).clip(lower=0), (sub["hi"] - sub["acc"]).clip(lower=0)],
            fmt="none",
            ecolor=INK_2,
            elinewidth=0.8,
            capsize=2,
        )
        for xi, a, hi, d in zip(x, sub["acc"], sub["hi"], sub["docs"], strict=True):
            if a != a:
                continue
            label = f"{100 * a:.0f}%\nn={int(d)}"
            if a >= 0.2:  # inside the bar, at its foot
                ax.text(xi, 0.03, label, ha="center", va="bottom", fontsize=6.8, color="white", weight="bold")
            else:  # too short: above the interval, in the text ink
                ax.text(xi, hi + 0.02, label, ha="center", va="bottom", fontsize=6.8, color=INK)
    ax.set_xticks(np.arange(len(titles)), [textwrap.fill(t, 18) for t in titles], fontsize=8.5)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("fields read exactly right")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.13))
    ax.grid(axis="x", visible=False)
    ax.set_title("By capture condition (95% Wilson intervals; n = documents)", pad=26)
    save(fig, out, "accuracy_by_condition")
    return table


def fig_agent(cases: pd.DataFrame, out: Path) -> None:
    anomalous = cases[cases["anomaly"] != "clean"]
    g = anomalous.groupby("anomaly").agg(
        n=("case_id", "size"),
        caught=("caught", "sum"),
        referred=("referred", "sum"),
        oracle=("oracle_caught", "sum"),
    )
    g = g.reindex([a for a in ANOMALY_LABELS if a in g.index])
    clean = cases[cases["anomaly"] == "clean"]
    labels = [ANOMALY_LABELS[a] for a in g.index] + ["Clean cases: approved straight through"]
    agent = list(g["caught"] / g["n"]) + [float((~clean["referred"]).mean())]
    oracle = list(g["oracle"] / g["n"]) + [float((~clean["oracle_referred"]).mean())]
    counts = [f"{int(c)}/{int(n)}" for c, n in zip(g["caught"], g["n"], strict=True)] + [
        f"{int((~clean['referred']).sum())}/{len(clean)}"
    ]
    ocounts = [f"{int(c)}/{int(n)}" for c, n in zip(g["oracle"], g["n"], strict=True)] + [
        f"{int((~clean['oracle_referred']).sum())}/{len(clean)}"
    ]
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    h = 0.36
    ax.barh(y + h / 2, agent, height=h - 0.04, color=BLUE, label="agent (OCR + model + rules)")
    ax.barh(y - h / 2, oracle, height=h - 0.04, color=ORANGE, label="rules on the true values")
    for yi, a, c in zip(y, agent, counts, strict=True):
        ax.text(a + 0.015, yi + h / 2, c, va="center", fontsize=7.5, color=INK)
    for yi, o, c in zip(y, oracle, ocounts, strict=True):
        ax.text(o + 0.015, yi - h / 2, c, va="center", fontsize=7.5, color=INK)
    ax.axhline(0.5, color=NEUTRAL, linewidth=0.6)
    ax.set_yticks(y, labels, fontsize=8.3)
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.08), ncol=2)
    ax.set_title("Anomalies sent to a human because of the right rule", pad=22)
    save(fig, out, "agent_outcomes")


def fig_latency(docs: pd.DataFrame, out: Path) -> pd.DataFrame:
    order = [
        ("synthetic", "identity", "Identity (synthetic)"),
        ("midv", "identity", "Identity (MIDV-2020)"),
        ("synthetic", "payslip", "Payslip"),
        ("synthetic", "bank_statement", "Bank statement"),
    ]
    rows = []
    for group, doc_type, label in order:
        df = docs[(docs["group"] == group) & (docs["doc_type"] == doc_type)]
        if df.empty:
            continue
        rows.append(
            {
                "label": label,
                "ocr": df["ocr_seconds"].median(),
                "llm": df["llm_seconds"].median(),
                "prompt": df["prompt_tokens"].median(),
                "completion": df["completion_tokens"].median(),
                "n": len(df),
            }
        )
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.6, 2.6))
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["ocr"], color=ORANGE, height=0.55, label="OCR (RapidOCR, CPU)")
    ax.barh(
        y, t["llm"], left=t["ocr"] + 1.5, color=BLUE, height=0.55, label="extraction (Ministral 3 3B, CPU)"
    )
    for yi, r in zip(y, t.itertuples(), strict=True):
        ax.text(
            r.ocr + r.llm + 4,
            yi,
            f"{r.ocr + r.llm:.0f} s  ({r.prompt:.0f} tokens in, {r.completion:.0f} out)",
            va="center",
            fontsize=7.5,
            color=INK,
        )
    ax.set_yticks(y, t["label"], fontsize=8.5)
    ax.set_xlim(0, float((t["ocr"] + t["llm"]).max()) * 1.75)
    ax.set_xlabel("median seconds per document, laptop CPU (2 cores, no GPU)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.2), ncol=2)
    save(fig, out, "latency")
    return t


def fig_example(paths: dict, out: Path) -> None:
    """README figure: a photographed synthetic passport and what the model read from it."""
    extractions = paths["extractions"]
    cases = json.loads((paths["synthetic"] / "cases.json").read_text())
    pick = None
    for case in cases:
        d = case["documents"][0]
        f = extractions / f"{d['doc_id']}.json"
        if d["quality"] == "photo" and d["truth"]["document_type"] == "passport" and f.exists():
            pick = (d, json.loads(f.read_text()))
            break
    if pick is None:
        return
    d, e = pick
    from kyc_assistant.evaluation.metrics import compare

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.1), gridspec_kw={"width_ratios": [1.35, 1]})
    a1.imshow(Image.open(ROOT / d["path"]))
    a1.axis("off")
    a1.set_title("Input: phone photo of a synthetic passport (Utopia specimen)", fontsize=9)
    a2.axis("off")
    a2.set_title("Output: validated IdentityDocument (Pydantic)", fontsize=9)
    keys = [
        "document_type",
        "document_number",
        "surname",
        "given_names",
        "sex",
        "nationality",
        "birth_date",
        "birth_place",
        "issue_date",
        "expiry_date",
    ]
    for i, k in enumerate(keys):
        value = (e.get("fields") or {}).get(k)
        ok = compare(k, d["truth"].get(k), value)[0]
        yy = 0.95 - i * 0.08
        a2.text(
            0.0,
            yy,
            FIELD_LABELS.get(k, k.replace("_", " ")),
            fontsize=8.5,
            color=INK_2,
            transform=a2.transAxes,
        )
        a2.text(
            0.36, yy, str(value), fontsize=9, color=INK, family="DejaVu Sans Mono", transform=a2.transAxes
        )
        a2.text(
            0.98,
            yy,
            "correct" if ok else "wrong",
            fontsize=8,
            color=BLUE if ok else ORANGE,
            ha="right",
            transform=a2.transAxes,
            fontweight="bold",
        )
    mrz = e.get("mrz_lines") or []
    a2.text(
        0.0,
        0.95 - len(keys) * 0.08 - 0.02,
        "MRZ read by OCR, check digits verified by the rules:",
        fontsize=7.5,
        color=INK_2,
        transform=a2.transAxes,
    )
    for j, line in enumerate(mrz):
        a2.text(
            0.0,
            0.95 - len(keys) * 0.08 - 0.09 - j * 0.065,
            line,
            fontsize=6.4,
            family="DejaVu Sans Mono",
            color=INK,
            transform=a2.transAxes,
        )
    save(fig, out, "example")


def latex_table_rules(out: Path) -> None:
    rules = load_rules()["rules"]
    lines = []
    for rid, r in rules.items():
        src = "; ".join(s.split(":")[0] for s in r["sources"])
        lines.append(f"{rid} & {r['title']} & {r['severity']} & {src} \\\\")
    (out / "table_rules.tex").write_text("\n".join(lines).replace("%", "\\%").replace("&amp;", "&") + "\n")


def latex_table_agent(cases: pd.DataFrame, out: Path) -> None:
    anomalous = cases[cases["anomaly"] != "clean"]
    g = anomalous.groupby("anomaly").agg(
        n=("case_id", "size"),
        caught=("caught", "sum"),
        referred=("referred", "sum"),
        oracle=("oracle_caught", "sum"),
        rule=("expected_rules", "first"),
    )
    lines = []
    for a in ANOMALY_LABELS:
        if a in g.index:
            r = g.loc[a]
            lines.append(
                f"{ANOMALY_LABELS[a]} & {r['rule'].replace(' ', ' or ')} & {int(r['n'])} & "
                f"{int(r['oracle'])} & {int(r['referred'])} & {int(r['caught'])} \\\\"
            )
    (out / "table_agent.tex").write_text("\n".join(lines) + "\n")


def latex_table_conditions(table: pd.DataFrame, out: Path) -> None:
    lines = []
    for panel, df in table.groupby("panel", sort=False):
        cells = []
        for cond in ["clean", "scan", "photo"]:
            r = df[df["condition"] == cond]
            cells.append("--" if r.empty else f"{100 * r['acc'].iloc[0]:.1f}\\% ({int(r['docs'].iloc[0])})")
        lines.append(f"{panel} & " + " & ".join(cells) + " \\\\")
    (out / "table_conditions.tex").write_text("\n".join(lines) + "\n")


LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def tex(text: str) -> str:
    return "".join(LATEX_SPECIAL.get(ch, ch) for ch in str(text))


STATUS = {"fail": "failed", "not_verifiable": "could not be verified"}


def latex_briefing(cases: pd.DataFrame, paths: dict, out: Path, anomaly: str = "sanctions_hit") -> None:
    """The briefing of one referred case, as the audit trail recorded it: the first case of the
    given anomaly (by case id, not chosen for the quality of its briefing)."""
    from kyc_assistant.agent.audit import AuditLog

    case_id = sorted(cases.loc[(cases["anomaly"] == anomaly) & cases["referred"], "case_id"])[0]
    events = AuditLog(paths["audit_db"]).events(case_id)
    request = next(e for e in events if e["event"] == "review_requested")
    checks = next(e for e in events if e["event"] == "checks_completed")["payload"]["results"]
    briefing = request["payload"]["briefing"]
    flagged = {c["rule_id"]: c for c in checks if c["rule_id"] in request["payload"]["flagged"]}

    def items(values: list[str]) -> list[str]:
        if not values:
            return ["\\emph{none}\\par"]
        return (
            ["\\begin{itemize}\\setlength{\\itemsep}{1pt}"]
            + [f"\\item{{}} {tex(v)}" for v in values]  # {}: a leading [ is not the item's label
            + ["\\end{itemize}"]
        )

    author = briefing.get("written_by", "").removeprefix("llm:")
    seconds = f", {briefing['seconds']:.0f}~s" if "seconds" in briefing else ""
    lines = [
        "% Written by step6_report.py from the audit trail - do not edit",
        "\\begin{figure}[h]",
        "\\centering\\small",
        "\\fbox{\\begin{minipage}{0.93\\textwidth}",
        "\\textbf{Checks that failed} (written by the rules)\\par",
        *items([f"[{r}] {c['title']}: {STATUS[c['status']]}. {c['detail']}" for r, c in flagged.items()]),
        "\\medskip\\hrule\\medskip",
        f"\\textbf{{Briefing}} (written by {tex(author)}{seconds})\\par\\smallskip",
        f"\\textit{{Summary.}} {tex(briefing['summary'])}\\par\\smallskip",
        "\\textit{Points to check.}",
        *items(briefing["points_to_check"]),
        "\\textit{Documents to request.}",
        *items(briefing["documents_to_request"]),
        "\\end{minipage}}",
        f"\\caption{{What the reviewer receives for {tex(case_id)}, the first case of the anomaly "
        f"``{tex(ANOMALY_LABELS.get(anomaly, anomaly))}'': the failed checks, then the model's briefing, "
        "copied from the audit trail without editing.}",
        "\\label{fig:briefing}",
        "\\end{figure}",
    ]
    (out / "briefing_example.tex").write_text("\n".join(lines) + "\n")


def error_numbers(fields: pd.DataFrame) -> dict[str, str]:
    """Numbers of the error analysis: MIDV-2020 fields and document types."""
    n: dict[str, str] = {}
    midv = fields[fields["group"] == "midv"]
    by_field = midv.groupby("field")
    acc, empty = by_field["correct"].mean(), by_field["pred"].apply(lambda s: s.isna().mean())
    for field, name in [
        ("surname", "Surname"),
        ("given_names", "Given"),
        ("birth_date", "Birth"),
        ("expiry_date", "Expiry"),
        ("document_number", "DocNo"),
        ("nationality", "Nationality"),
        ("personal_number", "Personal"),
    ]:
        n[f"Midv{name}"], n[f"Midv{name}Empty"] = pct(acc.get(field), 0), pct(empty.get(field), 0)
    doc_type = midv["doc_id"].str.replace(r"^midv_(photo|scan_upright|templates)_|_\d+$", "", regex=True)
    by_type = midv.groupby(doc_type)["correct"].mean().sort_values()
    names = {
        "alb_id": "Albanian identity card",
        "aze_passport": "Azerbaijani passport",
        "esp_id": "Spanish identity card",
        "est_id": "Estonian identity card",
        "fin_id": "Finnish identity card",
        "grc_passport": "Greek passport",
        "lva_passport": "Latvian passport",
        "srb_passport": "Serbian passport",
        "svk_id": "Slovak identity card",
    }
    n["MidvWorstType"], n["MidvWorstAcc"] = names[by_type.index[0]], pct(by_type.iloc[0], 0)
    n["MidvBestType"], n["MidvBestAcc"] = names[by_type.index[-1]], pct(by_type.iloc[-1], 0)
    return n


def numbers(
    summary: dict, agent: dict, docs: pd.DataFrame, latency: pd.DataFrame, cfg: dict, out: Path, extra: dict
) -> None:
    n: dict[str, str] = dict(extra)
    o = summary["overall"]
    n["FieldsScored"] = f"{o['fields']:,}".replace(",", "{,}")
    n["DocsScored"] = str(o["documents"])
    n["AccOverall"] = pct(o["accuracy"], 1)
    for key, name in [("synthetic", "Syn"), ("midv", "Midv")]:
        b = summary["by_group"].get(key)
        if b:
            n[f"Acc{name}"] = pct(b["accuracy"], 1)
            n[f"Acc{name}Lo"], n[f"Acc{name}Hi"] = pct(b["ci95"][0], 1), pct(b["ci95"][1], 1)
            n[f"Docs{name}"] = str(b["documents"])
    for key, name in [
        ("synthetic/identity", "SynId"),
        ("synthetic/payslip", "Pay"),
        ("synthetic/bank_statement", "Stmt"),
        ("midv/identity", "MidvId"),
    ]:
        b = summary["by_doc_type"].get(key)
        if b:
            n[f"Acc{name}"] = pct(b["accuracy"], 1)
            n[f"Docs{name}"] = str(b["documents"])
    for key, b in summary["by_quality"].items():
        g, q = key.split("/")
        n[f"Acc{'Syn' if g == 'synthetic' else 'Midv'}{CONDITION_NAME[q].title()}"] = pct(b["accuracy"], 1)
    tx = summary.get("transactions")
    if tx:
        n["TxF"] = f"{tx['f1']:.2f}"
        n["TxP"], n["TxR"] = pct(tx["precision"], 1), pct(tx["recall"], 1)
        n["TxTrue"], n["TxMatched"], n["TxSign"] = str(tx["true"]), str(tx["matched"]), str(tx["sign_errors"])
    fu = summary.get("mrz_fusion")
    if fu:
        n["MrzDocs"], n["MrzValid"] = str(fu["documents_with_mrz"]), str(fu["documents_valid_mrz"])
        n["MrzLlm"], n["MrzFused"] = pct(fu["llm_accuracy"], 1), pct(fu["fused_accuracy"], 1)
    c = summary["classification"]
    n["ClassOk"], n["ClassN"], n["ClassKw"] = (
        str(c["synthetic_correct"]),
        str(c["synthetic_n"]),
        str(c["synthetic_by_keywords"]),
    )
    n["MidvKwOk"], n["MidvN"] = str(c["midv_keyword_correct"]), str(c["midv_n"])
    all_ok = docs[docs["n_fields"] > 0]
    n["DocsAllCorrect"] = pct(all_ok["all_correct"].mean(), 0)
    n["Retries"] = str(int((docs["attempts"].fillna(1) > 1).sum()))
    n["Failures"] = str(int(docs["error"].notna().sum()))
    if agent:
        for key, name in [
            ("anomalies_caught", "Caught"),
            ("anomalies_referred", "Referred"),
            ("false_referrals", "FalseRef"),
            ("straight_through", "Straight"),
            ("oracle_anomalies_caught", "OracleCaught"),
            ("oracle_false_referrals", "OracleFalseRef"),
        ]:
            r = agent[key]
            n[f"Agent{name}K"], n[f"Agent{name}N"] = str(r["k"]), str(r["n"])
            n[f"Agent{name}"] = pct(r["rate"], 0)
            n[f"Agent{name}Lo"], n[f"Agent{name}Hi"] = pct(r["ci95"][0], 0), pct(r["ci95"][1], 0)
        n["AgentCases"], n["AgentClean"], n["AgentAnomalous"] = (
            str(agent["cases"]),
            str(agent["clean"]),
            str(agent["anomalous"]),
        )
        n["AuditEvents"] = str(agent["audit"]["events"])
        n["AuditIntact"] = "intact" if agent["audit"]["chain_intact"] else "broken"
        n["CaseSec"] = f"{agent['median_case_seconds']:.0f}"
        b = agent.get("briefings") or {}
        if b.get("by_model"):
            n["BriefReferred"], n["BriefByModel"] = str(b["referred"]), str(b["by_model"])
            n["BriefByTemplate"] = str(b["by_template"])
            n["BriefOtherRules"] = str(b["cite_a_rule_that_did_not_fail"])
            n["BriefSec"] = f"{b['median_seconds']:.0f}"
        reasons = agent.get("false_referral_rules") or {}
        n["FalseRefRules"] = ", ".join(f"{k} ({v})" for k, v in reasons.items()) or "none"
    for r in latency.itertuples():
        key = {
            "Identity (synthetic)": "SynId",
            "Identity (MIDV-2020)": "MidvId",
            "Payslip": "Pay",
            "Bank statement": "Stmt",
        }[r.label]
        n[f"Sec{key}"] = f"{r.ocr + r.llm:.0f}"
        n[f"Ocr{key}"] = f"{r.ocr:.1f}"
    n["Model"] = cfg["llm"]["model"].replace("_", "\\_")
    n["OnboardingDate"] = long_date(cfg["kyc"]["onboarding_date"])
    rules = load_rules()["rules"]
    n["Rules"] = str(len(rules))
    n["RulesReview"] = str(sum(r["severity"] in ("high", "medium") for r in rules.values()))
    sanctions = get_paths(cfg)["sanctions"] / "un_consolidated.xml"
    if sanctions.exists():
        people = load_list(sanctions)
        n["SanctionsPeople"] = str(len(people))
        n["SanctionsWithDob"] = str(sum(bool(p.birth_dates) for p in people))
    syn, midv = cfg["synthetic"], cfg["midv"]
    n["SynCases"] = str(syn["n_clean"] + syn["n_per_anomaly"] * len(ANOMALY_LABELS))
    n["SynClean"], n["SynPerAnomaly"] = str(syn["n_clean"]), str(syn["n_per_anomaly"])
    n["SynAnomalyTypes"] = str(len(ANOMALY_LABELS))
    n["MidvTypes"], n["MidvPerType"] = str(len(midv["doc_types"])), str(cfg["evaluation"]["midv_per_type"])
    risk = cfg["high_risk_jurisdictions"]
    n["FatfAsOf"] = long_date(risk["as_of"])
    body = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(n.items()))
    (out / "numbers.tex").write_text("% Written by step6_report.py - do not edit\n" + body + "\n")


def main(cfg: dict) -> None:
    paths = get_paths(cfg)
    res, out = paths["results"], paths["figures"]
    fields = pd.read_csv(res / "fields.csv")
    fields["group"] = np.where(fields["source"] == "synthetic", "synthetic", "midv")
    docs = pd.read_csv(res / "documents.csv")
    docs["group"] = np.where(docs["source"] == "synthetic", "synthetic", "midv")
    summary = json.loads((res / "summary.json").read_text())
    agent_file = res / "agent_summary.json"
    agent = json.loads(agent_file.read_text()) if agent_file.exists() else {}
    fig_fields(fields, out)
    table = fig_conditions(fields, out)
    latency = fig_latency(docs, out)
    fig_example(paths, out)
    if agent:
        cases = pd.read_csv(res / "agent_cases.csv")
        fig_agent(cases, out)
        latex_table_agent(cases, out)
        latex_briefing(cases, paths, out)
    latex_table_rules(out)
    latex_table_conditions(table, out)
    numbers(summary, agent, docs, latency, cfg, out, error_numbers(fields))
    log.info("Figures and numbers written to %s", out)


if __name__ == "__main__":
    setup_logging()
    main(load_config())
