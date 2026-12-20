"""Step 4: field-level accuracy of the extraction.

    python -m kyc_assistant.pipeline.step4_evaluate

Truth: the generator's values for the synthetic documents; the hand-typed annotations of the
MIDV-2020 authors for the mock identity documents.

Outputs (artifacts/results):
- fields.csv: one row per document and field (truth, prediction, correct, similarity)
- field_accuracy.csv: accuracy per source, document type and field
- documents.csv: per document: fields correct, timings, tokens, OCR confidence, classification
- transactions.csv: matching of bank statement operations
- mrz_fusion.csv: identity fields from the model alone and with the MRZ when its check digits pass
- summary.json: the headline numbers
"""

from __future__ import annotations

import json
import logging
from datetime import date

import pandas as pd

from kyc_assistant.config import get_paths, load_config, setup_logging
from kyc_assistant.datasets import midv2020
from kyc_assistant.evaluation.metrics import compare, match_transactions, score_document
from kyc_assistant.reading.mrz import parse as parse_mrz

log = logging.getLogger(__name__)
# Fields taken from the MRZ when its check digits pass: those whose positions are typed (digits for
# dates, letters for codes), where OCR confusions are corrected by position. The document number
# mixes both: an S read as 5 can keep the check digit valid, so the model's reading is kept.
MRZ_FIELDS = ["birth_date", "expiry_date", "sex", "nationality"]


def truths(cfg: dict, paths: dict) -> dict[str, dict]:
    out = {}
    for case in json.loads((paths["synthetic"] / "cases.json").read_text()):
        for d in case["documents"]:
            out[d["doc_id"]] = d["truth"]
    m = cfg["midv"]
    for source in m["sources"]:
        for doc in midv2020.load(paths["midv"], source, m["doc_types"], m["indices"]):
            out[doc.doc_id] = {k: (v.isoformat() if isinstance(v, date) else v) for k, v in doc.truth.items()}
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return centre - half, centre + half


def main(cfg: dict) -> dict:
    paths = get_paths(cfg)
    truth = truths(cfg, paths)
    extractions = [json.loads(p.read_text()) for p in sorted(paths["extractions"].glob("*.json"))]
    log.info("%d extracted documents", len(extractions))
    field_rows, doc_rows, tx_rows, fusion_rows = [], [], [], []
    for e in extractions:
        t = truth[e["doc_id"]]
        kind = e["true_type"]
        pred = e.get("fields") if e.get("doc_type") == kind else None  # wrong schema = every field wrong
        rows = score_document(t, pred)
        for r in rows:
            field_rows.append(
                {
                    "doc_id": e["doc_id"],
                    "source": e["source"],
                    "doc_type": kind,
                    "quality": e["quality"],
                    "layout": e["layout"],
                    **r,
                }
            )
        llm = e.get("llm") or {}
        doc_rows.append(
            {
                "doc_id": e["doc_id"],
                "source": e["source"],
                "doc_type": kind,
                "quality": e["quality"],
                "layout": e["layout"],
                "predicted_type": e.get("doc_type"),
                "keyword_type": e.get("keyword_type"),
                "classified_by": e.get("classified_by"),
                "error": e.get("error"),
                "n_fields": len(rows),
                "n_correct": sum(r["correct"] for r in rows),
                "all_correct": all(r["correct"] for r in rows) if rows else False,
                "ocr_seconds": e.get("ocr_seconds"),
                "ocr_confidence": e.get("ocr_confidence"),
                "llm_seconds": llm.get("seconds"),
                "prompt_tokens": llm.get("prompt_tokens"),
                "completion_tokens": llm.get("completion_tokens"),
                "attempts": llm.get("attempts"),
                "mrz_found": bool(e.get("mrz_lines")),
            }
        )
        if kind == "bank_statement":
            m = match_transactions(t.get("transactions", []), (pred or {}).get("transactions", []))
            tx_rows.append({"doc_id": e["doc_id"], "quality": e["quality"], "layout": e["layout"], **m})
        if kind == "identity" and e.get("mrz_lines"):
            parsed = parse_mrz(e["mrz_lines"], date.fromisoformat(str(cfg["kyc"]["onboarding_date"])))
            valid = bool(parsed and parsed.valid)
            for f in MRZ_FIELDS:
                if t.get(f) is None:
                    continue
                llm_ok = compare(f, t[f], (pred or {}).get(f))[0]
                mrz_value = getattr(parsed, f) if valid else None
                if isinstance(mrz_value, date):
                    mrz_value = mrz_value.isoformat()
                fused = mrz_value if valid and mrz_value not in (None, "") else (pred or {}).get(f)
                fusion_rows.append(
                    {
                        "doc_id": e["doc_id"],
                        "source": e["source"],
                        "field": f,
                        "mrz_valid": valid,
                        "llm_correct": llm_ok,
                        "fused_correct": compare(f, t[f], fused)[0],
                    }
                )

    res = paths["results"]
    fields = pd.DataFrame(field_rows)
    docs = pd.DataFrame(doc_rows)
    fields.to_csv(res / "fields.csv", index=False)
    docs.to_csv(res / "documents.csv", index=False)
    pd.DataFrame(tx_rows).to_csv(res / "transactions.csv", index=False)
    fusion = pd.DataFrame(fusion_rows)
    fusion.to_csv(res / "mrz_fusion.csv", index=False)

    fields["group"] = fields["source"].where(fields["source"] == "synthetic", "midv")
    acc = (
        fields.groupby(["group", "doc_type", "field"])
        .agg(n=("correct", "size"), correct=("correct", "sum"), similarity=("similarity", "mean"))
        .reset_index()
    )
    acc["accuracy"] = acc["correct"] / acc["n"]
    acc.to_csv(res / "field_accuracy.csv", index=False)

    def block(df: pd.DataFrame) -> dict:
        k, n = int(df["correct"].sum()), len(df)
        lo, hi = wilson(k, n)
        return {
            "fields": n,
            "correct": k,
            "accuracy": k / n if n else None,
            "ci95": [lo, hi],
            "documents": int(df["doc_id"].nunique()),
        }

    summary: dict = {"overall": block(fields), "by_group": {}, "by_doc_type": {}, "by_quality": {}}
    for g, df in fields.groupby("group"):
        summary["by_group"][g] = block(df)
    for (g, t), df in fields.groupby(["group", "doc_type"]):
        summary["by_doc_type"][f"{g}/{t}"] = block(df)
    for (g, q), df in fields.groupby(["group", "quality"]):
        summary["by_quality"][f"{g}/{q}"] = block(df)
    syn = docs[docs["source"] == "synthetic"]
    summary["classification"] = {
        "synthetic_correct": int((syn["predicted_type"] == syn["doc_type"]).sum()),
        "synthetic_n": len(syn),
        "synthetic_by_keywords": int((syn["classified_by"] == "keywords").sum()),
        "midv_keyword_correct": int(
            (docs.loc[docs["source"] != "synthetic", "keyword_type"] == "identity").sum()
        ),
        "midv_n": int((docs["source"] != "synthetic").sum()),
    }
    if tx_rows:
        tx = pd.DataFrame(tx_rows)
        p = tx["matched"].sum() / max(tx["n_pred"].sum(), 1)
        r = tx["matched"].sum() / max(tx["n_true"].sum(), 1)
        summary["transactions"] = {
            "statements": len(tx),
            "true": int(tx["n_true"].sum()),
            "predicted": int(tx["n_pred"].sum()),
            "matched": int(tx["matched"].sum()),
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0,
            "sign_errors": int(tx["sign_errors"].sum()),
        }
    if not fusion.empty:
        ok = fusion[fusion["mrz_valid"]]
        summary["mrz_fusion"] = {
            "documents_with_mrz": int(fusion["doc_id"].nunique()),
            "documents_valid_mrz": int(ok["doc_id"].nunique()),
            "llm_accuracy": float(ok["llm_correct"].mean()) if len(ok) else None,
            "fused_accuracy": float(ok["fused_correct"].mean()) if len(ok) else None,
            "fields": len(ok),
        }
    timing = docs.groupby("doc_type")[
        ["ocr_seconds", "llm_seconds", "prompt_tokens", "completion_tokens"]
    ].median()
    summary["median_timing"] = json.loads(timing.to_json(orient="index"))
    summary["model"] = cfg["llm"]["model"]
    (res / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log.info("Field accuracy: %s", {k: round(v["accuracy"], 3) for k, v in summary["by_doc_type"].items()})
    return summary


if __name__ == "__main__":
    setup_logging()
    main(load_config())
