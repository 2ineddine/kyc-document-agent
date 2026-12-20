"""Step 2: synthetic customers, their documents and the true content of each document.

    python -m kyc_assistant.pipeline.step2_synthetic

Outputs:
- data/synthetic/images/<doc_id>.png|jpg: identity document, payslip, bank statement per case
- data/synthetic/cases.json: per case, the injected anomaly, the rule expected to catch it, the
  documents (path, capture condition, layout) and their true fields
"""

from __future__ import annotations

import json
import logging
import random
from datetime import date

from kyc_assistant.config import get_paths, load_config, onboarding_date, setup_logging
from kyc_assistant.datasets.synthetic import render
from kyc_assistant.datasets.synthetic.degrade import degrade
from kyc_assistant.datasets.synthetic.people import ANOMALIES, Generator
from kyc_assistant.rules.screening import load_list

log = logging.getLogger(__name__)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, date):
        return obj.isoformat()
    if hasattr(obj, "quantize"):  # Decimal
        return float(obj)
    return obj


def sanctioned_people(path) -> list[dict]:
    """Listed individuals usable as synthetic 'hits': Latin name of 2-3 words, exact date of birth."""
    out = []
    for p in load_list(path):
        words = p.full_name.split()
        if p.birth_dates and 2 <= len(words) <= 3 and p.given_names and p.surname and p.full_name.isascii():
            out.append(
                {
                    "given_names": p.given_names,
                    "surname": p.surname,
                    "birth_date": p.birth_dates[0],
                    "reference": p.reference,
                }
            )
    return out


def main(cfg: dict) -> None:
    paths = get_paths(cfg)
    out_dir = paths["synthetic"] / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    s = cfg["synthetic"]
    hr = cfg["high_risk_jurisdictions"]
    gen = Generator(
        cfg["seed"],
        onboarding_date(cfg),
        sanctioned_people(paths["sanctions"] / "un_consolidated.xml"),
        hr["call_for_action"] + hr["increased_monitoring"],
    )
    plan = [None] * s["n_clean"] + [a for a in ANOMALIES for _ in range(s["n_per_anomaly"])]
    random.Random(cfg["seed"]).shuffle(plan)
    rng = random.Random(cfg["seed"] + 1)
    qualities, weights = zip(*s["qualities"].items(), strict=True)
    cases = []
    for i, anomaly in enumerate(plan, start=1):
        case = gen.case(f"case_{i:03d}", anomaly)
        docs = []
        for kind, truth, printed, draw in [
            ("identity", case.identity, case.identity_print, render.render_identity),
            ("payslip", case.payslip, case.payslip_print, render.render_payslip),
            ("bank_statement", case.statement, case.statement_print, render.render_statement),
        ]:
            quality = rng.choices(qualities, weights)[0]
            image = degrade(draw(truth, printed, rng), quality, rng)
            doc_id = f"{case.case_id}_{kind}"
            path = out_dir / f"{doc_id}.{'png' if quality == 'clean' else 'jpg'}"
            image.save(path, **({"quality": 92} if quality != "clean" else {}))
            layout = printed.get("layout", truth.get("document_type"))
            docs.append(
                {
                    "doc_id": doc_id,
                    "doc_type": kind,
                    "path": str(path.relative_to(paths["synthetic"].parent.parent)),
                    "quality": quality,
                    "layout": layout,
                    "truth": _jsonable(truth),
                }
            )
        cases.append(
            {
                "case_id": case.case_id,
                "anomaly": anomaly,
                "expected_rules": sorted(case.expected_rules),
                "documents": docs,
                "mrz": case.identity_print["mrz"],
            }
        )
        log.info("%s %-24s %s", case.case_id, anomaly or "clean", " ".join(d["quality"] for d in docs))
    (paths["synthetic"] / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False))
    log.info("%d cases, %d documents", len(cases), 3 * len(cases))


if __name__ == "__main__":
    setup_logging()
    main(load_config())
