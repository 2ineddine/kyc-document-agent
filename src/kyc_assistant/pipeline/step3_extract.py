"""Step 3: OCR and extraction of every document of the evaluation.

    python -m kyc_assistant.pipeline.step3_extract

Synthetic documents go through the same path as in the agent: keyword classification (the model
only when the keywords are not conclusive), then extraction. MIDV-2020 documents are identity
documents by construction: they are extracted with the identity schema, and the keyword
classifier's answer is recorded for the classification accuracy.

Documents are processed grouped by type, so the server reuses the prompt prefix (system prompt and
instructions) from one request to the next. One output per document,
artifacts/extractions/<doc_id>.json (fields, timings, tokens, OCR confidence, MRZ lines), skipped
on a re-run while the image's SHA-256 is unchanged.
On a 2-core laptop CPU this step takes about 6 hours; the answers are cached.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

from kyc_assistant.agent.services import make_llm
from kyc_assistant.config import ROOT, get_paths, load_config, setup_logging
from kyc_assistant.datasets import midv2020
from kyc_assistant.reading.extract import PROMPT_VERSION, Extractor, classify_keywords
from kyc_assistant.reading.mrz import find_mrz_lines
from kyc_assistant.reading.ocr import OcrEngine

log = logging.getLogger(__name__)
TYPE_ORDER = {"identity": 0, "payslip": 1, "bank_statement": 2}


def documents(cfg: dict, paths: dict) -> list[dict]:
    """Every document of the evaluation, with what is known about it."""
    docs = []
    for case in json.loads((paths["synthetic"] / "cases.json").read_text()):
        for d in case["documents"]:
            docs.append(
                {
                    "doc_id": d["doc_id"],
                    "path": str(ROOT / d["path"]),
                    "source": "synthetic",
                    "true_type": d["doc_type"],
                    "quality": d["quality"],
                    "layout": d["layout"],
                    "case_id": case["case_id"],
                    "given_type": None,
                }
            )
    m, per_type = cfg["midv"], cfg["evaluation"]["midv_per_type"]
    for source in m["sources"]:
        for doc in midv2020.load(paths["midv"], source, m["doc_types"], m["indices"][:per_type]):
            docs.append(
                {
                    "doc_id": doc.doc_id,
                    "path": str(doc.image),
                    "source": f"midv_{source}",
                    "true_type": "identity",
                    "quality": source,
                    "layout": doc.doc_type,
                    "case_id": None,
                    "given_type": "identity",
                }
            )
    return sorted(docs, key=lambda d: (TYPE_ORDER[d["true_type"]], d["source"] != "synthetic", d["doc_id"]))


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def done(d: dict, out_dir: Path) -> bool:
    """Extracted already, without error, from the same image (a regenerated document, or one whose
    extraction failed, is extracted again)."""
    f = out_dir / f"{d['doc_id']}.json"
    if not f.exists():
        return False
    result = json.loads(f.read_text())
    return result.get("error") is None and result.get("image_sha256") == sha256(d["path"])


def main(cfg: dict) -> None:
    paths = get_paths(cfg)
    ocr = OcrEngine(paths["ocr_cache"])
    extractor = Extractor(make_llm(cfg, paths))
    docs = documents(cfg, paths)
    todo = [d for d in docs if not done(d, paths["extractions"])]
    log.info("%d documents, %d to extract", len(docs), len(todo))
    t_start = time.perf_counter()
    for i, d in enumerate(todo, start=1):
        result = dict(d, image_sha256=sha256(d["path"]))
        o = ocr.read(Path(d["path"]))
        result.update(
            ocr_seconds=round(o.seconds, 2),
            ocr_confidence=round(o.mean_confidence, 4),
            ocr_lines=len(o.lines),
            mrz_lines=find_mrz_lines(o.lines),
            keyword_type=classify_keywords(o.text),
            prompt_version=PROMPT_VERSION,
        )
        try:
            ext = extractor.run(o.text, d["given_type"])
            result.update(
                doc_type=ext.doc_type,
                classified_by=ext.classified_by,
                fields=ext.data.model_dump(mode="json"),
                llm=ext.meta.__dict__,
                error=None,
            )
        except Exception as err:
            log.warning("%s: %s", d["doc_id"], err)
            meta = getattr(err, "meta", None)
            result.update(
                doc_type=d["given_type"],
                fields=None,
                error=str(err)[:500],
                llm=meta.__dict__ if meta else None,
            )
        (paths["extractions"] / f"{d['doc_id']}.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1)
        )
        elapsed = time.perf_counter() - t_start
        llm_s = (result.get("llm") or {}).get("seconds", 0)
        log.info(
            "[%d/%d] %-40s %-14s ocr %4.1fs llm %5.1fs | eta %.1f h",
            i,
            len(todo),
            d["doc_id"],
            result.get("doc_type"),
            o.seconds,
            llm_s,
            elapsed / i * (len(todo) - i) / 3600,
        )


if __name__ == "__main__":
    setup_logging()
    main(load_config())
