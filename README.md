# GenAI KYC Assistant

Opening a bank account means checking three documents: an ID, a payslip and a bank statement.
This assistant **reads** them (OCR + a local Mistral model), **checks** them against 17 rules
taken from public AML guidance, **approves** clean files and **sends every other file to a
person**, with a briefing. Every step is written to a tamper-evident audit trail.

The model (Ministral 3 3B) runs on the same machine through Ollama, so no document leaves
it (GDPR). Everything runs on a laptop with 8 GB of RAM and no GPU.

<p align="center"><img src="report/generated/example.png" width="760"
  alt="A phone photo of a synthetic passport and the fields read from it"></p>

## Results

| | |
|---|---|
| Fields read exactly right, 180 synthetic documents | **97.5%** |
| Fields read exactly right, 108 MIDV-2020 IDs (real templates, hand-annotated) | **68.3%** |
| Planted anomalies sent to a person by the right rule | **36 / 36** |
| Clean customers approved with no review | **17 / 24** (the other 7: reading errors caught by a check) |

Details, method and limits: [report/report.pdf](report/report.pdf).

## How it works

```mermaid
flowchart LR
    A[3 document images] --> B["reading/<br/>OCR + model -> Pydantic record"]
    B --> C["rules/<br/>17 KYC checks"]
    C -- all pass --> D[approve]
    C -- a check fails --> E["agent/<br/>model writes a briefing"] --> F["human review<br/>LangGraph interrupt()"]
```

- The **model only reads** (fills a JSON schema) and writes the reviewer's briefing. The
  **rules decide**, in code, so the same documents always give the same result.
- The passport/ID **MRZ is parsed by code** (ICAO 9303 check digits) and compared with what the
  model read: an altered field shows up as a disagreement.
- **Nothing is rejected automatically**: a person decides, and must give a reason.

## Where things are

```
configs/            config.yaml (every setting) · kyc_rules.yaml (the 17 rules and their sources)
src/kyc_assistant/
  datasets/         synthetic customers with planted anomalies · MIDV-2020 loader
  reading/          ocr.py · llm.py (local-only client) · extract.py · schemas.py · mrz.py
  rules/            engine.py (the checks) · screening.py (UN sanctions) · validators.py (IBAN, SIRET)
  agent/            graph.py (LangGraph workflow) · audit.py (hash-chained log) · services.py
  evaluation/       field-level metrics, figure style
  pipeline/         step1_download ... step6_report, one per `make` target
  cli.py            the `kyc` command: run a case, review it, read the audit trail
tests/              unit tests (no model needed)
deploy/             Docker: Ollama + the app on a network with no internet access
report/             LaTeX report; every number comes from report/generated/numbers.tex
```

## Run it

```bash
make setup && make model    # Python env, then pull the model into Ollama (3 GB)
make serve &                # Ollama with settings that fit in 8 GB of RAM
make all                    # data -> extraction (~6 h on a CPU) -> evaluation -> agent -> report
make demo                   # a flagged case: reviewer view, decision, audit trail
make test                   # unit tests
```

```bash
kyc run --case-id C1 id.jpg payslip.jpg statement.png    # approved, or waiting for review
kyc review show C1                                        # failed checks + briefing
kyc review decide C1 --outcome request_documents --reviewer alice --reason "..."
kyc audit verify                                          # recompute the hash chain
```

Data: synthetic documents generated here; [MIDV-2020](https://arxiv.org/abs/2107.00396)
(CC BY-SA 2.5); the [UN Security Council sanctions list](https://scsanctions.un.org/resources/xml/en/consolidated.xml).
