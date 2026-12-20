# One command per pipeline step. `make help` lists them.

PYTHON      := .venv/bin/python
PYTHON_BASE ?= python3.11
STEP        := $(PYTHON) -m kyc_assistant.pipeline
MODEL       ?= ministral-3:3b

.PHONY: help setup model serve data synthetic extract evaluate agent report all demo test lint format

help:  ## List the available commands
	@grep -E '^[a-z-]+:.*## ' Makefile | awk 'BEGIN {FS = ":.*## "}; {printf "  make %-10s %s\n", $$1, $$2}'

setup:  ## Create .venv and install the project
	$(PYTHON_BASE) -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

model:  ## Pull Ministral 3 3B (Q4_K_M, 3 GB) into Ollama
	ollama pull $(MODEL)

serve:  ## Start Ollama with the settings that fit in 8 GB of RAM (4k context, 8-bit KV cache)
	OLLAMA_CONTEXT_LENGTH=4096 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_FLASH_ATTENTION=1 \
		OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=4h ollama serve

# --- Pipeline steps ------------------------------------------------------------
data:  ## 1. UN sanctions list and the MIDV-2020 subset (FTP, 30 min to 2 h)
	$(STEP).step1_download

synthetic:  ## 2. 60 synthetic customers: ID, payslip, statement; 36 with an injected anomaly
	$(STEP).step2_synthetic

extract:  ## 3. OCR + model extraction of the 288 documents (about 6 h on a 2-core laptop CPU)
	$(STEP).step3_extract

evaluate:  ## 4. Field-level accuracy against the generator's values and MIDV-2020's annotations
	$(STEP).step4_evaluate

agent:  ## 5. The LangGraph agent on every case: are the anomalies sent to a human? (about 1 h 45)
	$(STEP).step5_agent

report:  ## 6. Figures and numbers of the report, then report/report.pdf
	$(STEP).step6_report
	cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet report.tex

all: data synthetic extract evaluate agent report  ## Every step, from the downloads to the PDF

demo:  ## Show a flagged case (statement over 90 days old) to the reviewer, decide it, print its audit trail
	.venv/bin/kyc review list
	.venv/bin/kyc review show case_002
	.venv/bin/kyc review decide case_002 --outcome request_documents --reviewer demo \
		--reason "Statement over 90 days old: ask for one of the last three months"
	.venv/bin/kyc audit show case_002
	.venv/bin/kyc audit verify

# --- Quality ----------------------------------------------------------------------
test:  ## Run the unit tests (no model server needed)
	$(PYTHON) -m pytest

lint:  ## Check code style and common mistakes
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

format:  ## Reformat the code
	$(PYTHON) -m ruff format src tests
	$(PYTHON) -m ruff check --fix src tests
