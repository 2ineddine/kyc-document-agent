# The KYC app: OCR (RapidOCR on onnxruntime, CPU), rules, LangGraph workflow, audit trail.
# The model runs in the ollama service of docker-compose.yml.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY configs ./configs
RUN pip install --no-cache-dir -e .

# Fetch the OCR models at build time, so the running container needs no internet access.
RUN python -c "from kyc_assistant.reading.ocr import OcrEngine; OcrEngine()._load()"

ENTRYPOINT []
CMD ["kyc", "--help"]
