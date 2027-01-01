FROM python:3.12-slim-bookworm

WORKDIR /opt/lsp
COPY pyproject.toml LICENSE NOTICE ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir '.[gpu,runpod]'

CMD ["python", "-m", "lsp.worker"]
