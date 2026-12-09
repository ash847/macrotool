# MacroTool V2 hosted MCP server. Built by v2/deploy/deploy.sh, which stages the committed copies of the folders the
# server needs (engine folders + v2) in a temporary directory and deploys from there: app secrets
# (.streamlit/secrets.toml, .env) are never uploaded, let alone copied into the image.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PYTHONPATH=/app
WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && useradd --create-home --uid 10001 macrotool

COPY agentic ./agentic
COPY analytics ./analytics
COPY config ./config
COPY data ./data
COPY knowledge ./knowledge
COPY knowledge_engine ./knowledge_engine
COPY pricing ./pricing
COPY v2 ./v2
RUN rm -rf v2/tests v2/eval/runs && chown -R macrotool /app

USER macrotool
EXPOSE 8080
CMD ["python", "-m", "v2.mcp_adapter.http_server"]
