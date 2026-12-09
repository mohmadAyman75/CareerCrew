# CareerCrew web app: one container, one process (api/main.py serves the API at /api and ui/ at /).
# Built by Render (render.yaml, free web service) and by `docker compose up --build` locally.
#
# One uvicorn worker on purpose: sessions and the LangGraph checkpointer live in this process's memory,
# so a second worker would not see the first one's sessions. The LLMs run on Groq (no GPU needed).
# GROQ_API_KEY comes from the environment (a Render environment variable, or .env through docker-compose.yml).

FROM python:3.10-slim

# LibreOffice (Writer only, no GUI) for the .pdf download, plus fonts the DOCX template can fall back to
RUN apt-get update \
    && apt-get install -y --no-install-recommends libreoffice-writer-nogui fonts-dejavu-core fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face runs the container as uid 1000; LibreOffice needs a writable HOME for its profile
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR $HOME/app

# Dependencies first, so a code-only change reuses this layer
COPY --chown=user requirements.txt .
RUN pip install --user -r requirements.txt

COPY --chown=user . .

# Render passes the port to listen on in $PORT; elsewhere (docker compose) it is 7860
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT', '7860'), timeout=4)"

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1"]
