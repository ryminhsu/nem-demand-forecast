FROM python:3.12-slim
WORKDIR /app
COPY requirements-live.txt .
RUN pip install --no-cache-dir -r requirements-live.txt
COPY src/ src/
COPY api/ api/
COPY models/ models/
COPY assistant/ assistant/
COPY README.md ./
COPY docs/live.json docs/live_history.csv docs/
COPY results/metrics.json results/
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.app:app --host 0.0.0.0 --port ${PORT}"]
