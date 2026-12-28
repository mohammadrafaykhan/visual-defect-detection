FROM python:3.12-slim

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY defects/__init__.py defects/crop.py defects/image.py defects/runtime.py defects/server.py defects/page.html defects/

# The model is mounted at /model: card.json plus model.onnx or model-int8.onnx.
RUN useradd --system app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["uvicorn", "--factory", "defects.server:from_environment", "--host", "0.0.0.0", "--port", "8000"]
