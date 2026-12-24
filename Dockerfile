# The public server: Flask API and web page with one compressed model.
#   docker build -t detector .
#   docker run --rm -p 8000:8000 --memory 512m detector
# Another model: --build-arg MODEL_VERSION=<folder in artifacts/models>.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt && python -m compileall -q /usr/local/lib

COPY api_server.py inference_svm.py model_bundle.py combined_bundle.py preprocess_utils.py ./
COPY data_pipeline/__init__.py data_pipeline/text.py data_pipeline/
COPY static static

ARG MODEL_VERSION=v3-int8
ENV MODEL_VERSION=${MODEL_VERSION}
COPY artifacts/models/${MODEL_VERSION} artifacts/models/${MODEL_VERSION}

# Loads the model once, so a missing or damaged file fails the build and not the first visitor.
RUN python inference_svm.py "The build runs this sentence through the model."

RUN useradd --no-create-home app
USER app

# The disk of a free host is wiped at every restart, so feedback is off.
ENV FEEDBACK_ENABLED=false PORT=8000
EXPOSE 8000
# One worker, because each one holds its own model in memory.
CMD ["sh", "-c", "exec gunicorn api_server:app --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 120"]
