FROM python:3.11-slim
WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt
COPY src/crop_disease/__init__.py src/crop_disease/api.py src/crop_disease/serving.py ./src/crop_disease/
ENV EARTHWORM_BUNDLE=/model PYTHONDONTWRITEBYTECODE=1
USER 65534:65534
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.crop_disease.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--limit-concurrency", "8"]
