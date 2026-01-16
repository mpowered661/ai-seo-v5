FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .
COPY ai_seo_engine/ ./ai_seo_engine/
COPY static/ ./static/
CMD ["python", "app.py"]
