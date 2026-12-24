FROM python:3.12-slim
WORKDIR /app
COPY requirements*.txt constraints.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 && pip install --no-cache-dir -r requirements-service.txt && pip check
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --no-create-home app
COPY alignserve ./alignserve
ENV MODELS_DIR=/models RUN_DIR=/runs TORCH_THREADS=4 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn","alignserve.server:app","--host","0.0.0.0","--port","8000","--no-access-log"]
