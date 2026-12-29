# The public demo. Visitors can search the photos in demo/ but not change them.
FROM node:24-slim AS pages
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend .
RUN npm run build

FROM python:3.13-slim
RUN useradd -m -u 1000 user
WORKDIR /app
# The CPU version. The usual one brings several GB of graphics card files.
RUN pip install --no-cache-dir "torch>=2.16,<3" --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir "fastapi>=0.115" "numpy>=2" "pillow>=11" "transformers>=5.27,<6" "uvicorn>=0.32"
ENV DEMO=1 DATA_DIR=/app/demo MODEL_DIR=/app/models ALLOWED_HOSTS=* PYTHONUNBUFFERED=1
COPY backend/app backend/app
RUN cd backend && python -c "from pathlib import Path; from app.model import Model; Model(Path('/app/models'))"
COPY --from=pages /app/dist frontend/dist
COPY --chown=user demo demo
USER user
WORKDIR /app/backend
EXPOSE 7860
CMD ["uvicorn", "app.main:real_app", "--factory", "--host", "0.0.0.0", "--port", "7860"]
