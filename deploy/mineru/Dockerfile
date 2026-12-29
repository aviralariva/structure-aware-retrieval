# MinerU 4.x parsing service. Version pinned so output schema stays stable.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
ARG MINERU_VERSION=4.4.0
RUN pip install --no-cache-dir "mineru==${MINERU_VERSION}"
WORKDIR /data
