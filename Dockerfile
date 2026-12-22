# syntax=docker/dockerfile:1
FROM python:3.12-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy

# OpenMP and OpenCV's X11 backend for WSLg.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libatomic1 \
        libgl1 \
        libglib2.0-0t64 \
        libgomp1 \
        libsm6 \
        libxext6 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --torch-backend=cpu -r /tmp/requirements.txt

# docker-compose.yaml mounts the sample directories here.
WORKDIR /app

CMD ["sleep", "infinity"]
