# syntax=docker/dockerfile:1
# Kaggle Autopilot — reproducible runtime image.
#
#   docker build -t kaggle-autopilot .
#   docker run --rm --env-file .env -v "$PWD/runs:/app/runs" \
#       kaggle-autopilot run "https://www.kaggle.com/competitions/<slug>"
#
# Credentials come from --env-file at run time; nothing secret is baked in.
FROM ubuntu:24.04

# Ubuntu 24.04 ships Python 3.12. LightGBM needs the OpenMP runtime (libgomp1).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 python3-venv libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# uv from PyPI, in its own venv (the system Python is externally managed).
RUN python3 -m venv /opt/uv \
    && /opt/uv/bin/pip install --no-cache-dir "uv>=0.11,<0.12" \
    && ln -s /opt/uv/bin/uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=python3.12 \
    PYTHONUNBUFFERED=1

# Dependencies first (cached until uv.lock changes); --locked fails the build
# if uv.lock is stale. The heavy `deep` and test-only `dev` extras are skipped.
COPY pyproject.toml uv.lock README.md ./
# The uv cache lives in a BuildKit cache mount, not in the image (saves ~2 GB).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project

COPY agent ./agent
COPY configs ./configs
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked

ENV PATH="/app/.venv/bin:$PATH"
# Run artifacts (state.json, models, submissions) — mount a volume to keep them.
VOLUME ["/app/runs"]
ENTRYPOINT ["python", "-m", "agent"]
CMD ["--help"]
