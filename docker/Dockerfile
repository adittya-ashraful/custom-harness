# Single shared Docker image for both Harness API Server and Queue Worker containers.
# Build from repository root:
#   docker build -f docker/Dockerfile -t harness-agent-server:latest .

FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Install minimal system dependencies + uv binary
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Install locked dependencies first for Docker layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy project source and SQL migrations, then install the harness package
COPY src ./src
COPY migrations ./migrations
RUN uv sync --frozen --no-dev

# Run as non-root user
RUN useradd --create-home --shell /bin/bash harness \
    && chown -R harness:harness /app
USER harness

EXPOSE 8000

# Default command runs the stateless API Server; override to `harness-worker`
# or `python -m harness.agent_server.worker` for Queue Worker containers.
CMD ["uvicorn", "harness.agent_server.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
