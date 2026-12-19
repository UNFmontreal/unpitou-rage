# syntax=docker/dockerfile:1

#
# Build stage: install the package and its dependencies into a venv
#
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS build

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python .

#
# Runtime stage
#
FROM python:3.12-slim-bookworm

LABEL org.opencontainers.image.source="https://github.com/UNFmontreal/unpitou-rage" \
      org.opencontainers.image.description="unpitou-rage command line tool" \
      org.opencontainers.image.licenses="MIT"

COPY --from=build /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /data

ENTRYPOINT ["unpitou-rage"]
