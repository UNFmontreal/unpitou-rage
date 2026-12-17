#
# Build wheel
#
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS src
COPY . /src
RUN pip install virtualenv

RUN virtualenv --system-site-packages /opt/venv \
	&& . /opt/venv/bin/activate \
	&& pip install /src

FROM python:3.12-slim-bookworm

COPY --from=src /opt/venv /opt/venv

ENTRYPOINT ["/opt/venv/bin/unpitou-rage"]
