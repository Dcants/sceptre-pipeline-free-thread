# syntax=docker/dockerfile:1

# Free-threaded CPython 3.14t. The official python images ship no free-threaded
# tag (python:3.14-slim is a GIL build, and python:3.14t-slim does not exist),
# so the interpreter comes from uv, which publishes free-threaded builds and
# resolves the cp314t numpy wheels this pipeline needs.
#
# On a GIL build the pipeline is still CORRECT — the suite passes — but the
# parse workers serialize and throughput collapses to roughly one core's worth,
# which is the entire thing this image exists to avoid.
FROM debian:bookworm-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN uv python install 3.14t && uv venv --python 3.14t "$VIRTUAL_ENV"

WORKDIR /app

# Package metadata + source only. Recordings are mounted at run time.
COPY pyproject.toml README.md ./
COPY src/ src/

RUN uv pip install --no-cache .

# Fail the build rather than silently shipping an interpreter that cannot run
# the parse workers in parallel — the whole point of this image.
#
# Importing the package FIRST is the load-bearing part. The build flag alone
# only proves the interpreter is free-threaded; an extension module compiled
# without free-threading support re-enables the GIL at IMPORT time, which no
# check over a bare `import sys` can ever see. numpy arrives transitively via
# sceptre_pipeline.buffer, so this covers both failures in one step.
RUN python -c "import sysconfig, sys; import sceptre_pipeline; \
assert sysconfig.get_config_var('Py_GIL_DISABLED') == 1, 'not a free-threaded build'; \
assert not sys._is_gil_enabled(), 'an imported extension re-enabled the GIL'; \
print('free-threaded OK', sys.version)"

RUN useradd --create-home appuser
USER appuser

# Container args are exactly the CLI's args: `docker run sceptre-pipeline
# --replay /data/recordings/x.pkl` == `python -m sceptre_pipeline --replay ...`
ENTRYPOINT ["python", "-m", "sceptre_pipeline"]

# ---- test target -----------------------------------------------------------
# Build-only stage (never shipped, runs as root): `docker build --target test .`
# fails the build if the suite fails on this machine — the portability check.
FROM runtime AS test
USER root

RUN uv pip install --no-cache pytest

# tests/conftest.py resolves PROJECT_ROOT / "recordings"; one test imports
# receiver/recieve_udp.py — all three trees must sit beside src/ under /app.
COPY tests/ tests/
COPY recordings/ recordings/
COPY receiver/ receiver/

RUN pytest tests/

# Re-export runtime as the default (unqualified) build output
FROM runtime
