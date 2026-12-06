# syntax=docker/dockerfile:1
# Single stage on a pinned slim base. uv is bind-mounted for the install only (never shipped),
# so there is no build toolchain in the image and no 450 MB venv copy between stages.
FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2

# libgomp1 is required by the LightGBM wheel (OpenMP). Not version-pinned on purpose: Debian
# drops superseded package versions from its mirrors, so an exact pin would eventually break the build.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 bondcal

ENV UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never UV_PYTHON=/usr/local/bin/python3.12
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Locked third-party deps first (cached layer); bundled test suites stripped (~60 MB, never imported).
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.18@sha256:3adc3706091ce7c2fe595e669628caedd6d951551b92b258b7e7dbe06d9440bc,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project \
    && find /app/.venv -depth -type d -name tests -path "*/site-packages/*" -exec rm -rf {} +
COPY src ./src
RUN --mount=from=ghcr.io/astral-sh/uv:0.12.18@sha256:3adc3706091ce7c2fe595e669628caedd6d951551b92b258b7e7dbe06d9440bc,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable
COPY configs ./configs
RUN mkdir -p reports artifacts data && chmod 0777 reports artifacts data

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/mpl \
    BONDCAL_DB_PATH=/app/data/bondcal.db
USER bondcal
EXPOSE 8000
CMD ["bondcal", "run-all", "--profile", "sample"]
