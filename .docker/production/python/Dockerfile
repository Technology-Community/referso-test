# Stage: Base image
FROM python:3.12.2-slim AS base

ENV PYTHONUNBUFFERED=1 \
    POETRY_VERSION=2.1.1 \
    POETRY_HOME="/opt/poetry" \
    POETRY_VIRTUALENVS_CREATE=false \
    PATH="/opt/poetry/bin:$PATH"

ENV TZ=UTC
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

RUN apt-get update && apt-get install -y \
    curl \
    gcc \
    libpq-dev \
    build-essential \
    python3-dev \
    gfortran \
    libopenblas-dev \
    liblapack-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSL https://install.python-poetry.org | python3 -

# Stage: Final lightweight production image
FROM base AS production

WORKDIR /app
ENV DEBUG=False
COPY pyproject.toml poetry.lock ./
RUN poetry install --no-root --only main

COPY ./app /app
COPY ./scripts /scripts

# Make scripts executable
RUN chmod +x /scripts/*.sh

EXPOSE 8000

CMD ["/scripts/startup-production.sh"]
