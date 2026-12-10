# The monitor as a container: same pinned dependencies as CI, data and models on a volume.
#   docker build -t chokepoint-monitor .
#   docker run --rm -v "$PWD/data:/app/data" chokepoint-monitor daily
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true

COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock
COPY pyproject.toml README.md LICENSE chokepoints.toml ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

VOLUME ["/app/data"]
ENTRYPOINT ["chokepoints"]
CMD ["daily"]
