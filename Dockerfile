FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EMOSENSE_MODEL_PATH=/app/models/emotion_model.h5 \
    HOME=/home/emosense \
    KERAS_HOME=/home/emosense/.keras \
    TMPDIR=/tmp

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 passwd \
    && useradd --system --uid 10001 --create-home --home-dir /home/emosense \
        --shell /usr/sbin/nologin emosense \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements-cloudrun.lock /tmp/requirements-cloudrun.lock
RUN python -m pip install --no-cache-dir --require-hashes \
    -r /tmp/requirements-cloudrun.lock

COPY --chown=emosense:emosense backend/__init__.py /app/backend/__init__.py
COPY --chown=emosense:emosense backend/app /app/backend/app
COPY --chown=emosense:emosense emotion_model.py /app/emotion_model.py
COPY --chown=emosense:emosense models/emotion_model.h5 /app/models/emotion_model.h5

USER emosense

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn backend.app.main:app --host 0.0.0.0 --port \"${PORT:-8080}\""]
