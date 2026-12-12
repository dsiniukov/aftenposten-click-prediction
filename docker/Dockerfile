# Reproducible CPU environment for protocol-v1 (Python 3.13, linux/arm64 lock).
# The image holds only the interpreter, git and the hash-locked dependencies. Code is mounted read-only at /work at
# run time (so the run manifest records the commit and whether the tree is clean); private data is mounted read-only
# at /data; outputs go to /out. Nothing private is ever copied into the image.
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONHASHSEED=0 \
    TZ=UTC

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock /opt/apc/requirements.lock
# --require-hashes: every wheel must match the lock; torch comes from the CPU-only index named in the lock.
RUN pip install --require-hashes --no-deps --only-binary=:all: \
        --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /opt/apc/requirements.lock \
    && sha256sum /opt/apc/requirements.lock > /opt/apc/requirements.lock.sha256

# the mounted checkout belongs to the host user; let git read it to record the commit in run manifests
RUN git config --system --add safe.directory /work \
    && useradd --create-home --uid 1000 apc

ENV PYTHONPATH=/work/src \
    APC_IN_CONTAINER=1 \
    APC_OUTPUT_DIR=/out \
    PYTEST_ADDOPTS="-p no:cacheprovider"
WORKDIR /work
USER apc
ENTRYPOINT ["python", "-m", "apc"]
CMD ["--help"]
