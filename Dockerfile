# Supply a locally available reviewed Python base image by immutable sha256 ID.
# This build is offline. Populate wheelhouse/, requirements.lock and vendor/
# according to README.md; the lock file must include hashes for every wheel.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
WORKDIR /opt/ai-trust
ENV PIP_NO_INDEX=1 PYTHONUNBUFFERED=1
COPY wheelhouse/ /opt/wheelhouse/
COPY requirements.lock /opt/ai-trust/requirements.lock
RUN test -x /usr/local/bin/python && /usr/local/bin/python -m pip install --no-index --find-links=/opt/wheelhouse --require-hashes -r /opt/ai-trust/requirements.lock
COPY vendor/autoattack-source/ /opt/autoattack-source/
ARG AUTOATTACK_COMMIT
RUN test -n "$AUTOATTACK_COMMIT" \
    && test "$(git -C /opt/autoattack-source rev-parse HEAD)" = "$AUTOATTACK_COMMIT" \
    && /usr/local/bin/python -m pip install --no-index --no-build-isolation --no-deps "git+file:///opt/autoattack-source@${AUTOATTACK_COMMIT}"
COPY pyproject.toml /opt/ai-trust/pyproject.toml
COPY app/ /opt/ai-trust/app/
RUN /usr/local/bin/python -m pip install --no-index --no-build-isolation --no-deps /opt/ai-trust \
    && /usr/local/bin/python -I -c 'import numpy, PIL, torch, torchvision, safetensors, art, robustbench, autoattack, app.worker'
USER 65532:65532
ENTRYPOINT ["python", "-I", "-m", "app.worker"]
