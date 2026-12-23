# Data container: the operation container (khai.core.cv.container) for the model-free data ops.
# A Job that needs a model pack fails here with model_not_in_image; those run in the PyTorch container.
ARG BASE=python:3.12-slim-bookworm
FROM ${BASE}

ARG KHAI_DATA_VERSION=0.1.0.dev0
ARG KHAI_CORE_VERSION=0.1.0.dev3
ARG KHAI_CONTAINER_CONTRACT
ARG KHAI_CV_CONTRACT
LABEL ai.nvidia.khai.container-contract="${KHAI_CONTAINER_CONTRACT}" \
      ai.nvidia.khai.domain="cv" \
      ai.nvidia.khai.stack="data" \
      ai.nvidia.khai.entrypoint="khai-op" \
      ai.nvidia.khai.domain.version="${KHAI_DATA_VERSION}" \
      ai.nvidia.khai.core.version="${KHAI_CORE_VERSION}" \
      ai.nvidia.khai.cv.contract="${KHAI_CV_CONTRACT}"

WORKDIR /opt/khai
COPY dist/*.whl /wheels/
RUN pip install --no-cache-dir --find-links /wheels "khai-data-services[ops]"

# KHAI_STACK: the stacks whose operations this image runs; KHAI_DECLARES: the stack whose gear
# declarations (step types, components, workflows) its describe document carries: its own repo's.
ENV KHAI_STACK=data \
    KHAI_DECLARES=data

ARG KHAI_UID=1000
RUN (id -u ${KHAI_UID} >/dev/null 2>&1 || useradd --create-home --uid ${KHAI_UID} khai) \
 && mkdir -p /khai/jobs /khai/data /khai/models /khai/cache /khai/sealed \
 && chown -R ${KHAI_UID} /khai
USER ${KHAI_UID}

ENTRYPOINT ["khai-op"]
CMD ["idle"]
