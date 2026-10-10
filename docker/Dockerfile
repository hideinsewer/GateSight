# syntax=docker/dockerfile:1
# Two images: qwen38_27b (vLLM 0.28.0) and qwen38_flash_next (vLLM at VLLM_COMMIT with the PLE-offload
# patches in docker/patches/). docker/run.sh mounts the repository at /workspace.

ARG CUDA_IMAGE=nvidia/cuda:13.0.2-devel-ubuntu24.04
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG UV_VERSION=0.9.28
ARG VLLM_COMMIT=c5d840ff6a50f544fca8524e8caffda9f63b7728

FROM ${CUDA_IMAGE} AS base
ARG PIP_INDEX_URL
ARG UV_VERSION

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    UV_INDEX_URL=${PIP_INDEX_URL}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev python3-pip \
        git curl ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/* \
    && python3.12 -m pip install --break-system-packages --no-cache-dir "uv==${UV_VERSION}" \
    && uv venv /opt/venv --python /usr/bin/python3.12

ENV CUDA_DEVICE_ORDER=PCI_BUS_ID \
    VLLM_ENABLE_V1_MULTIPROCESSING=0 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH}

WORKDIR /workspace
COPY docker/ docker/
COPY plugin/ plugin/
CMD ["bash"]

FROM base AS qwen38_27b
RUN uv pip install --python /opt/venv/bin/python -r docker/requirements-qwen38_27b.txt \
    && uv pip install --python /opt/venv/bin/python --no-deps -e plugin/qwen38_27b

FROM base AS qwen38_flash_next
ARG VLLM_COMMIT

RUN uv pip install --python /opt/venv/bin/python -r docker/requirements-qwen38_flash_next.txt \
    && git clone --filter=blob:none https://github.com/vllm-project/vllm.git /opt/vllm \
    && git -C /opt/vllm checkout --detach "${VLLM_COMMIT}" \
    && git -C /opt/vllm apply /workspace/docker/patches/vllm-c5d840ff6-ple-offload.patch \
    && git -C /opt/vllm apply /workspace/docker/patches/vllm-c5d840ff6-ple-offload-ptracer.patch

RUN --mount=type=bind,from=vendor,source=.,target=/opt/vendor,readonly \
    cd /opt/vendor \
    && sha256sum -c SHA256SUMS \
    && VLLM_USE_PRECOMPILED=1 \
       VLLM_PRECOMPILED_WHEEL_LOCATION=/opt/vendor/vllm-0.28.1rc1.dev157+gc5d840ff6-cp38-abi3-manylinux_2_28_x86_64.whl \
       uv pip install --python /opt/venv/bin/python --no-deps --no-build-isolation -e /opt/vllm \
    && uv pip install --python /opt/venv/bin/python --no-deps \
        /opt/vendor/flashinfer_python-0.6.18-py3-none-any.whl \
        /opt/vendor/flashinfer_cubin-0.6.18-py3-none-any.whl \
    && uv pip install --python /opt/venv/bin/python --no-deps -e /workspace/plugin/qwen38_flash_next

ENV VLLM_USE_V2_MODEL_RUNNER=1 \
    VLLM_ALLREDUCE_USE_FLASHINFER=0 \
    VLLM_PLE_CPU_OFFLOAD=1 \
    VLLM_PLE_OFFLOAD_READY_TIMEOUT=900
