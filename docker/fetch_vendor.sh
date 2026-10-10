#!/usr/bin/env bash
set -euo pipefail

VENDOR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/vendor" && pwd)

download() {
    local sha=$1 name=$2 url=$3
    if [[ -f $VENDOR/$name ]] \
        && (cd "$VENDOR" && printf '%s  %s\n' "$sha" "$name" | sha256sum -c - >/dev/null 2>&1); then
        echo "already verified: $name"
        return
    fi
    echo "downloading: $name"
    curl --fail --location --retry 3 --retry-delay 2 --continue-at - \
        --output "$VENDOR/$name" "$url"
}

command -v sha256sum >/dev/null || {
    echo "error: sha256sum is required" >&2
    exit 1
}

download \
    206b749616c3236caffea959c21573c9cf2aca4a02cf5b6f84fac00acd41e089 \
    'vllm-0.28.1rc1.dev157+gc5d840ff6-cp38-abi3-manylinux_2_28_x86_64.whl' \
    'https://wheels.vllm.ai/c5d840ff6a50f544fca8524e8caffda9f63b7728/vllm-0.28.1rc1.dev157%2Bgc5d840ff6-cp38-abi3-manylinux_2_28_x86_64.whl'
download \
    d5d26edb48f8def0bf28b2c94415aef7f0754e2cd9e3cb3d6e7081262d068aad \
    'flashinfer_python-0.6.18-py3-none-any.whl' \
    'https://files.pythonhosted.org/packages/31/7d/3dae45fc293cd5f16cefe4dcf59683d964ca8faf2303ed7fff54f4bca490/flashinfer_python-0.6.18-py3-none-any.whl'
download \
    2dd65c0fcfc6bc44c67f148530de5372979c2e3d260e47935730f94156d4d873 \
    'flashinfer_cubin-0.6.18-py3-none-any.whl' \
    'https://github.com/flashinfer-ai/flashinfer/releases/download/v0.6.18/flashinfer_cubin-0.6.18-py3-none-any.whl'

(cd "$VENDOR" && sha256sum -c SHA256SUMS)
echo "vendor wheels ready in $VENDOR"
