#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
VENDOR="$ROOT/docker/vendor"

usage() {
    echo "usage: docker/build.sh <27b|flashnext|all> [--pip-index URL] [--tag TAG]" >&2
    exit 2
}

[[ $# -ge 1 ]] || usage
kind=$1
shift
[[ $kind == 27b || $kind == flashnext || $kind == all ]] || usage

pip_index=https://pypi.org/simple
tag=
while [[ $# -gt 0 ]]; do
    case $1 in
        --pip-index|--tag)
            [[ $# -ge 2 ]] || usage
            case $1 in
                --pip-index) pip_index=$2 ;;
                --tag) tag=$2 ;;
            esac
            shift 2
            ;;
        *) usage ;;
    esac
done

if [[ -z $tag ]]; then
    tag=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || true)
    tag=${tag:-dev}
fi

verify_vendor() {
    command -v sha256sum >/dev/null || {
        echo "error: sha256sum is required to verify Flash-Next wheels" >&2
        exit 1
    }
    local missing=0 name hash
    while read -r hash name; do
        [[ -n ${name:-} ]] || continue
        if [[ ! -f $VENDOR/$name ]]; then
            echo "error: missing docker/vendor/$name" >&2
            missing=1
        fi
    done < "$VENDOR/SHA256SUMS"
    if ((missing)); then
        echo "run docker/fetch_vendor.sh or copy the vendor wheel bundle first" >&2
        exit 1
    fi
    (cd "$VENDOR" && sha256sum -c SHA256SUMS) || {
        echo "error: vendor checksum verification failed; rerun docker/fetch_vendor.sh" >&2
        exit 1
    }
}

build_one() {
    local target=$1 image=$2
    local args=(
        docker build
        --file docker/Dockerfile
        --target "$target"
        --tag "$image:$tag"
        --build-arg "PIP_INDEX_URL=$pip_index"
    )
    if [[ $target == qwen38_flash_next ]]; then
        args+=(--build-context vendor=docker/vendor)
    fi
    echo "building $image:$tag"
    (cd "$ROOT" && DOCKER_BUILDKIT=1 "${args[@]}" .)
}

if [[ $kind == flashnext || $kind == all ]]; then
    verify_vendor
fi
if [[ $kind == 27b || $kind == all ]]; then
    build_one qwen38_27b kvc-qwen38-27b
fi
if [[ $kind == flashnext || $kind == all ]]; then
    build_one qwen38_flash_next kvc-qwen38-flashnext
fi
