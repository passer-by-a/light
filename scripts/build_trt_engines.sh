#!/usr/bin/env bash
# Build FP16 TensorRT engines for the three v1 members on the target T4 (sm_75).
# Usage: bash build_trt_engines.sh <onnx_dir> <engine_dir>
set -euo pipefail

ONNX_DIR="${1:-onnx_v1}"
ENGINE_DIR="${2:-trt_engines}"
mkdir -p "${ENGINE_DIR}"

if ! command -v trtexec >/dev/null 2>&1; then
  echo "trtexec not found in PATH" >&2
  exit 1
fi

for name in d169_320_gs effv2m_320_gs cnx_s7_320_gs; do
  onnx="${ONNX_DIR}/${name}.onnx"
  engine="${ENGINE_DIR}/${name}.engine"
  if [[ ! -f "${onnx}" ]]; then
    echo "missing ${onnx}" >&2
    exit 1
  fi
  echo "[build] ${name}"
  trtexec \
    --onnx="${onnx}" \
    --fp16 \
    --minShapes=images:1x3x320x320 \
    --optShapes=images:2x3x320x320 \
    --maxShapes=images:8x3x320x320 \
    --saveEngine="${engine}" \
    --workspace=4096
  ls -lh "${engine}"
done

echo "[done] engines in ${ENGINE_DIR}"
