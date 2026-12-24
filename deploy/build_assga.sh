#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
cmake -S "${PROJECT_DIR}/deploy/cpp" -B "${PROJECT_DIR}/deploy/build" -DPython3_EXECUTABLE="${PYTHON_BIN}" -DCMAKE_BUILD_TYPE=Release
cmake --build "${PROJECT_DIR}/deploy/build" --config Release -j
