#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

uv_bin_dir="${XDG_BIN_HOME:-$HOME/.local/bin}"
export PATH="$PATH:$uv_bin_dir"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$uv_bin_dir" sh
fi

if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.12 .venv
fi
uv pip install --python .venv/bin/python --torch-backend "${UV_TORCH_BACKEND:-auto}" -r requirements.txt
.venv/bin/python -c 'import torch; print("PyTorch", torch.__version__, "CUDA available:", torch.cuda.is_available())'
