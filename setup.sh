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
uv pip install --python .venv/bin/python --torch-backend "${UV_TORCH_BACKEND:-cu126}" \
  -r requirements.txt -c results/lora/provenance/constraints.txt
.venv/bin/python -c 'import torch, peft; device="cuda" if torch.cuda.is_available() else "cpu"; x=torch.ones((2,2),device=device); print("PyTorch", torch.__version__, "CUDA available:", torch.cuda.is_available(), "compute:", (x@x)[0,0].item())'
