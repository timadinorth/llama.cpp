#!/usr/bin/env bash
set -euo pipefail

hf_dir=${1:?usage: convert-qwen38-mtp.sh HF_MODEL_DIR OUTPUT_DIR [QTYPE]}
out_dir=${2:?usage: convert-qwen38-mtp.sh HF_MODEL_DIR OUTPUT_DIR [QTYPE]}
qtype=${3:-Q4_K_M}

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python_bin=${PYTHON_BIN:-python3}
quantize_bin=${LLAMA_QUANTIZE_BIN:-$repo_root/build/bin/llama-quantize}

[[ -d "$hf_dir" ]] || { echo "missing Hugging Face model directory: $hf_dir" >&2; exit 1; }
[[ -x "$quantize_bin" ]] || { echo "missing llama-quantize: $quantize_bin" >&2; exit 1; }
command -v "$python_bin" >/dev/null || { echo "missing Python interpreter: $python_bin" >&2; exit 1; }

mkdir -p "$out_dir"
bf16="$out_dir/mtp-BF16.gguf"
quantized="$out_dir/mtp-${qtype}.gguf"

"$python_bin" "$repo_root/convert_hf_to_gguf.py" "$hf_dir" \
    --mtp --outtype bf16 --outfile "$bf16"
"$quantize_bin" "$bf16" "$quantized" "$qtype"

printf 'wrote %s\n' "$quantized"
