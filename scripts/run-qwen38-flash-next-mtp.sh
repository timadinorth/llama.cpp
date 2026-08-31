#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [[ -n "${LLAMA_SERVER_BIN:-}" ]]; then
    server_bin=$LLAMA_SERVER_BIN
elif [[ -x "$repo_root/build-mtp-qsa/bin/llama-server" ]]; then
    server_bin=$repo_root/build-mtp-qsa/bin/llama-server
elif [[ -x "$repo_root/build-mtp-prefix2/bin/llama-server" ]]; then
    server_bin=$repo_root/build-mtp-prefix2/bin/llama-server
else
    server_bin=$repo_root/build/bin/llama-server
fi

model=${QWEN38_MODEL:-/mnt/nvme4tb/models/qwen38-flashnext-live-h120-coldq3/model.gguf}
draft=${QWEN38_DRAFT_MODEL:-/mnt/nvme4tb/models/qwen38-flashnext-mtp-own/mtp-Q4_K_M.gguf}
ctx_size=${QWEN38_CTX_SIZE:-131072}
port=${QWEN38_PORT:-8767}
n_max=${QWEN38_MTP_N_MAX:-3}
acceptance_threshold=${QWEN38_MTP_ACCEPTANCE_THRESHOLD:-0.80}
acceptance_window=${QWEN38_MTP_ACCEPTANCE_WINDOW:-32}
enable_mtp=${QWEN38_ENABLE_MTP:-1}
batch_size=${QWEN38_BATCH_SIZE:-1024}
ubatch_size=${QWEN38_UBATCH_SIZE:-512}

[[ -x "$server_bin" ]] || { echo "missing llama-server: $server_bin" >&2; exit 1; }
[[ -f "$model" ]] || { echo "missing target model: $model" >&2; exit 1; }

args=(
    --model "$model"
    --alias qwen38-flash-next-hotsplit
    --ctx-size "$ctx_size"
    --parallel 1
    --batch-size "$batch_size"
    --ubatch-size "$ubatch_size"
    --cache-type-k q8_0
    --cache-type-v q8_0
    --gpu-layers all
    -ot 'ffn_.*_exps_cold=CPU'
    --split-mode none
    --flash-attn on
    --load-mode none
    --fit off
    --temp 1.0
    --top-k 20
    --top-p 0.95
    --min-p 0
    --presence-penalty 0
    --repeat-penalty 1.0
    --jinja
    --reasoning on
    --reasoning-effort xhigh
    --reasoning-preserve
    --reasoning-format deepseek
    --host 0.0.0.0
    --port "$port"
    --metrics
    --no-slots
    --no-webui
    --log-timestamps
)

if [[ "$enable_mtp" == 1 ]]; then
    [[ -f "$draft" ]] || { echo "missing MTP draft model: $draft" >&2; exit 1; }
    args+=(
        --spec-draft-model "$draft"
        --spec-type draft-mtp
        --spec-draft-n-max "$n_max"
        --spec-draft-acceptance-threshold "$acceptance_threshold"
        --spec-draft-acceptance-window "$acceptance_window"
        --spec-draft-type-k q8_0
        --spec-draft-type-v q8_0
    )

    # The complete recurrent rollback port is faster, but remains opt-in until
    # its state-level identity oracle is closed. The default uses FULL rollback.
    if [[ "${QWEN38_RS_ROLLBACK:-0}" == 1 ]]; then
        export LLAMA_QWEN4EXP_RS_ROLLBACK=1
    fi

    if [[ "${QWEN38_DISABLE_TOPK_REUSE:-0}" == 1 ]]; then
        export LLAMA_MTP_QSA_NO_REUSE=1
    fi
fi

exec "$server_bin" "${args[@]}" "$@"
