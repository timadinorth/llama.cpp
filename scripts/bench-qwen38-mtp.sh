#!/usr/bin/env bash
set -euo pipefail

request=${1:?usage: bench-qwen38-mtp.sh REQUEST.json [OUT_DIR] [REPEATS] [SERVER_URL]}
out_dir=${2:-./mtp-bench-results}
repeats=${3:-4}
server_url=${4:-http://127.0.0.1:8767}

for tool in curl jq sha256sum; do
    command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }
done
[[ -f "$request" ]] || { echo "missing request: $request" >&2; exit 1; }
[[ "$repeats" =~ ^[1-9][0-9]*$ ]] || { echo "REPEATS must be a positive integer" >&2; exit 1; }

mkdir -p "$out_dir"
curl -fsS "$server_url/health" >/dev/null

request_sha=$(sha256sum "$request" | awk '{print $1}')
printf 'request_sha=%s repeats=%s server=%s\n' "$request_sha" "$repeats" "$server_url"

for ((i = 1; i <= repeats; ++i)); do
    response="$out_dir/response-$i.json"
    curl -fsS --max-time 1800 "$server_url/completion" \
        -H 'Content-Type: application/json' \
        --data-binary "@$request" > "$response"

    content_sha=$(jq -r '.content' "$response" | sha256sum | awk '{print $1}')
    jq -r --arg run "$i" --arg sha "$content_sha" \
        '["run=" + $run,
          "tokens=" + (.tokens_predicted|tostring),
          "ms_per_token=" + (.timings.predicted_per_token_ms|tostring),
          "tok_per_s=" + (.timings.predicted_per_second|tostring),
          "content_sha=" + $sha] | join(" ")' "$response"
done
