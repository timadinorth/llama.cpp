# Qwen3.8-Flash-Next QSA-MTP

This branch implements the released Qwen3.8-Flash-Next MTP architecture:

- one trained MTP layer reused recursively for multi-step drafting;
- QSA attention in the MTP layer instead of the earlier dense approximation;
- device-resident QSA top-k capture on the first draft step and reuse on later steps;
- synchronized attention and indexer KV caches for the draft context;
- expert-granular hot/cold target-model residency.

The recommended depth is three drafted tokens. It measured about +28% throughput on the
saved code-context request and about -6% on a prose/reasoning request; acceptance, not a
single global depth, decides whether MTP pays.

The server integration defers draft-context catch-up until target acceptance is known and
rebuilds only the committed prefix. The Qwen launcher also enables a request-local no-harm
controller: after 32 verification steps it disables further drafting when pooled target
acceptance is below 0.80. The draft context continues to follow ordinary target batches,
so disabling MTP does not invalidate subsequent decode state.

On an isolated port at 16K context with the H120 cold-Q3 target and fixed 200-token
requests, the accepted-prefix path measured 41.08 tok/s on the saved code prompt versus
40.10 tok/s for eager full catch-up and 35.57 tok/s without MTP. It evaluated 594 of the
690 MTP catch-up rows the eager path would have evaluated. On the saved prose prompt,
fixed MTP measured 26.12 tok/s versus a 31.81 tok/s no-MTP median; the request-local
fallback recovered a 31.49 tok/s median while preserving MTP on the code prompt. These
are workload-specific measurements, not a universal acceptance threshold guarantee.

MoE profiling with a speculative sidecar is target-only: the profiler is configured on
`ctx_tgt`, records `target_decode` and `target_verify` separately, and deliberately does
not attach to the draft context. A two-request code/prose diagnostic found only 54.31%
H120 coverage in `target_verify` versus an in-sample oracle H120 of 82.44%; refit on a
representative MTP workload is therefore still required before replacing the deployed
hot set.

A broader 16-request diagnostic (four source files by count/explain/review/refactor)
measured 60.79% coverage for the deployed H120, a 77.99% in-sample oracle, and 70.56%
mean leave-one-task-out coverage for a refitted H120. That refit was materialized as a
separate canary with byte-identical tensor layout and the same cold-Q3 type map, but was
not adopted: moving experts between the higher-precision hot tier and lower-precision
cold tier changed the continuation and reduced MTP acceptance from 0.885 to 0.646 on
the saved code request, and from 0.792 to 0.521 on prose. The adaptive fallback behaved
correctly, but throughput was lower. A residency refit must therefore be validated
end-to-end and cannot be selected from routing coverage alone while precision and
residency are coupled by the two-branch tensor layout.

## Build

```bash
cmake -S . -B build-mtp-qsa -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-mtp-qsa -j --target llama-server llama-quantize
```

## Produce the MTP sidecar

The HF directory may contain only the shards referenced by `mtp.*`, embeddings and LM
head, but its `model.safetensors.index.json` must agree with the files present.

```bash
PYTHON_BIN=/path/to/python-with-torch \
LLAMA_QUANTIZE_BIN=$PWD/build-mtp-qsa/bin/llama-quantize \
scripts/convert-qwen38-mtp.sh /path/to/Qwen3.8-Flash-Next /path/to/output Q4_K_M
```

For an older third-party sidecar using unindexed `output_hc_*` names:

```bash
scripts/remap-qwen38-mtp.py old.gguf rewritten.gguf --block-id 48
```

## Run

The launcher defaults to the validated memory budget used on `gold`: H120 cold-Q3,
131072 context, batch 1024, ubatch 512, Q8 target/draft KV, MTP depth 3 and port 8767.
The old ubatch 1024 configuration fails while allocating the draft compute buffer at
128K; reducing ubatch affects prefill throughput but preserves the decode configuration.

```bash
LLAMA_SERVER_BIN=$PWD/build-mtp-qsa/bin/llama-server \
scripts/run-qwen38-flash-next-mtp.sh
```

Override the profile with `QWEN38_MODEL`, `QWEN38_DRAFT_MODEL`, `QWEN38_CTX_SIZE`,
`QWEN38_PORT`, `QWEN38_MTP_N_MAX`, `QWEN38_BATCH_SIZE`, and
`QWEN38_UBATCH_SIZE`. Set `QWEN38_ENABLE_MTP=0` for the same-binary baseline.
`QWEN38_MTP_ACCEPTANCE_THRESHOLD` and `QWEN38_MTP_ACCEPTANCE_WINDOW` control the
request-local fallback; set the threshold to zero to disable it.

QSA top-k reuse is on by default. `QWEN38_DISABLE_TOPK_REUSE=1` is its A/B switch.

The recurrent rollback implementation is deliberately off by default. It is materially
faster, but its speculative output diverges from the FULL rollback path and still needs a
state-level identity oracle. `QWEN38_RS_ROLLBACK=1` opts into it explicitly.

## Reproducible measurement

Requests must set temperature, seed, output length and `cache_prompt` explicitly. Full
responses are retained so differing continuations and expert-routing effects are visible.

```bash
scripts/bench-qwen38-mtp.sh request.json results/mtp 4
```

Run the launcher again with `QWEN38_ENABLE_MTP=0` and store that series in a separate
directory. Discard first-run graph warmup and do not compare runs taken under unrelated
CPU, GPU or disk load.
