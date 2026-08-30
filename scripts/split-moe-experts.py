#!/usr/bin/env python3
"""Split the routed experts of a MoE GGUF into a hot and a cold tensor.

Each `*_exps` tensor becomes two tensors:
  <name>_hot   experts [0, H)         followed by n_expert_used zeroed mask slots
  <name>_cold  experts [H, n_expert)  followed by n_expert_used zeroed mask slots
`ffn_gate_inp` rows are permuted the same way, so the router emits the new numbering
directly and no runtime remap of the ids is needed.

The hot set comes from routing traces and is passed as a numpy array of expert ids
per layer. Only the architectures whose graph builds both branches are accepted.

Tensor data is streamed: the output is planned first, so only the tensor being
written and the one being prepared behind it are ever held in memory.
"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))
from gguf import GGUFReader, GGUFWriter, GGUFEndian

# the graph wiring that builds a cold branch exists only for these
SUPPORTED_ARCH = {"qwen35moe", "qwen4exp"}

# rows gathered per numpy call; bounds the temporary to a few MiB
GATHER_CHUNK = 64


def gather(parts, ids, n_pad):
    """Rows `ids` of each array in `parts`, joined along axis 1, then `n_pad` zeroed rows.

    The result is allocated once and filled in place. np.zeros gives lazily faulted
    zero pages, so the mask rows cost nothing until they are written out.
    """
    cols = [p.shape[1] for p in parts]
    out  = np.zeros((len(ids) + n_pad, sum(cols)) + parts[0].shape[2:], dtype=parts[0].dtype)
    off  = 0
    for p, c in zip(parts, cols):
        dst = out[:len(ids), off:off + c]
        for s in range(0, len(ids), GATHER_CHUNK):
            dst[s:s + GATHER_CHUNK] = p[ids[s:s + GATHER_CHUNK]]
        off += c
    return out


def planned_shape(parts, n_rows):
    return (n_rows, sum(p.shape[1] for p in parts)) + parts[0].shape[2:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, nargs="+", help="source gguf, or all shards in order")
    ap.add_argument("--dst", required=True)
    ap.add_argument("--hot-set", required=True, help="npy int array [n_layer, H] of expert ids")
    ap.add_argument("--arch", default=None)
    ap.add_argument("--merge-gate-up", action="store_true",
                    help="emit one gate_up tensor per branch, halving the expert matmul count")
    a = ap.parse_args()

    hot = np.load(a.hot_set)
    n_layer_hot, H = hot.shape
    print("hot set: %d layers x %d experts" % (n_layer_hot, H), flush=True)

    readers = [GGUFReader(p) for p in a.src]
    r = readers[0]
    arch = a.arch or bytes(r.fields["general.architecture"].parts[-1]).decode()
    n_expert = int(r.fields[arch + ".expert_count"].parts[-1][0])
    n_used   = int(r.fields[arch + ".expert_used_count"].parts[-1][0])
    n_cold   = n_expert - H
    if arch not in SUPPORTED_ARCH:
        raise SystemExit("error: %s has no graph support for split experts; supported: %s"
                         % (arch, ", ".join(sorted(SUPPORTED_ARCH))))
    if not 0 < H < n_expert:
        raise SystemExit("error: the hot set holds %d experts per layer, which must be in 1..%d; "
                         "a cold branch with no experts of its own cannot be built" % (H, n_expert - 1))
    if hot.dtype.kind not in "iu":
        raise SystemExit("error: the hot set must hold integer expert ids, got %s" % hot.dtype)
    if hot.min() < 0 or hot.max() >= n_expert:
        raise SystemExit("error: the hot set holds ids outside 0..%d (min %d, max %d)"
                         % (n_expert - 1, hot.min(), hot.max()))
    for il in range(n_layer_hot):
        if len(set(hot[il].tolist())) != H:
            raise SystemExit("error: the hot set for layer %d repeats an expert id" % il)
    print("arch=%s n_expert=%d n_used=%d H=%d n_cold=%d" % (arch, n_expert, n_used, H, n_cold), flush=True)

    w = GGUFWriter(a.dst, arch, endianess=GGUFEndian.LITTLE)

    # GGUF.* are synthetic reader fields and the writer emits them itself;
    # copying them would produce duplicate keys in the output
    skip = {"general.architecture", "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count",
            "split.no", "split.count", "split.tensors.count"}
    for key, field in r.fields.items():
        if key in skip or not field.types:
            continue
        w.add_key_value(key, field.contents(), field.types[0], sub_type=field.types[-1] if len(field.types) > 1 else None)
    w.add_uint32(arch + ".expert_hot_count", H)

    def layer_of(name):
        parts = name.split(".")
        return int(parts[1]) if len(parts) > 2 and parts[0] == "blk" else None

    all_tensors = [t for rd in readers for t in rd.tensors]
    by_name = {str(t.name): t for t in all_tensors}
    print("tensors: %d across %d file(s)" % (len(all_tensors), len(readers)), flush=True)

    # expert_hot_count applies to every layer, so a partially split model cannot be loaded
    expert_layers = sorted({layer_of(str(t.name)) for t in all_tensors
                            if str(t.name).endswith("_exps.weight") and layer_of(str(t.name)) is not None})
    uncovered = [l for l in expert_layers if l >= n_layer_hot]
    if uncovered:
        raise SystemExit("error: the hot set covers %d layers but the model has routed experts in "
                         "layers %s as well; every such layer must be covered" % (n_layer_hot, uncovered))

    # decide mergeability before dropping anything: an up tensor may only be skipped
    # if its gate counterpart really merges, otherwise it would be lost from the output
    merged_up = set()
    if a.merge_gate_up:
        for t in all_tensors:
            name = str(t.name)
            if not name.endswith("ffn_gate_exps.weight"):
                continue
            up = by_name.get(name.replace("ffn_gate_exps", "ffn_up_exps"))
            if up is not None and up.tensor_type == t.tensor_type:
                merged_up.add(str(up.name))
            else:
                why = "no matching up tensor" if up is None else "gate/up quantization differs"
                print("  note: %s stays unmerged (%s)" % (name, why), flush=True)

    # pass 1: plan the output. Every entry carries the metadata the header needs and a
    # thunk that produces the data later, so nothing large is allocated yet.
    plan = []  # (name, make)

    def emit(name, shape, dtype, nbytes, raw_dtype, make):
        w.add_tensor_info(name, shape, dtype, nbytes, raw_dtype=raw_dtype)
        plan.append((name, make))

    def emit_array(name, arr, raw_dtype):
        emit(name, arr.shape, arr.dtype, arr.nbytes, raw_dtype, lambda arr=arr: arr)

    def emit_gathered(name, parts, ids, raw_dtype):
        shape  = planned_shape(parts, len(ids) + n_used)
        nbytes = int(np.prod(shape)) * parts[0].dtype.itemsize
        emit(name, shape, parts[0].dtype, nbytes, raw_dtype,
             lambda parts=parts, ids=ids: gather(parts, ids, n_used))

    for t in all_tensors:
        name = str(t.name)

        if name in merged_up:
            continue  # folded into the gate_up tensor below
        il  = layer_of(name)
        raw = np.asarray(t.data)

        merge = name.endswith("ffn_gate_exps.weight") and \
                name.replace("ffn_gate_exps", "ffn_up_exps") in merged_up

        if name.endswith("_exps.weight") and il is not None and il < n_layer_hot:
            order = hot[il]
            assert len(set(order.tolist())) == H, "hot set for layer %d has duplicates" % il
            cold_ids = np.array(sorted(set(range(n_expert)) - set(order.tolist())), dtype=np.int64)
            assert len(cold_ids) == n_cold

            # raw is the byte layout with the expert as the outermost axis
            assert raw.shape[0] == n_expert, (name, raw.shape)
            base  = name[:-len(".weight")]
            parts = [raw]
            if merge:
                # gate rows first, then up rows, matching the merged layout the graph expects
                parts.append(np.asarray(by_name[name.replace("ffn_gate_exps", "ffn_up_exps")].data))
                base = base.replace("ffn_gate_exps", "ffn_gate_up_exps")

            emit_gathered(base + "_hot.weight",  parts, order,    t.tensor_type)
            emit_gathered(base + "_cold.weight", parts, cold_ids, t.tensor_type)
            print("  %-32s -> %s hot[%d] cold[%d]" % (name, base.split(".")[-1], H + n_used, n_cold + n_used), flush=True)
            continue

        if name.endswith("ffn_gate_inp.weight") and il is not None and il < n_layer_hot:
            order = hot[il]
            cold_ids = np.array(sorted(set(range(n_expert)) - set(order.tolist())), dtype=np.int64)
            perm = np.concatenate([order, cold_ids])
            assert raw.shape[0] == n_expert, (name, raw.shape)
            emit(name, raw.shape, raw.dtype, raw.nbytes, t.tensor_type,
                 lambda raw=raw, perm=perm: raw[perm])
            continue

        emit_array(name, raw, t.tensor_type)

    total = sum(ti.nbytes for shard in w.tensors for ti in shard.values())
    print("planned %d tensors, %.2f GiB of data" % (len(plan), total / 1024**3), flush=True)

    # pass 2: stream. One tensor is prepared in the background while the previous
    # one is written, so the gather and the disk write overlap.
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()

    t0, done = time.time(), 0
    with ThreadPoolExecutor(max_workers=2) as ex:
        pending = [ex.submit(plan[i][1]) for i in range(min(2, len(plan)))]
        for i in range(len(plan)):
            arr = pending[i].result()
            w.write_tensor_data(arr)
            done += arr.nbytes
            del arr
            pending[i] = None
            if i + 2 < len(plan):
                pending.append(ex.submit(plan[i + 2][1]))
            dt = time.time() - t0
            print("\r  %5.1f%%  %6.2f/%.2f GiB  %5.0f MiB/s  %4.0fs elapsed"
                  % (100.0 * done / total, done / 1024**3, total / 1024**3,
                     done / 1024**2 / max(dt, 1e-9), dt), end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    w.close()
    print("written", a.dst, "%.2f GiB in %.0fs" % (os.path.getsize(a.dst)/1024**3, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
