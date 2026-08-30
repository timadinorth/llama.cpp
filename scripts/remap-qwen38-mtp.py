#!/usr/bin/env python3
"""Rewrite older third-party Qwen3.8 MTP tensor names for this tree."""

import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.join(REPO_ROOT, "gguf-py"))

from gguf import GGUFEndian, GGUFReader, GGUFWriter  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="source MTP GGUF")
    parser.add_argument("dst", help="rewritten MTP GGUF")
    parser.add_argument("--block-id", type=int, default=48, help="MTP block id (default: 48)")
    args = parser.parse_args()

    reader = GGUFReader(args.src)
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    writer = GGUFWriter(args.dst, arch, endianess=GGUFEndian.LITTLE)

    skip = {
        "general.architecture",
        "GGUF.version",
        "GGUF.tensor_count",
        "GGUF.kv_count",
        "split.no",
        "split.count",
        "split.tensors.count",
    }
    for key, field in reader.fields.items():
        if key in skip or not field.types:
            continue
        writer.add_key_value(
            key,
            field.contents(),
            field.types[0],
            sub_type=field.types[-1] if len(field.types) > 1 else None,
        )

    block = args.block_id
    rename = {
        f"blk.{block}.nextn.shared_head_norm.weight":
            f"blk.{block}.nextn.hc_head_norm.weight",
    }
    copy = {
        "output_hc_down.weight": f"blk.{block}.nextn.hc_head_down.weight",
        "output_hc_up.weight": f"blk.{block}.nextn.hc_head_up.weight",
    }

    plan = []
    for tensor in reader.tensors:
        name = str(tensor.name)
        plan.append((rename.get(name, name), tensor))
        if name in copy:
            plan.append((copy[name], tensor))

    for name, tensor in plan:
        array = np.asarray(tensor.data)
        writer.add_tensor_info(
            name, array.shape, array.dtype, array.nbytes, raw_dtype=tensor.tensor_type
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for _, tensor in plan:
        writer.write_tensor_data(np.asarray(tensor.data))
    writer.close()

    print(f"wrote {args.dst}: {len(plan)} tensors (was {len(reader.tensors)})")


if __name__ == "__main__":
    main()
