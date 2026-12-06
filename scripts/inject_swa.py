#!/usr/bin/env python3
"""Copy a Qwen3 GGUF and add qwen3.attention.sliding_window (UINT32).

The original Qwen3-0.6B file has no sliding-window key, and llama.cpp
--override-kv only affects keys the loader already reads from metadata.
The tested loader did not enable sliding-window attention after this change.
This optional metadata experiment was not used for the reported results.
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path

import gguf
from gguf.scripts.gguf_new_metadata import copy_with_new_metadata, MetadataDetails, get_field_data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.dst.exists() and not args.force:
        print(f"refusing to overwrite {args.dst} without --force", file=sys.stderr)
        sys.exit(2)
    reader = gguf.GGUFReader(str(args.src), "r")
    arch = get_field_data(reader, gguf.Keys.General.ARCHITECTURE)
    if arch != "qwen3":
        print(f"unexpected arch {arch!r}", file=sys.stderr)
        sys.exit(2)
    key = gguf.Keys.Attention.SLIDING_WINDOW.format(arch=arch)
    writer = gguf.GGUFWriter(str(args.dst), arch=arch, endianess=reader.endianess)
    new_metadata = {
        key: MetadataDetails(gguf.GGUFValueType.UINT32, args.window, f"SWA window {args.window}")
    }
    print(f"writing {args.dst} with {key}={args.window}", flush=True)
    copy_with_new_metadata(reader, writer, new_metadata, [])
    print("done", flush=True)


if __name__ == "__main__":
    main()
