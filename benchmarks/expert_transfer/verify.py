"""Offline reference for the benchmark's global byte dictionary and fallback."""

import argparse
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from download import HERE, TAGS, retrieve

GROUP = 256
ESCAPE = 127
CHUNK = 1 << 20  # Bound CPU temporaries. All chunks share one dictionary.


def check_codec(data):
    """Verify every packed byte and return the chosen wire size and literal count."""
    hist = np.zeros(256, dtype=np.int64)
    for start in range(0, len(data), CHUNK):
        hist += np.bincount(data[start : start + CHUNK], minlength=256)
    # Stable ties select lower byte values first, as in the CUDA benchmark.
    rank = np.argsort(-hist, kind="stable")[:ESCAPE]
    exceptions = len(data) - int(hist[rank].sum())
    groups = (len(data) + GROUP - 1) // GROUP
    size = 128 + groups * (4 + 224) + exceptions
    if size >= len(data):
        return len(data), exceptions

    # Reconstruct the contiguous wire layout without alignment between groups.
    wire = np.zeros(size, dtype=np.uint8)
    wire[:ESCAPE] = rank
    offsets = wire[128 : 128 + groups * 4].view("<u4")
    codes = wire[128 + groups * 4 : 128 + groups * 228].reshape(groups, 7, 32)
    literals = wire[128 + groups * 228 :]
    lookup = np.full(256, ESCAPE, dtype=np.uint8)
    lookup[rank] = np.arange(ESCAPE, dtype=np.uint8)
    bits = np.arange(7, dtype=np.uint8)[None, :, None]
    cursor = 0
    for start in range(0, len(data), CHUNK):
        chunk = data[start : start + CHUNK]
        n = (len(chunk) + GROUP - 1) // GROUP
        block = slice(start // GROUP, start // GROUP + n)
        index = np.zeros((n, 8, 32), dtype=np.uint8)
        index.ravel()[:len(chunk)] = lookup[chunk]
        codes[block] = index[:, :7] | (((index[:, 7:] >> bits) & 1) << 7)
        escaped = index == ESCAPE
        counts = escaped.sum(axis=(1, 2))
        offsets[block] = cursor + np.cumsum(counts) - counts
        values = chunk[escaped.ravel()[:len(chunk)]]
        literals[cursor : cursor + len(values)] = values
        cursor += len(values)
    if cursor != exceptions:
        raise ValueError("Incorrect number of literals")

    for start in range(0, len(data), CHUNK):
        chunk = data[start : start + CHUNK]
        n = (len(chunk) + GROUP - 1) // GROUP
        block = slice(start // GROUP, start // GROUP + n)
        index = np.empty((n, 8, 32), dtype=np.uint8)
        index[:, :7] = codes[block] & 127
        index[:, 7] = ((codes[block] >> 7) << bits).sum(axis=1)
        restored = wire[:128][index]
        escaped = index == ESCAPE
        # Each warp starts at its own absolute literal offset.
        ordinal = np.cumsum(escaped.reshape(n, GROUP), axis=1, dtype=np.int32)
        positions = offsets[block, None] + ordinal - 1
        restored[escaped] = literals[positions[escaped.reshape(n, GROUP)]]
        if not np.array_equal(restored.ravel()[:len(chunk)], chunk):
            raise ValueError(f"Decoded weight bytes differ at chunk {start}")
    return size, exceptions


def verify(tag, data):
    size, exceptions = check_codec(data)
    packed = size < len(data)
    method = "packed" if packed else "raw fallback"
    scratch = size if packed else 0
    raw = json.loads((HERE / "raw" / f"result_{tag}.json").read_bytes())
    for variant in ("Copy", "PackOrCopy"):
        rows = [
            row for row in raw["benchmarks"]
            if row["run_type"] == "iteration"
            and row["name"].startswith(f"Expert/{variant}/")
        ]
        if len(rows) != (9 if tag in TAGS else 1):
            raise ValueError(f"Missing benchmark repetitions for {tag}")
        candidate = variant == "PackOrCopy"
        for row in rows:
            if (row["h2d_bytes"] != (size if candidate else len(data))
                    or row["device_bytes"] != len(data) + (scratch if candidate else 0)
                    or (candidate and row["label"] != method)):
                raise ValueError(f"Archived counters differ for {tag}/{variant}")
    print(f"{tag}: {method}, raw={len(data)}, wire={size}, scratch={scratch}, "
          f"out-of-dictionary bytes={exceptions}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=HERE, help="Folder containing .bin files")
    parser.add_argument("--controls", action="store_true", help="Check only two tiny built-in cases")
    parser.add_argument("models", nargs="*", help="Choose v4base, v3, v4 (default: all)")
    args = parser.parse_args()
    if set(args.models) - set(TAGS) or (args.controls and args.models):
        parser.error("Choose --controls or specify models from v4base, v3, v4")
    if args.controls:
        verify("byte-w", np.array([128], dtype=np.uint8))
        tail = bytes(4096) + bytes(range(1, 127)) * 16 + bytes(range(127, 256))
        verify("tail-w", np.frombuffer(tail, dtype=np.uint8))
        return
    for tag in args.models or TAGS:
        retrieve(tag, args.input_dir, offline=True)
        verify(tag, np.memmap(args.input_dir / f"{tag}.bin", mode="r", dtype=np.uint8))


if __name__ == "__main__":
    main()
