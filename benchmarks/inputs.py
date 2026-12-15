"""Fetch pinned tensor ranges and prepare benchmark inputs on a single CPU thread."""

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHUNK = 4 * 1024**2
# Scripts are executed as separate processes to recover their temporary memory.
GENERATORS = {
    "qwen": ("prepare.py", "prefill.py"),
    "glm": ("generate.py", "pre.py"),
    "nem": ("prepare.py",),
    "ds": ("generate.py", "verify.py", "decode_more.py"),
}
BYTES_PER_VALUE = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def read_range(url, start, size):
    """Refuse full shards, misaligned responses and short reads."""
    import requests

    end = start + size - 1
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    for attempt in range(3):
        try:
            # Distinguish ranges on caches that key responses by URL alone.
            with requests.get(
                url,
                params={"slice": f"{start}-{end}-{attempt}"},
                stream=True,
                headers=headers,
                timeout=(12, 60),
            ) as response:
                content_range = response.headers.get("Content-Range", "")
                if response.status_code != 206 or not re.fullmatch(
                    rf"bytes {start}-{end}/[0-9]+", content_range
                ):
                    raise ValueError(
                        f"Expected HTTP 206 for {start}-{end}, got "
                        f"{response.status_code} {content_range!r}"
                    )
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise ValueError("Unexpected Content-Encoding")
                data = response.raw.read(size + 1)
                if len(data) != size:
                    raise ValueError(f"Expected {size} bytes, received {len(data)}")
                return data
        except (requests.RequestException, OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def sources(directory):
    """Yield local path, pinned URL and tensor record for one source manifest."""
    spec = json.loads((directory / "source.json").read_bytes())
    root = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/"
    if not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
        raise ValueError("Expected a full revision hash")
    for name, record in spec["tensors"].items():
        size = record["bytes"]
        if not (
            re.fullmatch(r"[a-z0-9_.]+\.bin", name)
            and re.fullmatch(r"model-[0-9]+-of-[0-9]+\.safetensors", record["shard"])
            and 0 < size <= 64 * 1024**2
            and size == math.prod(record["shape"]) * BYTES_PER_VALUE[record["dtype"]]
            and record["offset"] >= 0
        ):
            raise ValueError(f"Unexpected manifest entry for {name}")
        yield directory / name, root + record["shard"], record


def fetch(path, url, record, offline):
    if path.exists():
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(
                f"{path} failed the pinned source check. Move the stale file and retry."
            )
        return
    if offline:
        raise FileNotFoundError(path)
    tmp = path.with_suffix(".partial")
    print(f"Fetching {path.relative_to(ROOT)} ({record['bytes']:,} bytes)", flush=True)
    with tmp.open("wb") as f:
        for i in range(0, record["bytes"], CHUNK):
            n = min(CHUNK, record["bytes"] - i)
            f.write(read_range(url, record["offset"] + i, n))
    if sha256(tmp) != record["sha256"]:
        raise ValueError(f"Downloaded slice failed SHA-256 check for {path}")
    tmp.replace(path)


def hashes(path):
    return {
        name: digest
        for digest, name in (line.split() for line in path.read_text().splitlines() if line)
    }


def verify(model, directory, strict, read_only):
    reference = hashes(ROOT / "cross_gpu" / f"{model}_inputs.sha256")
    current = {f: sha256(directory / f) for f in reference}
    manifest = directory / "inputs.sha256"
    if read_only:
        local = hashes(manifest)
        if any(local.get(f) != digest for f, digest in current.items()):
            raise ValueError(f"{model} differs from its locally generated hashes")
    else:
        manifest.write_bytes("".join(f"{v}  {k}\n" for k, v in current.items()).encode("ascii"))
    if model == "ds":
        extra = directory / "more"
        for name, digest in hashes(extra / "inputs.sha256").items():
            if sha256(extra / name) != digest:
                raise ValueError(f"Extra DeepSeek layer mismatch in {name}")
    # Matrix inputs and synthetic activations can depend on BLAS and CPU features.
    for name, value in current.items():
        if value != reference[name]:
            if strict or name.startswith("w."):
                raise ValueError(f"Published input hash mismatch for {model}/{name}")
            print(
                f"Warning: {model}/{name} differs from the published run. Check your BLAS and NumPy versions."
            )
    print(f"{model} source and local input hashes verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", nargs="*", metavar="MODEL", help="Any of qwen glm nem ds (default: all four)"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--plan", action="store_true", help="Only report pinned source sizes")
    modes.add_argument(
        "--fetch-only", action="store_true", help="Only acquire and verify source slices"
    )
    modes.add_argument(
        "--offline", action="store_true", help="Generate from existing local slices"
    )
    modes.add_argument(
        "--verify",
        action="store_true",
        help="Check existing sources and inputs offline, read-only",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require the published hashes for synthetic inputs too",
    )
    args = parser.parse_args()
    if set(args.models) - set(GENERATORS):
        parser.error("Expected model names from qwen glm nem ds")
    if not __debug__ or sys.byteorder != "little":
        parser.error("Use little-endian Python with assertions enabled")
    env = os.environ.copy()
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = "1"
    for model in args.models or GENERATORS:
        folder = ROOT / f"cross_{model}"
        items = list(sources(folder))
        if model == "ds":
            items.extend(sources(folder / "more"))
        size = sum(rec["bytes"] for _, _, rec in items)
        print(f"{model}: {len(items)} slices, {size:,} source bytes", flush=True)
        if args.plan:
            continue
        for path, url, record in items:
            fetch(path, url, record, args.offline or args.verify)
        if args.fetch_only:
            continue
        if not args.verify:
            for script in GENERATORS[model]:
                subprocess.run([sys.executable, "-B", script], cwd=folder, env=env, check=True)
        verify(model, folder, args.strict, args.verify)


if __name__ == "__main__":
    main()
