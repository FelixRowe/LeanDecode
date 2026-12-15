"""Fetch pinned gate weights and scales without loading a model."""

import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import inputs  # Shared bounded range reader and SHA-256 checks.

TAGS = ("v4base", "v3", "v4")


def records(tag):
    manifest = json.loads((HERE / f"{tag}.json").read_bytes())
    hashes = inputs.hashes(HERE / "inputs.sha256")
    name = manifest["repo"]
    revision = manifest["revision"]
    if not (re.fullmatch(r"deepseek-ai/DeepSeek-[A-Za-z0-9-]+", name)
            and re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError("Invalid model or revision")
    base = f"https://huggingface.co/{name}/resolve/{revision}/"
    if manifest["source"] != base:
        raise ValueError("Unexpected model source")
    for filename in (f"{tag}.bin", f"{tag}.scale.bin"):
        record = manifest["files"][filename]
        offset = record["tensor_start"]
        first, last = record["source_tensor"]["data_offsets"]
        if not (
            re.fullmatch(r"model-[0-9]+-of-[0-9]+\.safetensors", record["shard"])
            and 0 < record["bytes"] <= 24 * 1024**2
            and last - first == record["bytes"]
            and offset >= first >= 0
            and record["sha256"] == hashes[filename]
        ):
            raise ValueError(f"Inconsistent manifest entry for {filename}")
        yield filename, base + record["shard"], dict(record, offset=offset)


def retrieve(tag, directory=HERE, *, offline=False, plan=False):
    for name, url, entry in records(tag):
        if plan:
            print(f"{name}: {entry['bytes']:,} bytes from {entry['tensor']}")
        else:
            inputs.fetch(directory / name, url, entry, offline)
            print(f"Verified {name} ({entry['bytes']:,} bytes)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="Choose v4base, v3, v4 (default: all)")
    parser.add_argument("--plan", action="store_true", help="Show transfer sizes without fetching")
    args = parser.parse_args()
    if set(args.models) - set(TAGS):
        parser.error("Expected model names from v4base, v3, v4")
    for tag in args.models or TAGS:
        retrieve(tag, plan=args.plan)


if __name__ == "__main__":
    main()
