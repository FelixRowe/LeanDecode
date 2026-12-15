"""Check staged benchmark inputs against the archived file sizes and SHA-256 values."""

import argparse
import hashlib
from pathlib import Path


HERE = Path(__file__).resolve().parent
# Matrix width, number of query heads in this slice, attention head width.
SHAPES = {
    "qwen": (4096, 16, 128),
    "glm": (5120, 12, 128),
    "nem": (8192, 16, 128),
    "ds": (1536, 8, 512),
}


def file_sizes(model):
    width, heads, dim = SHAPES[model]
    sizes = {
        "x.bin": 128 * width * 2,
        "w.bin": 4096 * width * 2,
        "dec.bin": 4 * heads * dim * 2,
        "pre.bin": 2048 * dim * 2,
        "cache.bin": 131072 * dim * 2 * (1 if model == "ds" else 2),
    }
    if model == "ds":
        sizes["w.fp8.bin"] = 4096 * width
        sizes["w.scale.bin"] = 32 * (width // 128)
    return sizes


def manifests():
    for model in SHAPES:
        yield "cross_" + model, file_sizes(model), HERE / (model + "_inputs.sha256")
    extra = {
        name.replace("w.", f"w{layer}."): size
        for name, size in file_sizes("ds").items()
        if name.startswith("w.")
        for layer in (1, 31, 59)
    }
    yield "cross_ds/more", extra, HERE.parent / "cross_ds" / "more" / "inputs.sha256"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_inputs(base, strict):
    checked = 0
    changed = 0
    for directory, sizes, manifest in manifests():
        expected = {}
        for line in manifest.read_text(encoding="ascii").splitlines():
            checksum, name = line.split()
            expected[name] = checksum
        if sizes.keys() != expected.keys():
            raise ValueError(f"Unexpected reference entries in {manifest}")
        for name, size in sizes.items():
            path = base / directory / name
            actual = path.stat().st_size
            if actual != size:
                raise ValueError(f"{path} has {actual} bytes, expected {size}")
            if sha256(path) != expected[name]:
                # CPU BLAS implementations can round projected activations differently.
                if strict or name.startswith("w"):
                    raise ValueError(f"SHA-256 mismatch for {path}")
                print(f"Warning: regenerated activation differs from the archive: {path}")
                changed += 1
            checked += 1
    print(f"Verified {checked} file sizes, {checked - changed} exact SHA-256 matches.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "base", type=Path, help="Directory containing cross_ds, cross_glm, cross_nem and cross_qwen"
    )
    parser.add_argument("--strict", action="store_true", help="Require exact activation hashes too")
    args = parser.parse_args()
    try:
        check_inputs(args.base, args.strict)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
