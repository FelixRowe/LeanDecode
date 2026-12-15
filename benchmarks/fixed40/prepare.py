"""Build a source-only replay from a local Strata checkout. Does not edit that checkout."""

from pathlib import Path
import argparse
import hashlib
import shutil
import subprocess
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", type=Path)
parser.add_argument("--windows", action="store_true", help="copy a source tree for MSVC/CMake")
opts = parser.parse_args()
repo = opts.repo.resolve()
revision = "53f58154dc32c889d34be7ccd2a0985fc4fa97c7"
if (
    subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    != revision
):
    raise SystemExit("Use a clean checkout of " + revision)

build = Path("build")
build.mkdir(exist_ok=True)
expert = Path("engine/src/kernels/cpu/expert.cpp")
cmake = Path("engine/cmake/backends/cpu.cmake")
sources = [
    ("v0", None, "9948157481d4ffac459bb56f82806b770539d2dfc50e059bc34b3b4e772282e1"),
    (
        "v1",
        "strata-q2-fixed40.patch",
        "8bdbb4ae1736d05c3ce3d7bd20fa7a8ce029379bfdaa771dae6b6a4e692f3543",
    ),
    ("v2", "inner.patch", "773c8fbc6ebd4fb1e0c993b8cc2c9a84cec87070bf5b49f9ee7b10e5ffe909a1"),
    (
        "guarded",
        "strata-q2-fixed40-v2.patch",
        "02f2f97671bb4a590eacdc78367f823558a04546889e650b016318d990545ce7",
    ),
]
with tempfile.TemporaryDirectory(dir=build) as td:
    root = Path(td)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    for name, patch, digest in sources:
        for rel in (expert, cmake):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_bytes(
                subprocess.check_output(
                    ["git", "-C", str(repo), "show", revision + ":" + rel.as_posix()]
                ).replace(b"\r\n", b"\n")
            )
        if patch:
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "apply", str(Path(patch).resolve())],
                cwd=root,
                check=True,
            )
        payload = (root / expert).read_text("utf-8").encode()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise RuntimeError("Unexpected source hash for " + name)
        (build / (name + ".cpp")).write_bytes(payload)
        print(name, digest)
    if opts.windows:
        dst = build / "msrc"
        shutil.copytree(
            repo / "engine", dst / "engine", ignore=shutil.ignore_patterns("build", ".git")
        )
        for rel in (expert, cmake):
            shutil.copyfile(root / rel, dst / rel)
