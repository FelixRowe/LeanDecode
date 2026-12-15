"""Fetch only the 8 expert slices used for the Strata microbenchmark; interleave, then verify.

Python 3.9+, numpy and requests. No full checkpoint required. The byte offsets were
read from the GGUF metadata using Strata's terminal/tools/gguf_reader.py. They are
valid only for the pinned revision, first GGUF shard, layer 0, experts 0 through 7.
"""

import hashlib
import pathlib
import sys
import numpy as np
import requests

URL = (
    "https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/"
    "resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/Q2_0/"
    "Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf"
)
SHA256 = "350e47e7ea03e0c0f6d31b233618b68e72f3099b110632966fca5b3539423495"
COUNT = 8


def read_range(start, rows):
    n = COUNT * 460800
    span = f"{start}-{start + n - 1}"
    headers = {"Range": f"bytes={span}", "Accept-Encoding": "identity"}
    with requests.get(URL, headers=headers, stream=True, timeout=(8, 30)) as r:
        if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {span}/37623740192":
            raise RuntimeError("Expected a byte-range response from the pinned first GGUF shard.")
        data = r.raw.read(n)
    if len(data) != n:
        raise RuntimeError("Incomplete range")
    return np.frombuffer(data, dtype=np.uint8).reshape(COUNT, rows, -1, 18)


def pack(gate, up, down):
    gu = np.stack((gate, up), axis=2).reshape(COUNT, 1280, 40, 18)
    b = b"".join(
        x.tobytes()
        for e in range(COUNT)
        for x in (gu[e, :, :, 2:], down[e, :, :, 2:], gu[e, :, :, :2], down[e, :, :, :2])
    )
    if len(b) != COUNT * 1382400 or hashlib.sha256(b).hexdigest() != SHA256:
        raise ValueError("Packed weights did not match the verified reference hash.")
    return b


if __name__ == "__main__":
    dst = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "experts.bin")
    if dst.exists():
        raise FileExistsError(str(dst))
    packed = pack(
        read_range(994197792, 640), read_range(1233624352, 640), read_range(757141792, 2560)
    )
    with dst.open("xb") as f:
        f.write(packed)
    print(dst, SHA256)
