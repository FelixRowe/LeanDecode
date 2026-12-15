"""Use the same decoder for native FP8 from three more layers."""

import json
import os
from pathlib import Path

from codec import bits, decode, verify_decode

os.chdir(Path(__file__).resolve().parent / "more")
source = json.loads(Path("source.json").read_bytes())
for layer in (1, 31, 59):
    prefix = "w" + str(layer)
    dst = prefix + ".bin"
    bits(decode(prefix, source)).tofile(dst)
    verify_decode(prefix, 4096, 1536, 128, dst)
