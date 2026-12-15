from fetch_experts import read_range, COUNT
import numpy as np, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

offsets = [13453149472, 13692409632, 13216298272]


def read(i):
    return read_range(offsets[i], 640 if i < 2 else 2560)


with ThreadPoolExecutor(3) as ex:
    g, u, d = list(ex.map(read, range(3)))
gu = np.stack([g, u], axis=2).reshape(COUNT, 1280, 40, 18)
p = np.concatenate(
    [
        gu[:, :, :, 2:].reshape(COUNT, -1),
        d[:, :, :, 2:].reshape(COUNT, -1),
        gu[:, :, :, :2].reshape(COUNT, -1),
        d[:, :, :, :2].reshape(COUNT, -1),
    ],
    axis=1,
)
assert p.shape == (8, 1382400)
assert np.isfinite(p[:, 1228800:].copy().view("<f2")).all()
for scales, codes, original in [
    (p[:, 1228800:1331200], p[:, :819200], gu),
    (p[:, 1331200:], p[:, 819200:1228800], d),
]:
    assert np.array_equal(
        np.concatenate([scales.reshape(8, -1, 2), codes.reshape(8, -1, 16)], axis=2).reshape(
            original.shape
        ),
        original,
    )
h = hashlib.sha256(p.tobytes()).hexdigest()
assert h == "ae5635f152015da0c59fdc24691fe47b2718e8eda1389a98c1570965427f0e1d"
print(h)
with Path("layer16.bin").open("xb") as f:
    f.write(p.tobytes())
