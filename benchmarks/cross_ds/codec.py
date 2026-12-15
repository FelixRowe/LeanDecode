"""Block-scaled E4M3 weights and an independent integer reference."""

import hashlib

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bits(v):
    a = v.view(np.uint32)
    return ((a + np.uint32(0x7FFF) + ((a >> 16) & 1)) >> 16).astype("<u2")


def fp(v):
    return (v.astype(np.uint32) << 16).view(np.float32)


def bf(v):
    assert v.dtype == np.float32
    return fp(bits(v))


def e4m3_table():
    v = np.arange(256, dtype=np.int32)
    e = (v >> 3) & 15
    t = np.ldexp(np.where(e == 0, 0.0, 1.0) + (v & 7) / 8.0, np.maximum(e, 1) - 7)
    t = np.where(v & 128, -t, t)
    t[(v & 127) == 127] = np.nan
    return t.astype("f4")


e4m3 = e4m3_table()


def decode(name, source):
    f = name + ".fp8.bin"
    s = name + ".scale.bin"
    tensor = source["tensors"][f]
    sc = source["tensors"][s]
    assert tensor["dtype"] == "F8_E4M3" and sc["dtype"] == "F8_E8M0"
    assert digest(f) == tensor["sha256"] and digest(s) == sc["sha256"]
    a = np.fromfile(f, "u1").reshape(tensor["shape"])
    u = np.fromfile(s, "u1").reshape(sc["shape"])
    assert u.min() > 0 and u.max() < 255
    scale = np.ldexp(np.float32(1.0), u.astype("i4") - 127)
    out = e4m3[a]
    out.reshape(len(u), 128, u.shape[1], 128)[:] *= scale[:, None, :, None]
    assert np.isfinite(out).all() and np.array_equal(out.view("u4"), bf(out).view("u4"))
    return out


def verify_decode(prefix, rows, cols, rowblock, dst):
    # Independent bit-level reference. Convert subnormal E4M3 mantissas to
    # normalized significands, then add the block scale directly to exponents.
    code = np.memmap(prefix + ".fp8.bin", "u1", "r", shape=(rows, cols))
    scale = np.memmap(prefix + ".scale.bin", "u1", "r", shape=(rows // rowblock, cols // 128))
    target = np.memmap(dst, "<u2", "r", shape=(rows, cols))
    mant = np.zeros(128, dtype=np.uint16)
    exp = np.zeros(128, dtype=np.int16)
    for v in range(1, 127):
        e, m = divmod(v, 8)
        if e:
            exp[v] = e - 7
            mant[v] = m * 16
        else:
            k = m.bit_length() - 1
            exp[v] = k - 9
            mant[v] = (m << (7 - k)) - 128
    for i in range(0, rows, 128):
        u = code[i : i + 128, :]
        val = u & 127
        assert val.max() < 127
        shifts = (
            scale[i // rowblock : (i + 128) // rowblock, :]
            .astype("i2")
            .repeat(rowblock, axis=0)
            .repeat(128, axis=1)
        )
        e = exp[val] + shifts
        assert e.min() > 0 and e.max() < 255
        raw = (e.astype("u2") << 7) | mant[val]
        raw[val == 0] = 0
        raw |= (u.astype("u2") & 128) << 8
        assert np.array_equal(raw, target[i : i + 128]), i
    print(prefix, rows * cols, "values checked bitwise")
