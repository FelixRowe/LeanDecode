"""Fresh, sequential worker per layout. Outputs compared to the timed run."""

import subprocess

from run import Path, csv, encode, gc, json, make_run, np, sha, start, sys, verify, ws

payload = Path("stage.uma")


def measure(d, L, H, R, mode):
    g = start(d == "ds")
    D = 512 if d == "ds" else 128
    root = Path("../cross_" + d)
    x = (
        np.fromfile(root / "dec.bin", "<u2").reshape(4, R, D)[
            [2048, 8192, 32768, 131072].index(L)
        ]
        if L
        else np.fromfile(root / "x.bin", "<u2", count=H)
    )
    ny = R * D if L else 4096
    before = ws()
    w = np.memmap(payload, dtype="u1", mode="r")
    b = g.alloc("weights_or_KV", w)
    w._mmap.close()
    del w
    i = g.alloc("input", x)
    out = g.alloc("output", ny * 4)
    s = g.alloc("scores", L * R * 4) if L else None
    t = g.alloc("partials", R * (L // 256) * D * 4) if L else None
    fn = make_run(g, H, R, L, 4096, ny, b, b, i, out, s, t)
    y = fn(mode)[0]
    gc.collect()
    obs = ws()
    print(
        json.dumps(
            [d, L, mode, sum(g.sizes.values()), before[0], before[2], *obs, sha(y)]
        )
    )
    g.clear()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--measure":
        measure(sys.argv[2], *map(int, sys.argv[3:]))
        sys.exit()
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    with open(tag + "timings.csv", newline="") as f:
        timing = list(csv.DictReader(f))
    with open(tag + "summary.csv", newline="") as f:
        summary = list(csv.DictReader(f))
    with open(tag + "middle_memory.csv", "w", newline="") as dst:
        wr = csv.writer(dst)
        wr.writerow(
            [
                "model",
                "L",
                "coded",
                "opencl_B",
                "base_ws_B",
                "base_private_B",
                "ws_B",
                "peak_ws_B",
                "private_B",
                "peak_commit_B",
                "out_fp32_sha256",
            ]
        )
        for row in summary:
            L, H, R = map(int, [row["L"], row["H"], row["R"]])
            if L not in [8192, 32768]:
                continue
            model = row["model"]
            root = Path("../cross_" + model)
            if not L:
                a = np.fromfile(root / "w.bin", "<u2")
            elif model == "ds":
                a = np.fromfile(root / "cache.bin", "<u2", count=L * 512)
            else:
                src = np.memmap(
                    root / "cache.bin", dtype="<u2", mode="r", shape=(L, 2, 128)
                )
                a = np.concatenate((src[:, 0].T.ravel(), src[:, 1].ravel()))
                del src
            for mode in (0, 1):
                if mode == 1:
                    b = encode(a)[0]
                    verify(a, b)
                else:
                    b = a
                b.tofile(payload)
                try:
                    cmd = [
                        sys.executable,
                        "-B",
                        "midmem.py",
                        "--measure",
                        model,
                        str(L),
                        str(H),
                        str(R),
                        str(mode),
                    ]
                    out = json.loads(
                        subprocess.check_output(cmd, timeout=35, text=True)
                    )
                finally:
                    payload.unlink(missing_ok=True)
                del b
                assert out[3] == int(row["CL_dictionary_B" if mode else "CL_raw_B"])
                hashes = {
                    o["out_fp32_sha256"]
                    for o in timing
                    if o["model"] == model and int(o["L"]) == L
                }
                assert hashes == {out[-1]}, (model, L, hashes, out[-1])
                wr.writerow(out)
                dst.flush()
                print(*out[:-1], flush=True)
            del a
