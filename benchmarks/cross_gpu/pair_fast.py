import sys, csv, pathlib as p, subprocess as sp, os, random, statistics as st, time

root = p.Path(__file__).resolve().parent
dev = str(int(sys.argv[1]))


def idle():
    for _ in range(15):
        raw = sp.check_output(
            [
                "nvidia-smi",
                "-i",
                dev,
                "--query-gpu=uuid,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        uid, v, u = raw.strip().split(", ")
        if (
            int(v) < 400
            and int(u) < 10
            and not sp.check_output(
                ["nvidia-smi", "-i", dev, "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
            ).strip()
        ):
            return uid
        time.sleep(1)
    raise RuntimeError("GPU busy")


cases = [(l, m) for l in [1, 7, 31, 59] for m in (1, 16, 128)]
random.Random(4152).shuffle(cases)
with (
    open(root / "pairs_fast.csv", "w", newline="") as fo,
    open(root / "prepare_fast.csv", "w", newline="") as pr,
):
    f = csv.writer(fo)
    f.writerow("layer m rep position method device_ms wall_ms".split())
    pf = csv.writer(pr)
    pf.writerow(
        "layer m method single_cuda_bytes storage_B count_ms sort_ms pack_ms exceptions".split()
    )
    method = ["native8", "rank7", "first7", "native8_only_H2D"]
    for layer, m in cases:
        a = sp.check_output(
            [str(root / "paired_fast"), str(m), str(layer)],
            cwd=root / "ds" if layer == 7 else root / "more" / ("l" + str(layer)),
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=idle(), CUDA_MODULE_LOADING="LAZY"),
            text=True,
        )
        times = [[] for i in range(4)]
        for s in a.splitlines():
            x = s.split()
            if x[0] == "PREP":
                pf.writerow([layer, m, method[int(x[1])], *x[2:]])
            else:
                assert x[0] == "RUN"
                j = int(x[3])
                times[j].append(float(x[4]))
                f.writerow([layer, m, x[1], x[2], method[j], *x[4:]])
        assert all(len(x) == 32 for x in times)
        fo.flush()
        pr.flush()
        print(
            layer,
            m,
            *[round(st.median(z), 6) for z in times],
            sum(b < a for a, b in zip(*times[:2])),
            flush=True,
        )
