#include <algorithm>
#include "seven.inc"
#undef main
#include <random>
struct Rep : Codec {
    void prep(int m, int which) {
        op = 0;
        M = m;
        N = 4096;
        K = 1536;
        kind = 2;
        method = which;
        fp8 = which == 7;
        seven = which == 9 || which == 10;
        coded = which != 2;
        live = true;
        passes = 1;
        chunkRows = 1024;
        qsz = M * K * 2;
        hsz = N * K * 2;
        osz = M * N * 4;
        lsz = psz = 0;
        ws = 4 * MB;
        load();
        size_t pitch = (largest + 255) / 256 * 256;
        total = ws + qsz + osz + 2 * pitch + (coded ? chunkRows * K * 2 : 0) + (fp8 ? 512 : 0);
    }
    void bind(B *arena, size_t capacity, cublasHandle_t h) {
        handle = h;
        gpu = arena;
        if (fp8) {
            auto old = total;
            total = capacity + 512;
            init8();
            total = old;
        }
        dq = (U *)(gpu + ws);
        out = (float *)((B *)dq + qsz);
        db = (B *)out + osz;
        unpack = (U *)(db + 2 * ((largest + 255) / 256 * 256));
        CE(cudaMemcpy(dq, inp, qsz, cudaMemcpyHostToDevice));
        CE(cudaEventCreate(&begin));
        CE(cudaEventCreate(&end));
        CE(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
        for (int i = 0; i < 2; i++) {
            CE(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming));
            CE(cudaEventCreateWithFlags(&consumed[i], cudaEventDisableTiming));
        }
        FILE *f = fopen("w.bin", "rb");
        REQ(f);
        vector<U> vec(chunkRows * K), ref(chunkRows * K);
        for (auto b : blocks) {
            auto dev = materialize(b);
            CE(cudaMemcpy(vec.data(), dev, chunkRows * K * 2, cudaMemcpyDeviceToHost));
            read_block(f, ref.data(), 0, b.first, chunkRows);
            REQ(!memcmp(vec.data(), ref.data(), chunkRows * K * 2));
        }
        fclose(f);
    }
};
int main(int argc, char **argv) {
    REQ(argc == 3);
    int m = atoi(argv[1]), layer = atoi(argv[2]);
    REQ(m == 1 || m == 16 || m == 128);
    CE(cudaSetDevice(0));
    CE(cudaFree(0));
    Rep a[3] = {};
    size_t capacity = 0;
    int modes[3] = {7, 9, 10};
    for (int j = 0; j < 3; j++) {
        a[j].prep(m, modes[j]);
        capacity = max(capacity, a[j].total);
        printf("PREP %d %zu %zu %.5f %.5f %.5f %zu\n", j, a[j].total, a[j].storage, a[j].count_ms,
               a[j].sort_ms, a[j].pack_ms, a[j].exc);
    }
    cublasHandle_t h;
    BE(cublasCreate(&h));
    B *dev;
    CE(cudaMalloc(&dev, capacity + 512));
    BE(cublasSetWorkspace(h, dev, 4 * MB));
    for (auto &u : a)
        u.bind(dev, capacity, h);
    vector<float> ref(a[0].osz / 4), out(ref.size());
    vector<int> order = {0, 1, 2, 3};
    mt19937 seed(1579 + m + layer);
    for (int r = -3; r < 32; r++) {
        if (r == -3 || r % 4 == 0)
            shuffle(order.begin(), order.end(), seed);
        for (int s = 0; s < 4; s++) {
            int mode = order[(s + r + 4) % 4];
            auto &job = a[mode % 3];
            double start = clock_s();
            CE(cudaEventRecord(job.begin));
            if (mode == 3) {
                for (auto b : job.blocks)
                    CE(cudaMemcpyAsync(job.db, job.tape + b.at, b.size, cudaMemcpyHostToDevice, 0));
            } else
                job.pipe();
            CE(cudaEventRecord(job.end));
            CE(cudaEventSynchronize(job.end));
            double wall = (clock_s() - start) * 1e3;
            float ms;
            CE(cudaEventElapsedTime(&ms, job.begin, job.end));
            if (mode != 3) {
                CE(cudaMemcpy(out.data(), job.out, job.osz, cudaMemcpyDeviceToHost));
                if (r == -3 && s == 0)
                    ref = out;
                else if (r == -3 && s == 1 && order[1] == 3)
                    ref = out;
                for (float val : out)
                    REQ(isfinite(val));
                REQ(!memcmp(out.data(), ref.data(), job.osz));
            }
            if (r >= 0)
                printf("RUN %d %d %d %.8f %.8f\n", r, s, mode, ms, wall);
        }
    }
    BE(cublasDestroy(h));
    CE(cudaFree(dev));
    for (auto &j : a) {
        CE(cudaFreeHost(j.tape));
        CE(cudaFreeHost(j.inp));
    }
    return 0;
}
