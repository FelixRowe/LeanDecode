// Lossless rank coding for BF16 slabs. Uses the same dense cuBLAS code for all methods.
#define main previous_trial
#include "split.cu"
#undef main
#include <numeric>
#include <sys/stat.h>
template <bool look, bool av>
__global__ void armat(const U *__restrict__ a, const U *__restrict__ w, float *__restrict__ y,
                      const U *__restrict__ lut, int K, int N, int lda, int ldy, bool plus, int m) {
    __shared__ U A[16][34], W[32][66];
    if constexpr (av) {
        a += blockIdx.z * K;
        w += blockIdx.z * K * N;
        y += blockIdx.z * (m)*N;
    }
    int t = threadIdx.x, ib = blockIdx.y * 16, jb = blockIdx.x * 64, i = t / 64 * 4, j = t % 64;
    float f[4] = {};

    for (int z = 0; z < K; z += 32) {
#pragma unroll
        for (int h = t; h < 512; h += 256)
            A[h / 32][h % 32] = ib + h / 32 < m ? a[(ib + h / 32) * lda + z + h % 32] : 0;
#pragma unroll
        for (int h = t; h < 2048; h += 256) {
            if constexpr (av)
                W[h / 64][h % 64] = w[(z + h / 64) * N + jb + h % 64];
            else
                W[h % 32][h / 32] = w[(jb + h / 32) * K + z + h % 32];
        }
        __syncthreads();
#pragma unroll 4
        for (int q = 0; q < 32; q++) {
            U x = W[q][j];
#pragma unroll
            for (int r = 0; r < 4; r++)
                f[r] = mad<look>(A[i + r][q], x, f[r], lut);
        }
        __syncthreads();
    }
    for (int r = 0; r < 4; r++)
        if (ib + i + r < m)
            y[(ib + i + r) * ldy + jb + j] = f[r];
}
__global__ void arsoft(float *logits, U *probs, int L, bool pre, float invroot) {
    __shared__ float s[256];
    int i = threadIdx.x, h = blockIdx.x, n = pre ? h + 1 : L;
    float *v = logits + h * L;

    float a = -1e30f;
    for (int k = i; k < n; k += 256)
        a = fmaxf(a, v[k] * invroot);
    s[i] = a;
    __syncthreads();
    for (int z = 128; z; z >>= 1) {
        if (i < z)
            s[i] = fmaxf(s[i], s[i + z]);
        __syncthreads();
    }
    float mx = s[0];
    __syncthreads();
    a = 0;
    for (int k = i; k < n; k += 256) {
        float b = expf(v[k] * invroot - mx);
        v[k] = b;
        a += b;
    }
    s[i] = a;
    __syncthreads();
    for (int z = 128; z; z >>= 1) {
        if (i < z)
            s[i] += s[i + z];
        __syncthreads();
    }
    float inv = 1.f / s[0];
    for (int k = i; k < L; k += 256) {
        U b = k < n ? __bfloat16_as_ushort(__float2bfloat16_rn(v[k] * inv)) : 0;
        probs[h * L + k] = b;
    }
}
__global__ void arreduc(const float *a, float *out, int ns, int stride) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    float y = 0;
    for (int i = 0; i < ns; i++)
        y += a[i * stride + j];
    out[j] = y;
}

struct Arithmetic : Job {
    bool tied;
    int method;
    void init() {
        tied = op && K == 512;
        CE(cudaSetDevice(0));
        CE(cudaFree(0));
        mark("context");
        qsz = M * K * 2;
        hsz = N * K * 2 * ((op && !tied) ? 2 : 1);
        osz = M * (op ? K : N) * 4;
        lsz = op ? M * N * 4 : 0;
        psz = lsz / 2;
        ws = method ? 32768 : 0;
        total = qsz + hsz + osz + lsz + psz + ws;
        CE(cudaMalloc(&gpu, total));
        CE(cudaMallocHost(&host, hsz));
        CE(cudaMallocHost(&inp, qsz));
        FILE *f = fopen(op ? "cache.bin" : "w.bin", "rb");
        REQ(f);
        if (!op || tied) {
            REQ(fread(host, 1, hsz, f) == hsz);
        } else
            for (int i = 0; i < N; i++) {
                REQ(fread(host + K * i, 2, K, f) == K);
                REQ(fread(host + (N + i) * K, 2, K, f) == K);
            }
        fclose(f);
        f = fopen(op == 2 ? "pre.bin" : op ? "dec.bin" : "x.bin", "rb");
        REQ(f);
        if (op == 1) {
            int sizes[] = {2048, 8192, 32768, 131072};
            int ix = find(sizes, sizes + 4, N) - sizes;
            REQ(ix < 4 && !fseek(f, ix * qsz, SEEK_SET));
        }
        REQ(fread(inp, 1, qsz, f) == qsz);
        fclose(f);
        for (int j = 0; j < 2; j++) {
            U *t = j ? host : inp;
            size_t n = (j ? hsz : qsz) / 2;
            for (size_t i = 0; i < n; i++) {
                int e = ((t[i] >> 7) & 255) - 127;
                REQ(!(t[i] & 32767) || (e >= -60 && e <= 60));
            }
        }
        dq = (U *)gpu;
        stage = (U *)(gpu + qsz);
        out = (float *)((B *)stage + hsz);
        logits = (float *)((B *)out + osz);
        p = (U *)((B *)logits + lsz);
        table = (U *)((B *)p + psz);
        CE(cudaEventCreate(&begin));
        CE(cudaEventCreate(&end));
        CE(cudaMemcpy(dq, inp, qsz, cudaMemcpyHostToDevice));
        CE(cudaMemcpy(stage, host, hsz, cudaMemcpyHostToDevice));
        if (method) {
            U lut[16384];
            for (int j = 0; j < 16384; j++) {
                int v = (128 + (j >> 7)) * (128 + (j & 127));
                lut[j] = U(v >= 32768 ? v : (v - 16384) * 2);
            }
            CE(cudaMemcpy(table, lut, 32768, cudaMemcpyHostToDevice));
        }
    }
    template <bool L> void calc() {
        if (M == 1) {
            vec<L><<<N / 8, 256>>>(dq, stage, out, table, K);
            return;
        }
        dim3 grid(N / 64, (M + 15) / 16);
        armat<L, false><<<grid, 256>>>(dq, stage, op ? logits : out, table, K, N, K, N, false, M);
        if (!op)
            return;
        arsoft<<<M, 256>>>(logits, p, N, op == 2, tied ? .04419417382415922f : .08838834764831845f);
        int part = op == 1 ? 512 : N;
        dim3 grid2(K / 64, (M + 15) / 16, N / part);
        armat<L, true><<<grid2, 256>>>(p, tied ? stage : stage + K * N, op == 1 ? logits : out, table,
                                       part, K, N, K, false, M);
        if (op == 1)
            arreduc<<<M * K / 256, 256>>>(logits, out, N / part, K * M);
    }
    void launch() {
        if (method)
            calc<true>();
        else
            calc<false>();
        CE(cudaGetLastError());
    }
    void start() {
        init();
        launch();
        CE(cudaDeviceSynchronize());
        mark("ready");
        printf("INFO %zu %zu %zu 0 %zu %zu %zu %zu %zu %zu 0 1 0 0 0\n", hsz, hsz, hsz, lsz, psz, qsz,
               osz, ws, total);
        int repeat = (hsz <= 4 * MB && M * N <= 65536) ? 5 : 1;
        for (int i = -2; i < iters; i++) {
            double t = clock_s();
            CE(cudaEventRecord(begin));
            for (int j = 0; j < repeat; j++)
                launch();
            CE(cudaEventRecord(end));
            CE(cudaEventSynchronize(end));
            double wall = (clock_s() - t) * 1e3 / repeat;
            float elapsed;
            CE(cudaEventElapsedTime(&elapsed, begin, end));
            if (i >= 0)
                printf("TIME %d %d %.8f %.8f\n", i, repeat, elapsed / repeat, wall);
        }
        vector<float> y(osz / 4);
        CE(cudaMemcpy(y.data(), out, osz, cudaMemcpyDeviceToHost));
        for (float t : y)
            REQ(isfinite(t));
        FILE *f = fopen("tmp.out", "wb");
        REQ(f);
        REQ(fwrite(y.data(), 1, osz, f) == osz);
        fclose(f);
        mark("done");
        CE(cudaFree(gpu));
        CE(cudaFreeHost(inp));
        CE(cudaFreeHost(host));
    }
};
int main(int argc, char **argv) {
    REQ(argc == 7);
    Arithmetic j{};
    j.op = atoi(argv[1]);
    j.M = atoi(argv[2]);
    j.N = atoi(argv[3]);
    j.K = atoi(argv[4]);
    j.method = atoi(argv[5]);
    j.iters = atoi(argv[6]);
    j.start();
    return 0;
}
