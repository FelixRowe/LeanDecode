// GPU microbenchmark. BF16 X, W, K, V and attention probabilities.
// CUDA C++17. One process per method/shape. Stream K and V in separate passes.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <vector>
#include <string>
#include <chrono>
#include <sys/resource.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
using namespace std;
using U = uint16_t;
using I = uint32_t;
using B = uint8_t;
constexpr int MB = 1048576, slab = 8 * MB;
#define CE(op)                                                                                          \
    do {                                                                                                \
        auto err = (op);                                                                                \
        if (err != cudaSuccess) {                                                                       \
            fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err));                 \
            exit(3);                                                                                    \
        }                                                                                               \
    } while (0)
#define REQ(x)                                                                                          \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "check %d\n", __LINE__);                                                    \
            exit(4);                                                                                    \
        }                                                                                               \
    } while (0)
#define BE(op) REQ((op) == CUBLAS_STATUS_SUCCESS)
double clock_s() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
template <bool look> __device__ __forceinline__ float mad(U x, U y, float sum, const U *lut) {
    if constexpr (look) {
        I i = ((x & 127u) << 7) | (y & 127u), a = ((x & 0xff80u) + (y & 0xff80u) - (127u << 7)) << 16;
        I b = I(__ldg(lut + i)) << 8;
        return __fadd_rn(sum, (!(x & 32767) || !(y & 32767)) ? 0.f : __uint_as_float(a + b));
    } else
        return __fmaf_rn(__uint_as_float(I(x) << 16), __uint_as_float(I(y) << 16), sum);
}
// One warp per output for M=1. Same reduction tree for LUT and FMA.
template <bool look>
__global__ void vec(const U *__restrict__ a, const U *__restrict__ w, float *y,
                    const U *__restrict__ lut, int K) {
    const int t = threadIdx.x, n = blockIdx.x * 8 + t / 32, l = t % 32;
    float s = 0;
    for (int k = l; k < K; k += 32)
        s = mad<look>(a[k], w[n * K + k], s, lut);
    for (int z = 16; z; z >>= 1)
        s += __shfl_down_sync(0xffffffffu, s, z);
    if (!l)
        y[n] = s;
}
// A is M x K, W is N x K for QK and linear projections, K x N for P V.
template <bool look, bool av>
__global__ void mm(const U *__restrict__ a, const U *__restrict__ w, float *__restrict__ y,
                   const U *__restrict__ lut, int K, int N, int lda, int ldy, bool plus) {
    __shared__ U A[16][34], W[32][66];
    if constexpr (av) {
        a += blockIdx.z * K;
        w += blockIdx.z * K * N;
        y += blockIdx.z * (gridDim.y * 16) * N;
    }
    int t = threadIdx.x, ib = blockIdx.y * 16, jb = blockIdx.x * 64, i = t / 64 * 4, j = t % 64;
    float f[4] = {};
    if (plus)
        for (int r = 0; r < 4; r++)
            f[r] = y[(ib + i + r) * ldy + jb + j];
    for (int z = 0; z < K; z += 32) {
#pragma unroll
        for (int h = t; h < 512; h += 256)
            A[h / 32][h % 32] = a[(ib + h / 32) * lda + z + h % 32];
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
        y[(ib + i + r) * ldy + jb + j] = f[r];
}
__global__ void soft(float *logits, U *probs, int L, bool pre) {
    __shared__ float s[256];
    int i = threadIdx.x, h = blockIdx.x, n = pre ? h + 1 : L;
    float *v = logits + h * L;
    constexpr float invroot = 0.04419417382415922f;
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
__global__ void reduce_av(const float *a, float *out, int ns) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    float y = 0;
    for (int i = 0; i < ns; i++)
        y += a[i * 4096 + j];
    out[j] = y;
}
struct Job {
    int op, M, N, K, stream, kind, iters; // op=0 matrix,1 decode,2 prefill. N=L on attention.
    U *host, *inp, *dq, *stage, *p, *table;
    float *out, *logits;
    B *gpu;
    cublasHandle_t handle;
    size_t qsz, hsz, osz, ssz, lsz, psz, tsz, ws, total;
    cudaEvent_t begin, end;
    void mul(const U *a, const U *w, float *y, int n, int k, int lda, int ldy, bool av, bool plus) {
        if (kind == 2) {
            const float alpha = 1, beta = plus ? 1.f : 0.f;
            BE(cublasGemmEx(handle, av ? CUBLAS_OP_N : CUBLAS_OP_T, CUBLAS_OP_N, n, M, k, &alpha, w,
                            CUDA_R_16BF, av ? n : k, a, CUDA_R_16BF, lda, &beta, y, CUDA_R_32F, ldy,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        } else if (M == 1) {
            if (!kind)
                vec<false><<<n / 8, 256>>>(a, w, y, table, k);
            else
                vec<true><<<n / 8, 256>>>(a, w, y, table, k);
        } else {
            dim3 grid(n / 64, M / 16);
            if (!av && !kind)
                mm<false, false><<<grid, 256>>>(a, w, y, table, k, n, lda, ldy, plus);
            if (!av && kind)
                mm<true, false><<<grid, 256>>>(a, w, y, table, k, n, lda, ldy, plus);
            if (av && !kind)
                mm<false, true><<<grid, 256>>>(a, w, y, table, k, n, lda, ldy, plus);
            if (av && kind)
                mm<true, true><<<grid, 256>>>(a, w, y, table, k, n, lda, ldy, plus);
        }
        CE(cudaGetLastError());
    }
    void invoke() {
        int chunk = stream ? min(N, int(ssz / (K * 2))) : N;
        for (int z = 0; z < N; z += chunk) {
            if (stream)
                CE(cudaMemcpyAsync(stage, host + z * K, chunk * K * 2, cudaMemcpyHostToDevice, 0));
            mul(dq, stage, (op ? logits : out) + z, chunk, K, K, N, false, false);
        }
        if (!op)
            return;
        soft<<<M, 256>>>(logits, p, N, op == 2);
        CE(cudaGetLastError());
        for (int z = 0; z < N; z += chunk) {
            if (stream)
                CE(cudaMemcpyAsync(stage, host + (N + z) * K, chunk * K * 2, cudaMemcpyHostToDevice, 0));
            if (op == 1 && N >= 512 && kind != 2) {
                const U *w = stream ? stage : stage + N * K;
                const int part = 256;
                dim3 grid(2, 2, chunk / part);
                float *dst = logits + (z / part) * 4096;
                if (!kind)
                    mm<false, true><<<grid, 256>>>(p + z, w, dst, table, part, 128, N, 128, false);
                else
                    mm<true, true><<<grid, 256>>>(p + z, w, dst, table, part, 128, N, 128, false);
                CE(cudaGetLastError());
            } else
                mul(p + z, stream ? stage : stage + N * K, out, K, chunk, N, K, true, z != 0);
        }
        if (op == 1 && N >= 512 && kind != 2) {
            reduce_av<<<16, 256>>>(logits, out, N / 256);
            CE(cudaGetLastError());
        }
    }
    void inputs() {
        CE(cudaMallocHost(&host, hsz));
        CE(cudaMallocHost(&inp, qsz));
        FILE *x = fopen(op == 0 ? "x.bin" : op == 1 ? "dec.bin" : "pre.bin", "rb");
        FILE *f = fopen(op ? "cache.bin" : "w.bin", "rb");
        REQ(f && x);
        if (op == 1) {
            int sizes[] = {128, 512, 2048, 8192, 32768, 131072, 262144};
            int j = find(sizes, sizes + 7, N) - sizes;
            REQ(j < 7);
            REQ(!fseek(x, j * qsz, SEEK_SET));
        }
        for (int r = 0; r < M; r++) {
            if (!op)
                REQ(!fseek(x, r * 8192 * 2, SEEK_SET));
            REQ(fread(inp + r * K, 2, K, x) == K);
        }
        if (op) {
            for (int t = 0; t < N; t++) {
                REQ(fread(host + t * K, 2, K, f) == K);
                REQ(fread(host + (N + t) * K, 2, K, f) == K);
            }
        } else {
            for (int r = 0; r < N; r++) {
                REQ(!fseek(f, r * 8192 * 2, SEEK_SET));
                REQ(fread(host + r * K, 2, K, f) == K);
            }
        }
        fclose(x);
        fclose(f);
    }
    void mark(const char *label) {
        CE(cudaDeviceSynchronize());
        size_t free, all;
        CE(cudaMemGetInfo(&free, &all));
        rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        printf("MEM %s %zu %ld\n", label, free, ru.ru_maxrss);
        fflush(stdout);
        REQ(getchar() == 'y');
    }
    void run() {
        CE(cudaSetDevice(0));
        CE(cudaFree(0));
        mark("context");
        qsz = M * K * 2;
        hsz = N * K * 2 * (op ? 2 : 1);
        osz = M * (op ? K : N) * 4;
        ssz = stream ? min(hsz, size_t(slab)) : hsz;
        lsz = op ? M * N * 4 : 0;
        psz = lsz / 2;
        tsz = kind == 1 ? 32768 : 0;
        ws = kind == 2 ? 4 * MB : 0;
        total = ssz + qsz + osz + lsz + psz + tsz + ws;
        REQ(!stream || total <= 64 * MB);
        inputs();
        if (kind == 2)
            BE(cublasCreate(&handle));
        CE(cudaMalloc(&gpu, total));
        stage = (U *)gpu;
        dq = (U *)(gpu + ssz);
        out = (float *)(gpu + ssz + qsz);
        logits = (float *)((B *)out + osz);
        p = (U *)((B *)logits + lsz);
        table = (U *)((B *)p + psz);
        if (kind == 2)
            BE(cublasSetWorkspace(handle, gpu + total - ws, ws));
        CE(cudaEventCreate(&begin));
        CE(cudaEventCreate(&end));
        CE(cudaMemcpy(dq, inp, qsz, cudaMemcpyHostToDevice));
        if (!stream)
            CE(cudaMemcpy(stage, host, ssz, cudaMemcpyHostToDevice));
        auto t = clock_s();
        if (kind == 1) {
            U lut[16384];
            for (int j = 0; j < 16384; j++) {
                int v = (128 + (j >> 7)) * (128 + (j & 127));
                lut[j] = U(v >= 32768 ? v : (v - 16384) * 2);
            }
            CE(cudaMemcpy(table, lut, tsz, cudaMemcpyHostToDevice));
        }
        double table_us = kind == 1 ? (clock_s() - t) * 1e6 : 0;
        invoke();
        CE(cudaDeviceSynchronize());
        mark("ready");
        printf("INFO %zu %zu %zu %zu %zu %zu %zu %zu %zu %.4f\n", hsz, ssz, qsz, osz, lsz, psz, tsz, ws,
               total, table_us);
        int repeat = stream ? 1
                            : (op ? (M * N <= 65536    ? 32
                                     : M * N <= 524288 ? 8
                                                       : 1)
                                  : (1LL * M * N * K <= 8388608     ? 32
                                     : 1LL * M * N * K <= 268435456 ? 5
                                                                    : 1));
        for (int i = -2; i < iters; i++) {
            auto a = clock_s();
            CE(cudaEventRecord(begin));
            for (int j = 0; j < repeat; j++)
                invoke();
            CE(cudaEventRecord(end));
            CE(cudaEventSynchronize(end));
            double wall = (clock_s() - a) * 1000 / repeat;
            float elapsed;
            CE(cudaEventElapsedTime(&elapsed, begin, end));
            if (i >= 0)
                printf("TIME %d %d %.8f %.8f\n", i, repeat, elapsed / repeat, wall);
        }
        vector<float> ans(osz / 4);
        CE(cudaMemcpy(ans.data(), out, osz, cudaMemcpyDeviceToHost));
        for (float y : ans)
            REQ(isfinite(y));
        FILE *f = fopen("tmp.out", "wb");
        REQ(f);
        REQ(fwrite(ans.data(), 1, osz, f) == osz);
        fclose(f);
        if (op) {
            // Exhaustive probability range check, outside timing. No extra device buffer.
            vector<U> chk(N);
            for (int i = 0; i < M; i++) {
                CE(cudaMemcpy(chk.data(), p + i * N, N * 2, cudaMemcpyDeviceToHost));
                for (U x : chk)
                    REQ(x == 0 || (x >= 67 * 128 && x <= 127 * 128));
            }
            vector<U> buf(M * 16);
            CE(cudaMemcpy2D(buf.data(), 32, p, 2 * N, 32, M, cudaMemcpyDeviceToHost));
            for (U x : buf)
                REQ((x & 32767) == 0 || ((x >> 7) & 255) >= 67);
            FILE *h = fopen("tmp.prob", "wb");
            REQ(h);
            REQ(fwrite(buf.data(), 2, M * 16, h) == M * 16);
            fclose(h);
        }
        mark("done");
        if (kind == 2)
            BE(cublasDestroy(handle));
        CE(cudaFree(gpu));
        CE(cudaFreeHost(host));
        CE(cudaFreeHost(inp));
    }
};
int main(int argc, char **argv) {
    REQ(argc == 8);
    Job j{};
    j.op = atoi(argv[1]);
    j.M = atoi(argv[2]);
    j.N = atoi(argv[3]);
    j.K = atoi(argv[4]);
    j.stream = atoi(argv[5]);
    j.kind = atoi(argv[6]);
    j.iters = atoi(argv[7]);
    REQ(j.N % 64 == 0 && j.K % 32 == 0 && (j.M == 1 || j.M % 16 == 0));
    j.run();
    return 0;
}
