// Lossless rank coding for BF16 slabs. Uses the same dense cuBLAS code for all methods.
#define main previous_trial
#include "split_ds.cu"
#undef main
#include <numeric>
#include <sys/stat.h>
using Z = unsigned long long;
constexpr int CHUNK = 4 * MB, DICT = 4096, TOP = 4095;
struct Slab {
    int first, rows, exception_count;
    size_t size, at;
};
__global__ void decode(const B *src, U *dst, int pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const U *dict = (const U *)src;
    if (i < pairs) {
        const U *lo = dict + DICT;
        unsigned a = lo[i], b = src[8192 + 2 * pairs + i];
        unsigned x = (a & 255) | ((b & 15) << 8), y = (a >> 8) | ((b >> 4) << 8);
        ((I *)dst)[i] = I(__ldg(dict + x)) | (I(__ldg(dict + y)) << 16);
    }
}
__global__ void correct(const uint2 *exc, U *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint2 p = exc[i];
        dst[p.x] = p.y;
    }
}

// Original E4M3 weights, E8M0 block scales. Decode through a 512-byte table.
// The bytewise check against w.bin is mandatory for every slab.
// Specialized to wq_b K=1536, 8x128 tile, 4 consecutive bytes per thread.
__global__ void from_fp8(const B *src, U *dst, int len, int k, const U *lut) {
    const unsigned row = blockIdx.x / 12 * 8 + threadIdx.x / 32, c = blockIdx.x % 12;
    const unsigned i = row * 384 + c * 32 + threadIdx.x % 32;
    const int bias = (int(src[len + row / 128 * 12 + c]) - 127) * 128;
    const unsigned v = ((const I *)src)[i];
    U t[4];
#pragma unroll
    for (unsigned h = 0; h < 4; h++) {
        unsigned a = (v >> (8 * h)) & 255u;
        t[h] = __ldg(lut + a) + ((a & 127) ? bias : 0);
    }
    ((uint2 *)dst)[i] =
        make_uint2(unsigned(t[0]) + (unsigned(t[1]) << 16), unsigned(t[2]) + (unsigned(t[3]) << 16));
}
// A warp processes 256 consecutive elements. The eighth row is split over the
// top bits of the first seven rows. The exception offset is per warp.
__global__ void read7(const B *src, U *dst, int len) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = tid / 32, l = tid % 32;
    if (warp >= len / 256)
        return;
    const U *dict = (const U *)src;
    const I *prefix = (const I *)(src + 256);
    const B *codes = (const B *)(prefix + len / 256);
    const U *exceptions = (const U *)(codes + len / 8 * 7);
    int base = prefix[warp], id[8];
    id[7] = 0;
#pragma unroll
    for (int h = 0; h < 7; h++) {
        int b = codes[warp * 224 + 32 * h + l];
        id[h] = b & 127;
        id[7] |= (b >> 7) << h;
    }
#pragma unroll
    for (int h = 0; h < 8; h++) {
        unsigned mask = __ballot_sync(0xffffffffu, id[h] == 127);
        U v = __ldg(dict + id[h]);
        if (id[h] == 127)
            v = exceptions[base + __popc(mask & ((1u << l) - 1))];
        dst[warp * 256 + 32 * h + l] = v;
        base += __popc(mask);
    }
}
struct Codec : Job {
    bool seven;
    void pack7(U *a, int len, B *buf, Slab &b) {
        double t = clock_s();
        vector<I> freq(65536, 0);
        vector<U> ids;
        for (int i = 0; i < len; i++)
            if (!freq[a[i]]++)
                ids.push_back(a[i]);
        double t1 = clock_s();
        count_ms += 1000 * (t1 - t);
        if (method != 10)
            sort(ids.begin(), ids.end(),
                 [&](U x, U y) { return freq[x] > freq[y] || (freq[x] == freq[y] && x < y); });
        double t2 = clock_s();
        sort_ms += 1000 * (t2 - t1);
        vector<B> index(65536, 127);
        U *dict = (U *)buf;
        memset(dict, 0, 256);
        for (int i = 0; i < min(127, int(ids.size())); i++) {
            dict[i] = ids[i];
            index[ids[i]] = i;
        }
        I *prefix = (I *)(buf + 256);
        B *codes = (B *)(prefix + len / 256);
        U *esc = (U *)(codes + len / 8 * 7);
        int e = 0;
        for (int j = 0; j < len / 256; j++) {
            prefix[j] = e;
            B x[256];
            for (int i = 0; i < 256; i++) {
                U val = a[256 * j + i];
                x[i] = index[val];
                if (x[i] == 127)
                    esc[e++] = val;
            }
            for (int h = 0; h < 7; h++)
                for (int l = 0; l < 32; l++)
                    codes[j * 224 + 32 * h + l] = B(x[h * 32 + l] | (((x[224 + l] >> h) & 1) << 7));
        }
        b.exception_count = 0;
        b.size = 256 + len / 64 + len / 8 * 7 + e * 2;
        if (b.size % 4) {
            esc[e] = 0;
            b.size += 2;
        }
        exc += e;
        pack_ms += 1000 * (clock_s() - t2);
    }

    bool fp8;
    U *lut;
    void load8(B *buf, Slab &b) {
        int len = b.rows * K;
        b.size = len + len / 16384;
        FILE *fp = fopen("w.fp8.bin", "rb"), *sf = fopen("w.scale.bin", "rb");
        REQ(fp && sf);
        REQ(!fseek(fp, b.first * K, SEEK_SET));
        REQ(!fseek(sf, b.first * K / 16384, SEEK_SET));
        REQ(fread(buf, 1, len, fp) == len);
        REQ(fread(buf + len, 1, len / 16384, sf) == len / 16384);
        fclose(fp);
        fclose(sf);
    }
    void init8() {
        U t[256];
        for (int i = 0; i < 256; i++) {
            int e = (i >> 3) & 15, m = i & 7;
            float x = ldexpf(float(e ? 8 + m : m), e ? e - 10 : -9);
            if (i & 128)
                x = -x;
            unsigned v;
            memcpy(&v, &x, 4);
            t[i] = v >> 16;
        }
        lut = (U *)(gpu + total - 512);
        CE(cudaMemcpy(lut, t, 512, cudaMemcpyHostToDevice));
    }

    using Job::mark;
    // method 0 raw full; 1 coded resident; 2 raw streamed; 3 coded streamed;
    // 4 first-seen dictionary streamed; 5 raw full, same GEMM subdivision.
    int method, chunkRows, cols, passes;
    bool coded, live;
    vector<Slab> blocks;
    size_t storage = 0, largest = 0, exc = 0, transmitted = 0, bspace = 0;
    double count_ms = 0, sort_ms = 0, pack_ms = 0;
    B *rawHost, *tape, *db;
    U *unpack;
    void pack_one(U *a, int len, B *blob, Slab &blk) {
        double t = clock_s();
        vector<I> freq(65536, 0);
        vector<U> ids;
        ids.reserve(10000);
        for (int i = 0; i < len; i++)
            if (!freq[a[i]]++)
                ids.push_back(a[i]);
        auto t1 = clock_s();
        count_ms += (t1 - t) * 1000;
        if (method != 4)
            sort(ids.begin(), ids.end(),
                 [&](U x, U y) { return freq[x] > freq[y] || (freq[x] == freq[y] && x < y); });
        auto t2 = clock_s();
        sort_ms += (t2 - t1) * 1000;
        vector<U> index(65536, TOP);
        U *dict = (U *)blob;
        memset(dict, 0, 8192);
        for (int i = 0; i < min(TOP, int(ids.size())); i++) {
            dict[i] = ids[i];
            index[ids[i]] = i;
        }
        U *lo = dict + DICT;
        B *hi = (B *)(lo + len / 2);
        auto tail = (uint2 *)(hi + len / 2);
        int e = 0;
        for (int i = 0; i < len; i += 2) {
            I x = index[a[i]], y = index[a[i + 1]];
            lo[i / 2] = U((x & 255) | ((y & 255) << 8));
            hi[i / 2] = B((x >> 8) | ((y >> 8) << 4));
            if (x == TOP) {
                REQ(size_t(e + 1) * 8 + 8192 + len * 3 / 2 <= len * 4 + 8192u);
                tail[e++] = make_uint2(i, a[i]);
            }
            if (y == TOP) {
                REQ(size_t(e + 1) * 8 + 8192 + len * 3 / 2 <= len * 4 + 8192u);
                tail[e++] = make_uint2(i + 1, a[i + 1]);
            }
        }
        blk.exception_count = e;
        blk.size = 8192 + len * 3 / 2 + 8 * e;
        exc += e;
        pack_ms += (clock_s() - t2) * 1000;
    }
    void read_block(FILE *f, U *x, int pass, int row, int nr) {
        if (true) {
            REQ(!fseek(f, 2L * row * K, SEEK_SET));
            REQ(fread(x, 2, nr * K, f) == nr * K);
        } else if (op) {
            vector<U> part(nr * 2 * K);
            REQ(!fseek(f, 4L * row * K, SEEK_SET));
            REQ(fread(part.data(), 2, nr * 2 * K, f) == nr * 2 * K);
            for (int i = 0; i < nr; i++)
                memcpy(x + i * K, part.data() + (2 * i + pass) * K, K * 2);
        } else
            for (int i = 0; i < nr; i++) {
                REQ(!fseek(f, 2L * (row + i) * 8192, SEEK_SET));
                REQ(fread(x + i * K, 2, K, f) == K);
            }
    }
    void load() {
        // A temporary file decouples peak offline packing storage from the pinned runtime buffer.
        FILE *spool = tmpfile();
        REQ(spool);
        FILE *f = fopen(op ? "cache.bin" : "w.bin", "rb");
        REQ(f);
        {
            vector<U> tmp(chunkRows * K);
            vector<B> blob(4 * chunkRows * K + 8192);
            for (int j = 0; j < 1; j++)
                for (int z = 0; z < N; z += chunkRows) {
                    Slab b = {z, chunkRows, 0, size_t(chunkRows * K * 2), storage};
                    read_block(f, tmp.data(), j, z, chunkRows);
                    if (seven)
                        pack7(tmp.data(), chunkRows * K, blob.data(), b);
                    else if (fp8)
                        load8(blob.data(), b);
                    else if (coded)
                        pack_one(tmp.data(), chunkRows * K, blob.data(), b);
                    REQ(fwrite(coded ? (void *)blob.data() : (void *)tmp.data(), 1, b.size, spool) ==
                        b.size);
                    blocks.push_back(b);
                    storage += b.size;
                    largest = max(largest, b.size);
                }
        }
        fclose(f);
        CE(cudaMallocHost(&tape, storage));
        rewind(spool);
        REQ(fread(tape, 1, storage, spool) == storage);
        fclose(spool);
        CE(cudaMallocHost(&inp, qsz));
        f = fopen(op == 2 ? "pre.bin" : op ? "dec.bin" : "x.bin", "rb");
        REQ(f);
        if (op == 1) {
            int sizes[] = {2048, 8192, 32768, 131072};
            int ix = find(sizes, sizes + 4, N) - sizes;
            REQ(ix < 4 && !fseek(f, ix * qsz, SEEK_SET));
        }
        for (int i = 0; i < M; i++) {
            if (!op)
                REQ(!fseek(f, i * long(K) * 2, SEEK_SET));
            REQ(fread(inp + i * K, 2, K, f) == K);
        }
        fclose(f);
    }
    const U *materialize(const Slab &b) {
        B *src = live ? db : db + b.at;
        if (live)
            CE(cudaMemcpyAsync(src, tape + b.at, b.size, cudaMemcpyHostToDevice, 0));
        if (!coded)
            return (U *)src;
        int len = b.rows * K;
        if (seven)
            read7<<<(len / 8 + 255) / 256, 256>>>(src, unpack, len);
        else if (fp8)
            from_fp8<<<len / 1024, 256>>>(src, unpack, len, K, lut);
        else
            decode<<<(len / 2 + 255) / 256, 256>>>(src, unpack, len / 2);
        if (b.exception_count)
            correct<<<(b.exception_count + 255) / 256, 256>>>((const uint2 *)(src + 8192 + len * 3 / 2),
                                                              unpack, b.exception_count);
        CE(cudaGetLastError());
        return unpack;
    }
    void execute() {
        if (method == 0) {
            mul(dq, (U *)db, op ? logits : out, N, K, K, N, false, false);
            if (op) {
                soft<<<M, 256>>>(logits, p, N, op == 2);
                mul(p, (U *)db, out, K, N, N, K, true, false);
            }
            return;
        }
        int j = 0;
        for (int z = 0; z < N; z += chunkRows) {
            const U *mat = materialize(blocks[j++]);
            mul(dq, mat, (op ? logits : out) + z, chunkRows, K, K, N, false, false);
        }
        if (op) {
            j = 0;
            soft<<<M, 256>>>(logits, p, N, op == 2);
            for (int z = 0; z < N; z += chunkRows) {
                const U *mat = materialize(blocks[j++]);
                mul(p + z, mat, out, K, chunkRows, N, K, true, z != 0);
            }
        }
    }

    cudaStream_t copies;
    cudaEvent_t copied[2], consumed[2];
    void pipe() {
        int blockID = 0;
        size_t pitch = (largest + 255) / 256 * 256;
        CE(cudaStreamWaitEvent(copies, begin, 0));
        for (int pass = 0; pass < passes; pass++) {
            if (pass == 1)
                soft<<<M, 256>>>(logits, p, N, op == 2);
            for (int z = 0; z < N; z += chunkRows) {
                const Slab &b = blocks[blockID % blocks.size()];
                int slot = (blockID % blocks.size()) % 2;
                B *src = db + pitch * slot;
                if (pass == 0 || blocks.size() > 2) {
                    if (blockID >= 2)
                        CE(cudaStreamWaitEvent(copies, consumed[slot], 0));
                    CE(cudaMemcpyAsync(src, tape + b.at, b.size, cudaMemcpyHostToDevice, copies));
                    CE(cudaEventRecord(copied[slot], copies));
                    CE(cudaStreamWaitEvent(0, copied[slot], 0));
                }
                const U *matrix = (U *)src;
                if (coded) {
                    int len = chunkRows * K;
                    if (seven)
                        read7<<<(len / 8 + 255) / 256, 256>>>(src, unpack, len);
                    else if (fp8)
                        from_fp8<<<len / 1024, 256>>>(src, unpack, len, K, lut);
                    else
                        decode<<<(len / 2 + 255) / 256, 256>>>(src, unpack, len / 2);
                    if (b.exception_count)
                        correct<<<(b.exception_count + 255) / 256, 256>>>(
                            (const uint2 *)(src + 8192 + len * 3 / 2), unpack, b.exception_count);
                    CE(cudaEventRecord(consumed[slot]));
                    matrix = unpack;
                }
                if (!pass)
                    mul(dq, matrix, (op ? logits : out) + z, chunkRows, K, K, N, false, false);
                else
                    mul(p + z, matrix, out, K, chunkRows, N, K, true, z != 0);
                if (!coded)
                    CE(cudaEventRecord(consumed[slot]));
                blockID++;
            }
        }
    }

    void run2() {
        kind = 2;
        seven = method >= 8;
        fp8 = method == 6 || method == 7;
        REQ(!fp8 || (!op && K == 1536));
        coded = method == 1 || method == 3 || method == 4 || fp8 || seven;
        live = (method >= 2 && method <= 4) || method == 7 || method == 9 || method == 10;
        passes = op ? 2 : 1;
        chunkRows = N;
        while (chunkRows * 2 * K > CHUNK)
            chunkRows /= 2;
        REQ(N % chunkRows == 0);
        CE(cudaSetDevice(0));
        CE(cudaFree(0));
        mark("context");
        qsz = M * K * 2;
        hsz = N * K * 2;
        osz = M * (op ? K : N) * 4;
        lsz = op ? M * N * 4 : 0;
        psz = lsz / 2;
        ws = 4 * MB;
        load();
        bspace = live ? largest : storage;
        size_t padded = (bspace + 255) / 256 * 256 * (live ? 2 : 1);
        size_t scratch = coded ? chunkRows * K * 2 : 0;
        total = ws + qsz + osz + lsz + psz + padded + scratch + (fp8 ? 512 : 0);
        REQ(!live || total <= 64 * MB);
        BE(cublasCreate(&handle));
        CE(cudaMalloc(&gpu, total));
        BE(cublasSetWorkspace(handle, gpu, ws));
        if (fp8)
            init8();
        dq = (U *)(gpu + ws);
        out = (float *)((B *)dq + qsz);
        logits = (float *)((B *)out + osz);
        p = (U *)((B *)logits + lsz);
        db = (B *)p + psz;
        unpack = (U *)(db + padded);
        CE(cudaEventCreate(&begin));
        CE(cudaEventCreate(&end));
        CE(cudaMemcpy(dq, inp, qsz, cudaMemcpyHostToDevice));
        if (!live)
            CE(cudaMemcpy(db, tape, storage, cudaMemcpyHostToDevice));
        // Every decoded word must match the original BF16 input. This is outside timing.
        {
            FILE *f = fopen(op ? "cache.bin" : "w.bin", "rb");
            REQ(f);
            vector<U> a(chunkRows * K), b(chunkRows * K);
            int j = 0;
            for (auto x : blocks) {
                auto dev = materialize(x);
                CE(cudaMemcpy(a.data(), dev, chunkRows * K * 2, cudaMemcpyDeviceToHost));
                read_block(f, b.data(), j++ / (N / chunkRows), x.first, chunkRows);
                REQ(!memcmp(a.data(), b.data(), chunkRows * K * 2));
            }
            fclose(f);
        }
        if (live) {
            CE(cudaStreamCreateWithFlags(&copies, cudaStreamNonBlocking));
            for (int i = 0; i < 2; i++) {
                CE(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming));
                CE(cudaEventCreateWithFlags(&consumed[i], cudaEventDisableTiming));
            }
            CE(cudaEventRecord(begin));
            pipe();
        } else
            execute();
        CE(cudaDeviceSynchronize());
        mark("ready");
        printf("INFO %zu %zu %zu %zu %zu %zu %zu %zu %zu %zu %zu %zu %.5f %.5f %.5f\n", hsz, storage,
               padded, scratch, lsz, psz, qsz, osz, ws, total, exc, blocks.size(), count_ms, sort_ms,
               pack_ms);
        int repeat = live ? 1 : (hsz <= MB ? 24 : hsz <= 16 * MB ? 6 : 2);
        for (int i = -2; i < iters; i++) {
            double t = clock_s();
            CE(cudaEventRecord(begin));
            for (int j = 0; j < repeat; j++) {
                if (live)
                    pipe();
                else
                    execute();
            }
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
        BE(cublasDestroy(handle));
        CE(cudaFree(gpu));
        CE(cudaFreeHost(inp));
        CE(cudaFreeHost(tape));
    }
};
