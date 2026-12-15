#define main original_cpu_main
#include "cross.cpp"
#undef main
constexpr int K = 1536, R = 1024, L = R * K, T = L / 256;
struct Slab {
    Bytes data;
    int ne;
};
Slab slabs[4];
Bytes raw8, scales;
alignas(64) U table[256];
static void pack7(Slab &s, const U *w) {
    vector<int> freq(65536);
    V ids;
    for (int i = 0; i < L; i++)
        if (!freq[w[i]]++)
            ids.push_back(w[i]);
    sort(ids.begin(), ids.end(),
         [&](U a, U b) { return freq[a] == freq[b] ? a < b : freq[a] > freq[b]; });
    ok(ids.size() >= 127,
       "Expected the DeepSeek layer-7 sample with at least 127 distinct values per slab");
    Bytes index(65536, 127);
    int count = L;
    for (int i = 0; i < 127; i++) {
        index[ids[i]] = i;
        count -= freq[ids[i]];
    }
    s.ne = count;
    s.data.assign(256 + T * 4 + 224 * T + 2 * (count + (count & 1)), 0);
    memcpy(s.data.data(), ids.data(), 254);
    auto prefix = (I *)(s.data.data() + 256);
    auto codes = (Byte *)(prefix + T);
    auto ex = (U *)(codes + T * 224);
    int e = 0;
    for (int j = 0; j < T; j++) {
        prefix[j] = e;
        Byte x[256];
        for (int i = 0; i < 256; i++) {
            U v = w[j * 256 + i];
            x[i] = index[v];
            if (x[i] == 127)
                ex[e++] = v;
        }
        for (int h = 0; h < 7; h++)
            for (int l = 0; l < 32; l++)
                codes[224 * j + 32 * h + l] = Byte(x[32 * h + l] | (((x[224 + l] >> h) & 1) << 7));
    }
    ok(e == count, "escape count");
}
static inline __attribute__((always_inline)) __m512i lookup(const U *t, __m512i idx) {
    auto a = _mm512_permutex2var_epi16(_mm512_loadu_si512(t), idx, _mm512_loadu_si512(t + 32));
    auto b = _mm512_permutex2var_epi16(_mm512_loadu_si512(t + 64), idx, _mm512_loadu_si512(t + 96));
    return _mm512_mask_blend_epi16(_mm512_test_epi16_mask(idx, _mm512_set1_epi16(64)), a, b);
}
template <bool seven>
static inline __attribute__((always_inline)) void decode(int row, int k, U *dst) {
    if constexpr (seven) {
        auto dict = (const U *)slabs[row / R].data.data();
        auto prefix = (const I *)(dict + 128);
        auto codes = (const Byte *)(prefix + T);
        int j = ((row % R) * K + k) / 256;
        auto ex = (const U *)(codes + 224 * T) + prefix[j];
        auto last = _mm256_setzero_si256();
#pragma GCC unroll 8
        for (int h = 0; h < 8; h++) {
            auto z = last;
            if (h < 7) {
                auto b = _mm256_loadu_si256((const __m256i *)(codes + 224 * j + 32 * h));
                last = _mm256_or_si256(
                    last, _mm256_srli_epi16(_mm256_and_si256(b, _mm256_set1_epi8(-128)), 7 - h));
                z = _mm256_and_si256(b, _mm256_set1_epi8(127));
            }
            auto ix = _mm512_cvtepu8_epi16(z);
            auto v = lookup(dict, ix);
            auto esc = _mm512_cmpeq_epi16_mask(ix, _mm512_set1_epi16(127));
            if (esc) {
                v = _mm512_mask_expandloadu_epi16(v, esc, ex);
                ex += __builtin_popcount(esc);
            }
            _mm512_store_si512(dst + 32 * h, v);
        }
    } else {
        for (int part = 0; part < 2; part++) {
            int off = k + 128 * part;
            auto delta =
                _mm512_set1_epi16((int(scales[(row / 128) * (K / 128) + off / 128]) - 127) * 128);
#pragma GCC unroll 4
            for (int j = 0; j < 128; j += 32) {
                auto z = _mm256_loadu_si256((const __m256i *)(raw8.data() + row * K + off + j));
                auto ix = _mm512_cvtepu8_epi16(z);
                auto v = _mm512_mask_blend_epi16(_mm512_test_epi16_mask(ix, _mm512_set1_epi16(128)),
                                                 lookup(table, ix), lookup(table + 128, ix));
                auto nonzero = _mm512_test_epi16_mask(ix, _mm512_set1_epi16(127));
                v = _mm512_mask_add_epi16(v, nonzero, v, delta);
                _mm512_store_si512(dst + part * 128 + j, v);
            }
        }
    }
}
template <bool seven, int M> __attribute__((noinline)) void run(const U *x, float *y) {
    for (int n = 0; n < N; n++) {
        constexpr int A = M == 1 ? 4 : 1;
        __m512 sum[M][A] = {};
        for (int k = 0; k < K; k += 256) {
            alignas(64) U w[256];
            decode<seven>(n, k, w);
            for (int i = 0; i < 256; i += 16 * A) {
#pragma GCC unroll 4
                for (int a = 0; a < A; a++) {
                    auto v = expand(w + i + a * 16);
#pragma GCC unroll 16
                    for (int m = 0; m < M; m++)
                        sum[m][a] =
                            _mm512_fmadd_ps(v, expand(x + m * K + k + i + a * 16), sum[m][a]);
                }
            }
        }
        for (int m = 0; m < M; m++) {
            if constexpr (M == 1)
                sum[m][0] = _mm512_add_ps(_mm512_add_ps(sum[m][0], sum[m][1]),
                                          _mm512_add_ps(sum[m][2], sum[m][3]));
            y[m * N + n] = _mm512_reduce_add_ps(sum[m][0]);
        }
    }
}
template <int M> void test(FILE *f) {
    auto x = load<U>("../cross_ds/x.bin", M * K);
    F y(N * M), ref(N * M);
    using Func = void (*)(const U *, float *);
    Func fun[] = {run<false, M>, run<true, M>};
    Data d;
    d.raw = load<U>("../cross_ds/w.bin", N * K);
    Input input;
    input.x = x;
    input.k = K;
    matrix<false, M>(d, input, ref);
    auto verify = [&]() { ok(!memcmp(y.data(), ref.data(), 4 * y.size()), "BF16 reference"); };
    for (int j = 0; j < 2; j++) {
        fun[j](x.data(), y.data());
        verify();
    }
    for (int r = 0; r < 12; r++) {
        for (int j = 0; j < 2; j++) {
            int k = j ^ (r & 1);
            auto c = cycles();
            double a = now();
            fun[k](x.data(), y.data());
            double ms = (now() - a) * 1000;
            auto dc = cycles() - c;
            verify();
            fprintf(f, "%d,%d,%d,%s,%.8f,%llu,1\n", M, r, j, k ? "index7" : "fp8", ms, dc);
        }
        Sleep(8);
    }
}
int main() {
    ok(SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS), "priority");
    ok(SetThreadAffinityMask(GetCurrentThread(), 16) != 0, "pin");
    raw8 = load<Byte>("../cross_ds/w.fp8.bin", N * K);
    scales = load<Byte>("../cross_ds/w.scale.bin", N * K / 16384);
    auto w = load<U>("../cross_ds/w.bin", N * K);
    for (int i = 0; i < 256; i++) {
        int e = i >> 3 & 15, m = i & 7;
        float x = ldexpf(float(e ? 8 + m : m), e ? e - 10 : -9);
        table[i] = bf(i & 128 ? -x : x);
    }
    auto f = fopen("seven_blocks.csv", "w");
    ok(f, "blocks");
    fprintf(f, "slab,fp8_bytes,scale_bytes,dict_bytes,prefix_bytes,index_bytes,exceptions,"
               "exception_bytes,pad_bytes,index7_total,pack_ms\n");
    for (int i = 0; i < 4; i++) {
        auto t = now();
        pack7(slabs[i], w.data() + L * i);
        double ms = (now() - t) * 1000;
        int e = slabs[i].ne;
        fprintf(f, "%d,%d,%d,256,%d,%d,%d,%d,%d,%zu,%.8f\n", i, L, L / 16384, T * 4, T * 224, e,
                e * 2, (e & 1) * 2, slabs[i].data.size(), ms);
    }
    fclose(f);
    for (int n = 0; n < N; n++)
        for (int k = 0; k < K; k += 256) {
            alignas(64) U a[256], b[256];
            decode<false>(n, k, a);
            decode<true>(n, k, b);
            ok(!memcmp(a, w.data() + n * K + k, 512) && !memcmp(a, b, 512), "all weights");
        }
    f = fopen("seven_timings.csv", "w");
    ok(f, "timings");
    fprintf(f, "M,round,position,method,ms,thread_cycles,bitwise_ok\n");
    test<1>(f);
    test<16>(f);
    fclose(f);
    return 0;
}
