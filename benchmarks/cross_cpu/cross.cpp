#define _WIN32_WINNT 0x0601
#define NOMINMAX
#include <cstdint>
#include <cstdlib>
#include <windows.h>
#include <psapi.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include <numeric>
#include <fcntl.h>
#include <io.h>
using namespace std;
using U = uint16_t;
using I = uint32_t;
using Byte = uint8_t;
using V = vector<U>;
using F = vector<float>;
using Bytes = vector<Byte>;
constexpr int B = 2097152, D = 128, N = 4096, DC = 4095;
static void ok(bool a, const char *m) {
    if (!a) {
        fprintf(stderr, "FAIL %s\n", m);
        exit(3);
    }
}
double now() {
    return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}
ULONG64 cycles() {
    ULONG64 a = 0;
    QueryThreadCycleTime(GetCurrentThread(), &a);
    return a;
}
float fp(U x) {
    I a = I(x) << 16;
    float v;
    memcpy(&v, &a, 4);
    return v;
}
U bf(float f) {
    I a;
    memcpy(&a, &f, 4);
    return U((a + 32767 + ((a >> 16) & 1)) >> 16);
}
#define require ok
#include "../large_attn/sm.inc"
#undef require
template <class T> vector<T> load(string path, int n, int start = 0) {
    ifstream f(path, ios::binary);
    f.seekg(size_t(start) * sizeof(T));
    vector<T> v(n);
    ok(bool(f.read((char *)v.data(), size_t(n) * sizeof(T))), "read");
    return v;
}
static void encode(string path, int total, bool kv, int kd) {
    ifstream f(path, ios::binary);
    ofstream file("packed.tmp", ios::binary);
    vector<int> freq(65536);
    V rank(65536), map(65536), dict(4096), raw(B), ex[2];
    Bytes codes(B * 3 / 2);
    for (int start = 0; start < total; start += B) {
        int n = min(B, total - start);
        ok(bool(f.read((char *)raw.data(), 2 * n)), "encode read");
        auto t = now();
        fill(freq.begin(), freq.end(), 0);
        for (int i = 0; i < n; i++)
            freq[raw[i]]++;
        iota(rank.begin(), rank.end(), 0);
        partial_sort(rank.begin(), rank.begin() + DC, rank.end(),
                     [&](U a, U b) { return freq[a] == freq[b] ? a < b : freq[a] > freq[b]; });
        fill(map.begin(), map.end(), DC);
        for (int i = 0; i < DC; i++) {
            dict[i] = rank[i];
            map[rank[i]] = i;
        }
        ex[0].clear();
        ex[1].clear();
        for (int i = 0; i < n; i += 16) {
            Byte *dst = codes.data() + i * 3 / 2;
            for (int j = 0; j < 16; j++) {
                U v = raw[i + j], c = map[v];
                dst[j] = Byte(c);
                if (j & 1)
                    dst[16 + j / 2] |= Byte((c >> 8) << 4);
                else
                    dst[16 + j / 2] = Byte(c >> 8);
                if (c == DC)
                    ex[kv && ((start + i) % (kd + D) >= kd)].push_back(v);
            }
        }
        I cnt[2] = {I(ex[0].size()), I(ex[1].size())};
        auto ms = 1000 * (now() - t);
        file.write((char *)cnt, 8);
        file.write((char *)dict.data(), 8192);
        file.write((char *)codes.data(), 3 * n / 2);
        for (int k = 0; k < 2; k++)
            if (cnt[k])
                file.write((char *)ex[k].data(), 2 * cnt[k]);
        printf("%d,%d,%d,%u,%u,%.8f\n", start / B, n,
               int(count_if(freq.begin(), freq.end(), [](int x) { return x > 0; })), cnt[0], cnt[1],
               ms);
    }
    file.close();
    ok(bool(file), "packed output");
}
struct Data {
    V raw;
    Bytes packed;
    int total;
};
static inline __m512 expand(const U *v) {
    return _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)v)), 16));
}
template <bool codec> struct Reader {
    const Data &data;
    const Byte *next;
    const Byte *codes = nullptr;
    const U *dict = nullptr;
    const U *ex = nullptr;
    int side, stop = 0, start = 0;
    Reader(const Data &d, int s = 0) : data(d), next(d.packed.data()), side(s) {}
    __attribute__((noinline)) void advance() {
        start = stop;
        stop = min(start + B, data.total);
        I cnt[2];
        memcpy(cnt, next, 8);
        dict = (const U *)(next + 8);
        codes = next + 8200;
        auto e = codes + 3 * (stop - start) / 2;
        ex = (const U *)e + (side ? cnt[0] : 0);
        next = e + 2 * (cnt[0] + cnt[1]);
    }
    inline __attribute__((always_inline)) __m512 at(int i) {
        if constexpr (!codec)
            return expand(data.raw.data() + i);
        if (__builtin_expect(i >= stop, 0))
            advance();
        const Byte *src = codes + 3 * (i - start) / 2;
        auto lo = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)src));
        auto b = _mm_loadl_epi64((const __m128i *)(src + 16));
        auto hi = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(b, b));
        hi = _mm512_srlv_epi32(hi, _mm512_set1_epi64(4LL << 32));
        auto idx = _mm512_or_si512(
            lo, _mm512_and_si512(_mm512_slli_epi32(hi, 8), _mm512_set1_epi32(0xf00)));
        auto esc = _mm512_cmpeq_epi32_mask(idx, _mm512_set1_epi32(4095));
        // 32-bit loads at two-byte offsets. Index 4094 safely reads the padding word.
        auto v = _mm512_mask_i32gather_epi32(_mm512_setzero_si512(), ~esc, idx, dict, 2);
        if (__builtin_expect(esc != 0, 0)) {
            auto z = _mm256_maskz_expandloadu_epi16(esc, ex);
            ex += __builtin_popcount(esc);
            v = _mm512_mask_mov_epi32(v, esc, _mm512_cvtepu16_epi32(z));
        }
        return _mm512_castsi512_ps(_mm512_slli_epi32(v, 16));
    }
};
static void check(const Data &d, bool kv, int kd) {
    for (int side = 0; side <= (kv ? 1 : 0); side++) {
        Reader<true> r(d, side);
        for (int i = 0; i < d.total; i += 16) {
            if (kv && int(i % (kd + D) >= kd) != side)
                continue;
            auto a = _mm512_castps_si512(r.at(i)),
                 b = _mm512_castps_si512(expand(d.raw.data() + i));
            ok(_mm512_cmpeq_epi32_mask(a, b) == 65535, "all BF16 values");
        }
    }
}
struct Input {
    int m, k, n;
    V x;
    F prob;
};
template <bool codec, int M> __attribute__((noinline)) void matrix(const Data &d, Input &in, F &y) {
    Reader<codec> r(d);
    int k = in.k;
    for (int row = 0; row < N; row++) {
        constexpr int VEC = M == 1 ? 4 : 1;
        __m512 acc[M][VEC] = {};
        for (int j = 0; j < k; j += 16 * VEC) {
#pragma GCC unroll 4
            for (int a = 0; a < VEC; a++) {
                auto v = r.at(row * k + j + 16 * a);
#pragma GCC unroll 16
                for (int m = 0; m < M; m++)
                    acc[m][a] =
                        _mm512_fmadd_ps(v, expand(in.x.data() + m * k + j + 16 * a), acc[m][a]);
            }
        }
        for (int m = 0; m < M; m++) {
            if constexpr (M == 1)
                acc[m][0] = _mm512_add_ps(_mm512_add_ps(acc[m][0], acc[m][1]),
                                          _mm512_add_ps(acc[m][2], acc[m][3]));
            y[m * N + row] = _mm512_reduce_add_ps(acc[m][0]);
        }
    }
}
template <bool codec, int G, int KD = D, int VD = D, bool Shared = false>
__attribute__((noinline)) void attention(const Data &d, Input &in, F &y) {
    static_assert(KD % 16 == 0 && VD % 128 == 0 && (!Shared || KD == VD));
    constexpr int step = Shared ? KD : KD + VD;
    Reader<codec> key(d), val(d, Shared ? 0 : 1);
    int n = in.n;
    auto p = in.prob.data();
    alignas(64) __m512 q[G][KD / 16];
    for (int h = 0; h < G; h++)
        for (int j = 0; j < KD / 16; j++)
            q[h][j] = expand(in.x.data() + h * KD + j * 16);
    for (int s = 0; s < n; s++) {
        __m512 a[G] = {};
        for (int j = 0; j < KD / 16; j++) {
            auto v = key.at(s * step + 16 * j);
#pragma GCC unroll 16
            for (int h = 0; h < G; h++)
                a[h] = _mm512_fmadd_ps(v, q[h][j], a[h]);
        }
        for (int h = 0; h < G; h++)
            p[h * n + s] = _mm512_reduce_add_ps(a[h]) * float(1. / sqrt(double(KD)));
    }
    for (int h = 0; h < G; h++)
        normalize<false, false>(p + h * n, n);
    fill(y.begin(), y.end(), 0.f);
    for (int s = 0; s < n; s++)
        for (int off = 0; off < VD; off += 128) {
            __m512 v[8];
            for (int j = 0; j < 8; j++)
                v[j] = val.at(s * step + (Shared ? 0 : KD) + off + 16 * j);
            for (int h = 0; h < G; h++) {
                auto c = _mm512_set1_ps(p[h * n + s]);
#pragma GCC unroll 8
                for (int j = 0; j < 8; j++) {
                    auto out = y.data() + h * VD + off + j * 16;
                    _mm512_storeu_ps(out, _mm512_fmadd_ps(v[j], c, _mm512_loadu_ps(out)));
                }
            }
        }
}
static PROCESS_MEMORY_COUNTERS_EX mem() {
    PROCESS_MEMORY_COUNTERS_EX a{};
    a.cb = sizeof(a);
    ok(GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&a, sizeof(a)),
       "PSAPI");
    return a;
}
using Fn = void (*)(const Data &, Input &, F &);
int main(int argc, char **argv) {
    ok(SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS), "priority");
    ok(SetThreadAffinityMask(GetCurrentThread(), 16) != 0, "pin");
    ok(argc == 8, "cross.exe model H heads mat|gqa|shared M|length action packedSize");
    string path = "../cross_" + string(argv[1]) + "/";
    int H = atoi(argv[2]), G = atoi(argv[3]), L = atoi(argv[5]), action = atoi(argv[6]),
        sz = atoi(argv[7]);
    bool shared = string(argv[4]) == "shared", kv = shared || string(argv[4]) == "gqa";
    int kd = shared ? 512 : 128, vd = shared ? 512 : 128;
    ok(!kv || (shared ? G == 8 : G == 12 || G == 16), "head count");
    int total = kv ? L * (shared ? kd : kd + vd) : N * H;
    auto source = path + (kv ? "cache.bin" : "w.bin");
    if (action == 0) {
        encode(source, total, kv && !shared, kd);
        return 0;
    }
    auto first = mem();
    Data d;
    d.total = total;
    if (action != 2)
        d.raw = load<U>(source, total);
    if (action != 1)
        d.packed = load<Byte>("packed.tmp", sz);
    if (action == 3)
        check(d, kv && !shared, kd);
    Input in{};
    in.k = H;
    in.m = L;
    in.n = L;
    int idx = L == 2048 ? 0 : L == 8192 ? 1 : L == 32768 ? 2 : 3;
    in.x = kv ? load<U>(path + "dec.bin", G * kd, idx * G * kd) : load<U>(path + "x.bin", L * H);
    if (kv)
        in.prob.resize(G * L);
    F y(kv ? G * vd : L * N);
    Fn funcs[] = {kv ? (G == 16 ? attention<false, 16> : attention<false, 12>)
                     : (L == 1 ? matrix<false, 1> : matrix<false, 16>),
                  kv ? (G == 16 ? attention<true, 16> : attention<true, 12>)
                     : (L == 1 ? matrix<true, 1> : matrix<true, 16>)};
    if (shared) {
        funcs[0] = attention<false, 8, 512, 512, true>;
        funcs[1] = attention<true, 8, 512, 512, true>;
    }
    if (action != 3) {
        funcs[action - 1](d, in, y);
        for (float v : y)
            ok(isfinite(v), "finite");
        auto a = mem();
        _setmode(_fileno(stdout), _O_BINARY);
        printf("%zu,%zu,%zu,%zu,%zu,%zu\n", first.WorkingSetSize, first.PrivateUsage,
               a.WorkingSetSize, a.PrivateUsage, a.PeakWorkingSetSize, a.PeakPagefileUsage);
        fwrite(y.data(), 4, y.size(), stdout);
        return 0;
    }
    funcs[0](d, in, y);
    F ref = y;
    funcs[1](d, in, y);
    ok(!memcmp(ref.data(), y.data(), y.size() * 4), "warmup");
    for (int r = 0; r < 6; r++) {
        for (int j = 0; j < 2; j++) {
            int k = j ^ (r & 1);
            auto c = cycles();
            double st = now();
            funcs[k](d, in, y);
            double ms = 1000 * (now() - st);
            auto dt = cycles() - c;
            ok(!memcmp(ref.data(), y.data(), y.size() * 4), "pair");
            printf("%d,%d,%d,%.8f,%llu\n", r, j, k, ms, dt);
        }
        Sleep(15);
    }
    return 0;
}
