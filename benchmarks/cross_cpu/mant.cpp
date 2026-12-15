#define main cross_main
#include "cross.cpp"
#undef main
#include <memory>

struct alignas(64) Table {
    U values[128 * 128];
};
static_assert(sizeof(Table) == 32768);
static unique_ptr<Table> tab;
static inline __attribute__((always_inline)) __m512i bits(const U *w) {
    return _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)w));
}
static inline __attribute__((always_inline)) __m512 product(__m512i a, __m512i b) {
    auto lo = _mm512_set1_epi32(127);
    auto index =
        _mm512_or_si512(_mm512_and_si512(a, lo), _mm512_slli_epi32(_mm512_and_si512(b, lo), 7));
    auto pair = _mm512_i32gather_epi32(_mm512_srli_epi32(index, 1), tab->values, 4);
    auto odd = _mm512_slli_epi32(_mm512_and_si512(a, _mm512_set1_epi32(1)), 4);
    auto increment = _mm512_slli_epi32(
        _mm512_and_si512(_mm512_srlv_epi32(pair, odd), _mm512_set1_epi32(65535)), 8);
    auto mask = _mm512_set1_epi32(0xff80);
    auto exp = _mm512_add_epi32(_mm512_and_si512(a, mask), _mm512_and_si512(b, mask));
    auto base = _mm512_slli_epi32(_mm512_sub_epi32(exp, _mm512_set1_epi32(0x3f80)), 16);
    auto sign = _mm512_and_si512(_mm512_slli_epi32(_mm512_xor_si512(a, b), 16),
                                 _mm512_set1_epi32(int(0x80000000u)));
    auto nonzero = _mm512_cmpneq_epi32_mask(_mm512_and_si512(a, _mm512_set1_epi32(32767)),
                                            _mm512_setzero_si512()) &
                   _mm512_cmpneq_epi32_mask(_mm512_and_si512(b, _mm512_set1_epi32(32767)),
                                            _mm512_setzero_si512());
    return _mm512_castsi512_ps(_mm512_mask_add_epi32(sign, nonzero, base, increment));
}
static void init() {
    tab = make_unique<Table>();
    for (int i = 0; i < 128; i++)
        for (int j = 0; j < 128; j++) {
            int p = (128 + i) * (128 + j);
            tab->values[i * 128 + j] = U(p >= 32768 ? p : 2 * (p - 16384));
        }
    for (int i = 0; i < 130; i++)
        for (int j = 0; j <= 128; j += 16) {
            U b = U((i >= 128 ? 0 : 0x3f80 + i) | ((i & 1) << 15)), a[16];
            float out[16];
            for (int k = 0; k < 16; k++)
                a[k] = U((j == 128 ? 0 : 0x3780 + j + k) | ((k & 1) << 15));
            _mm512_storeu_ps(out, product(bits(a), _mm512_set1_epi32(b)));
            for (int k = 0; k < 16; k++) {
                float y = fp(a[k]) * fp(b);
                ok(!memcmp(out + k, &y, 4), "mant self-test");
            }
        }
}
struct Range {
    int lo = 255, hi = 0;
    void visit(U v) {
        if (!(v & 32767))
            return;
        int e = (v >> 7) & 255;
        ok(e > 0 && e < 255, "normal operands or signed zeros");
        lo = min(lo, e);
        hi = max(hi, e);
    }
};
static void guard(const Data &d, const Input &in) {
    Range a, b;
    for (U v : d.raw)
        a.visit(v);
    for (U v : in.x)
        b.visit(v);
    for (float v : in.prob) {
        I f;
        memcpy(&f, &v, 4);
        ok(!(f & 65535), "BF16 probability");
        b.visit(U(f >> 16));
    }
    ok(a.lo + b.lo >= 128 && a.hi + b.hi <= 380, "normal product range");
}
template <int M> __attribute__((noinline)) void mmat(const Data &d, Input &in, F &y) {
    int k = in.k;
    for (int row = 0; row < N; row++) {
        constexpr int VEC = M == 1 ? 4 : 1;
        __m512 acc[M][VEC] = {};
        for (int j = 0; j < k; j += 16 * VEC) {
#pragma GCC unroll 4
            for (int a = 0; a < VEC; a++) {
                auto v = bits(d.raw.data() + row * k + j + 16 * a);
#pragma GCC unroll 16
                for (int m = 0; m < M; m++)
                    acc[m][a] = _mm512_add_ps(acc[m][a],
                                              product(v, bits(in.x.data() + m * k + j + 16 * a)));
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
template <int G, int KD = 128, bool Shared = false>
__attribute__((noinline)) void mattn(const Data &d, Input &in, F &y) {
    constexpr int step = Shared ? KD : 2 * KD;
    int n = in.n;
    auto p = in.prob.data();
    __m512i q[G][KD / 16];
    for (int h = 0; h < G; h++)
        for (int j = 0; j < KD / 16; j++)
            q[h][j] = bits(in.x.data() + h * KD + j * 16);
    for (int s = 0; s < n; s++) {
        __m512 a[G] = {};
        for (int j = 0; j < KD / 16; j++) {
            auto v = bits(d.raw.data() + s * step + 16 * j);
#pragma GCC unroll 16
            for (int h = 0; h < G; h++)
                a[h] = _mm512_add_ps(a[h], product(v, q[h][j]));
        }
        for (int h = 0; h < G; h++)
            p[h * n + s] = _mm512_reduce_add_ps(a[h]) * float(1. / sqrt(double(KD)));
    }
    for (int h = 0; h < G; h++)
        normalize<false, false>(p + h * n, n);
    fill(y.begin(), y.end(), 0.f);
    for (int s = 0; s < n; s++)
        for (int off = 0; off < KD; off += 128) {
            __m512i v[8];
            for (int j = 0; j < 8; j++)
                v[j] = bits(d.raw.data() + s * step + (Shared ? 0 : KD) + off + 16 * j);
            for (int h = 0; h < G; h++) {
                I z;
                memcpy(&z, &p[h * n + s], 4);
                auto c = _mm512_set1_epi32(z >> 16);
#pragma GCC unroll 8
                for (int j = 0; j < 8; j++) {
                    auto out = y.data() + h * KD + off + 16 * j;
                    _mm512_storeu_ps(out, _mm512_add_ps(_mm512_loadu_ps(out), product(v[j], c)));
                }
            }
        }
}
int main(int argc, char **argv) {
    ok(SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS), "priority");
    ok(SetThreadAffinityMask(GetCurrentThread(), 16) != 0, "pin");
    ok(argc == 7, "mant.exe model H heads mat|gqa|shared M|length 1|2|3");
    string path = "../cross_" + string(argv[1]) + "/";
    int H = atoi(argv[2]), G = atoi(argv[3]), L = atoi(argv[5]), action = atoi(argv[6]);
    bool shared = string(argv[4]) == "shared", kv = shared || string(argv[4]) == "gqa";
    int kd = shared ? 512 : 128;
    int total = kv ? L * (shared ? kd : 2 * kd) : N * H;
    auto first = mem();
    Data d;
    d.total = total;
    d.raw = load<U>(path + (kv ? "cache.bin" : "w.bin"), total);
    Input in{};
    in.k = H;
    in.m = L;
    in.n = L;
    int idx = L == 2048 ? 0 : L == 8192 ? 1 : L == 32768 ? 2 : 3;
    in.x = kv ? load<U>(path + "dec.bin", G * kd, idx * G * kd) : load<U>(path + "x.bin", L * H);
    if (kv)
        in.prob.resize(G * L);
    F y(kv ? G * kd : L * N);
    Fn f[] = {kv ? (G == 16 ? attention<false, 16> : attention<false, 12>)
                 : (L == 1 ? matrix<false, 1> : matrix<false, 16>),
              kv ? (G == 16 ? mattn<16> : mattn<12>) : (L == 1 ? mmat<1> : mmat<16>)};
    if (shared) {
        f[0] = attention<false, 8, 512, 512, true>;
        f[1] = mattn<8, 512, true>;
    }
    if (action != 1)
        init();
    if (action != 3) {
        f[action - 1](d, in, y);
        guard(d, in);
        for (float v : y)
            ok(isfinite(v), "finite");
        auto a = mem();
        _setmode(_fileno(stdout), _O_BINARY);
        printf("%zu,%zu,%zu,%zu,%zu,%zu\n", first.WorkingSetSize, first.PrivateUsage,
               a.WorkingSetSize, a.PrivateUsage, a.PeakWorkingSetSize, a.PeakPagefileUsage);
        fwrite(y.data(), 4, y.size(), stdout);
        return 0;
    }
    f[0](d, in, y);
    guard(d, in);
    F ref = y;
    f[1](d, in, y);
    ok(!memcmp(ref.data(), y.data(), y.size() * 4), "warmup");
    for (int r = 0; r < 6; r++) {
        for (int j = 0; j < 2; j++) {
            int k = j ^ (r & 1);
            auto c = cycles();
            double st = now();
            f[k](d, in, y);
            double ms = 1000 * (now() - st);
            auto dt = cycles() - c;
            ok(!memcmp(ref.data(), y.data(), y.size() * 4), "pair");
            printf("%d,%d,%d,%.8f,%llu\n", r, j, k, ms, dt);
        }
        Sleep(15);
    }
}
