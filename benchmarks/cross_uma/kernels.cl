// Duplicate the three templates with a different rd() function, no extra unpack kernel.
#pragma OPENCL FP_CONTRACT OFF
inline float bf(ushort v) { return as_float(((uint)v) << 16); }
inline float rd0(global const uchar *w, uint i) { return bf(((global const ushort *)w)[i]); }
inline float rd1(global const uchar *w, uint i) {
    uint off = ((global const uint *)w)[i >> 16];
    i &= 65535;
    global const uchar *b = w + (off & 0x7fffffff);
    if (off >> 31)
        return bf(((global const ushort *)b)[i]);
    uint code = (uint)b[8192 + i] | (((b[8192 + 65536 + (i >> 1)] >> ((i & 1) * 4)) & 15) << 8);
    return bf(((global const ushort *)b)[code]);
}
inline float reduce_add(local float *t, int j, float s) {
    t[j] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r = 64; r; r >>= 1) {
        if (j < r)
            t[j] += t[j + r];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return t[0];
}
kernel void sm(global float *scores, int L) {
    local float t[128];
    int j = get_local_id(0);
    global float *y = scores + get_group_id(0) * L;
    float top = -INFINITY;
    for (int i = j; i < L; i += 128)
        top = fmax(top, y[i]);
    t[j] = top;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int r = 64; r; r >>= 1) {
        if (j < r)
            t[j] = fmax(t[j], t[j + r]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    top = t[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float s = 0;
    for (int i = j; i < L; i += 128) {
        float e = exp(y[i] - top);
        y[i] = e;
        s += e;
    }
    float z = reduce_add(t, j, s);
    for (int i = j; i < L; i += 128)
        y[i] = y[i] / z;
}
kernel void merge(global const float *tmp, global float *out, int L) {
    int h = get_group_id(0), c = get_local_id(0);
    float s = 0;
    int T = L / 256;
    for (int i = 0; i < T; i++)
        s += tmp[(h * T + i) * 128 + c];
    out[h * 128 + c] = s;
}
// TEMPLATE
kernel void gem_X(global const uchar *w, global const ushort *x, global float *y, int H) {
    local float t[128];
    int r = get_group_id(0), j = get_local_id(0);
    float s = 0;
    for (int i = j; i < H; i += 128)
        s = fma(rd_X(w, r * H + i), bf(x[i]), s);
    float z = reduce_add(t, j, s);
    if (j == 0)
        y[r] = z;
}
kernel void qk_X(global const uchar *w, global const ushort *q, global float *y, int L) {
    int g = get_global_id(0), t = g % L, h = 4 * (g / L);
    float4 acc = (float4)(0.0f);
    for (int i = 0; i < 128; i++) {
        float k = rd_X(w, i * L + t);
        float4 v = (float4)(bf(q[h * 128 + i]), bf(q[(h + 1) * 128 + i]), bf(q[(h + 2) * 128 + i]),
                            bf(q[(h + 3) * 128 + i]));
        acc = fma(v, (float4)(k), acc);
    }
    for (int i = 0; i < 4; i++)
        y[(h + i) * L + t] = acc[i] * 0.08838834764831844f;
}
kernel void av_X(global const uchar *w, global const float *y, global float *tmp, int L) {
    int T = L / 256, t = get_group_id(0) % T, h = 4 * (get_group_id(0) / T), j = get_local_id(0);
    float4 acc = (float4)(0.0f);
    for (int i = t * 256; i < (t + 1) * 256; i++) {
        float v = rd_X(w, (L + i) * 128 + j);
        float4 p =
            (float4)(y[h * L + i], y[(h + 1) * L + i], y[(h + 2) * L + i], y[(h + 3) * L + i]);
        acc = fma(p, (float4)(v), acc);
    }
    for (int i = 0; i < 4; i++)
        tmp[((h + i) * T + t) * 128 + j] = acc[i];
}
