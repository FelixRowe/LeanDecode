// DeepSeek-shaped dense stress kernel. One physical [L,512] BF16 stream is both K and V.
kernel void dqk_X(global const uchar *w, global const ushort *q, global float *y, int L) {
    int h = 4 * (get_group_id(0) / L), t = get_group_id(0) % L, j = get_local_id(0);
    local float4 sums[128];
    float4 acc = (float4)(0.0f);
    for (int i = j; i < 512; i += 128) {
        float k = rd_X(w, t * 512 + i);
        float4 v = (float4)(bf(q[h * 512 + i]), bf(q[(h + 1) * 512 + i]), bf(q[(h + 2) * 512 + i]),
                            bf(q[(h + 3) * 512 + i]));
        acc = fma(v, (float4)(k), acc);
    }
    sums[j] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 64; s; s >>= 1) {
        if (j < s)
            sums[j] += sums[j + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (j == 0)
        for (int i = 0; i < 4; i++)
            y[(h + i) * L + t] = sums[0][i] * 0.04419417382415922f;
}
kernel void dav_X(global const uchar *w, global const float *y, global float *tmp, int L) {
    int T = L / 256, g = get_global_id(0), c = g % 512, t = (g / 512) % T, h = 4 * (g / (T * 512));
    float4 acc = (float4)(0.0f);
    for (int i = t * 256; i < (t + 1) * 256; i++) {
        float v = rd_X(w, i * 512 + c);
        float4 p =
            (float4)(y[h * L + i], y[(h + 1) * L + i], y[(h + 2) * L + i], y[(h + 3) * L + i]);
        acc = fma(p, (float4)(v), acc);
    }
    for (int i = 0; i < 4; i++)
        tmp[((h + i) * T + t) * 512 + c] = acc[i];
}
