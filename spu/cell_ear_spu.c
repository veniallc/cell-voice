/*
 * cell_ear_spu.c - Bare-Metal Cell BE SPE Worker for Whisper-tiny.en (6x SPE = 1 head/SPE!):
 *   - CELL_CMD_GEMM_Q4   : Batched Q4 x Q11 integer mpya/mpyhha GEMM + bias + SIMD GELU
 *   - CELL_CMD_ENC_ATTN  : 6-SPE Online FlashAttention over 1500 audio frames (Q8 K/V)
 *   - CELL_CMD_DEC_ATTN  : 6-SPE Single-Query Self-Attention & Cross-Attention (Q8 K/V)
 *   - CELL_CMD_LM_ARGMAX : 6-SPE 128B-aligned LM head (51,864 vocab) + suppress bitmap argmax
 */
#include "../include/cell_voice_ipc.h"
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <stdint.h>

#define GEMM_W_BYTES   16384u
#define GEMM_MAX_B     8u
#define GEMM_MAX_G     512u   /* 8 * 48 (K=1536) = 384 <= 512 */
#define GEMM_MAX_M_SPE 256u   /* 1536 / 6 = 256 */
#define ATTN_BLK       256u   /* 256 * 64B = 16 KiB K + 16 KiB V (double-buffered = 64 KiB!) */

#define TAG_CTRL 0u
#define TAG_W0   1u
#define TAG_W1   2u
#define TAG_W2   3u
#define TAG_W3   4u
#define TAG_PUT0 5u

static cell_spe_init_t g_init __attribute__((aligned(128)));
static cell_job_t      g_job  __attribute__((aligned(128)));
static cell_spe_stat_t g_stat __attribute__((aligned(128)));
static uint8_t         g_supp[1152u] __attribute__((aligned(128))); /* up to 9216 vocab bits/SPE */

static union {
    struct {
        uint8_t    wbuf[4][GEMM_W_BYTES];                      /* 64 KiB */
        vec_short8 xq[GEMM_MAX_G * 4u];                        /* 32 KiB */
        int32_t    xsum128_i[GEMM_MAX_G];                      /*  2 KiB */
        float      xscale[GEMM_MAX_G];                         /*  2 KiB */
        vec_float4 bias[GEMM_MAX_M_SPE / 4u];                  /*  1 KiB */
        vec_float4 x_tmp[512u];                                /*  8 KiB (2048 floats) */
        vec_float4 y_out[GEMM_MAX_B][GEMM_MAX_M_SPE / 4u];     /*  8 KiB */
    } gemm;                                                    /* Total: 117 KiB */
    struct {
        uint8_t    k_q8[2][ATTN_BLK * 64u];                    /* 32 KiB */
        uint8_t    v_q8[2][ATTN_BLK * 64u];                    /* 32 KiB */
        float      k_sc[2][ATTN_BLK];                          /*  2 KiB */
        float      v_sc[2][ATTN_BLK];                          /*  2 KiB */
        vec_float4 q_blk[4u * 16u];                            /*  1 KiB */
        vec_float4 o_blk[4u * 16u];                            /*  1 KiB */
        float      scores[2][ATTN_BLK + 4u];                   /*  2 KiB */
    } attn;                                                    /* Total: 72 KiB */
} g_ls __attribute__((aligned(128)));

static inline void dma_wait(uint32_t mask) {
    mfc_write_tag_mask(mask);
    mfc_read_tag_status_all();
}

static inline vec_float4 spu_fast_expf(vec_float4 x) {
    const vec_float4 lo    = spu_splats(-87.0f);
    const vec_float4 hi    = spu_splats(88.0f);
    const vec_float4 log2e = spu_splats(1.4426950408889634f);
    const vec_float4 ln2   = spu_splats(0.6931471805599453f);
    const vec_float4 half  = spu_splats(0.5f);
    const vec_float4 nhalf = spu_splats(-0.5f);
    const vec_float4 zero  = spu_splats(0.0f);
    const vec_float4 c1    = spu_splats(1.0f);
    const vec_float4 c2    = spu_splats(0.5f);
    const vec_float4 c3    = spu_splats(0.16666667f);
    const vec_float4 c4    = spu_splats(0.041666668f);
    const vec_float4 c5    = spu_splats(0.008333334f);
    const vec_int4   bias  = spu_splats(127);

    vec_uint4 under = spu_cmpgt(lo, x);
    x = spu_sel(x, lo, under);
    x = spu_sel(x, hi, spu_cmpgt(x, hi));

    vec_float4 fx = spu_mul(x, log2e);
    vec_float4 rnd = spu_sel(nhalf, half, spu_cmpgt(fx, zero));
    vec_int4 k = spu_convts(spu_add(fx, rnd), 0);
    vec_float4 kf = spu_convtf(k, 0);
    vec_float4 r = spu_nmsub(kf, ln2, x);

    vec_float4 p = spu_madd(r, c5, c4);
    p = spu_madd(r, p, c3);
    p = spu_madd(r, p, c2);
    p = spu_madd(r, p, c1);
    p = spu_madd(r, p, c1);

    vec_float4 pow2k = (vec_float4)spu_sl(spu_add(k, bias), 23u);
    vec_float4 res = spu_mul(p, pow2k);
    return spu_sel(res, zero, under);
}

static inline vec_float4 spu_fast_recip(vec_float4 a) {
    vec_float4 y = spu_re(a);
    const vec_float4 one = spu_splats(1.0f);
    y = spu_madd(spu_nmsub(a, y, one), y, y);
    y = spu_madd(spu_nmsub(a, y, one), y, y);
    return y;
}

static inline vec_float4 spu_gelu_tanh(vec_float4 x) {
    const vec_float4 one  = spu_splats(1.0f);
    const vec_float4 two  = spu_splats(2.0f);
    const vec_float4 neg2 = spu_splats(-2.0f);
    const vec_float4 c0   = spu_splats(0.7978845608028654f);
    const vec_float4 c1   = spu_splats(0.044715f);
    const vec_float4 zero = spu_splats(0.0f);
    vec_float4 inner = spu_mul(c0, spu_madd(spu_mul(c1, spu_mul(x, x)), x, x));
    vec_uint4 is_pos = spu_cmpgt(inner, zero);
    vec_float4 arg = spu_sel(spu_mul(two, inner), spu_mul(neg2, inner), is_pos);
    vec_float4 e = spu_fast_expf(arg);
    vec_float4 inv = spu_fast_recip(spu_add(one, e));
    vec_float4 sig = spu_sel(spu_mul(e, inv), inv, is_pos);
    return spu_mul(x, sig);
}

static inline int32_t hsum_i4(vec_int4 v) {
    vec_int4 s1 = spu_add(v, spu_rlqwbyte(v, 8));
    vec_int4 s2 = spu_add(s1, spu_rlqwbyte(s1, 4));
    return spu_extract(s2, 0);
}

static inline float hmax_f4(vec_float4 v) {
    vec_float4 v1 = spu_rlqwbyte(v, 8);
    v = spu_sel(v1, v, spu_cmpgt(v, v1));
    vec_float4 v2 = spu_rlqwbyte(v, 4);
    v = spu_sel(v2, v, spu_cmpgt(v, v2));
    return spu_extract(v, 0);
}

static inline float scalar_fast_expf(float x) {
    return spu_extract(spu_fast_expf(spu_splats(x)), 0);
}

static void quantize_groups(const vec_float4 *src, uint32_t n_groups,
                            vec_short8 *dst_xq, int32_t *dst_xsum128, float *dst_xscale) {
    const vec_uint4  absmask = spu_splats(0x7FFFFFFFu);
    const vec_float4 zero    = spu_splats(0.0f);
    const vec_float4 half    = spu_splats(0.5f);
    const vec_float4 nhalf   = spu_splats(-0.5f);
    const vec_uchar16 pack_s16 = { 2,3,18,19, 6,7,22,23, 10,11,26,27, 14,15,30,31 };

    const vec_float4 *xp = src;
    vec_short8 *qp = dst_xq;
    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        vec_float4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        xp += 8;

        vec_float4 a0 = (vec_float4)spu_and((vec_uint4)x0, absmask);
        vec_float4 a1 = (vec_float4)spu_and((vec_uint4)x1, absmask);
        vec_float4 a2 = (vec_float4)spu_and((vec_uint4)x2, absmask);
        vec_float4 a3 = (vec_float4)spu_and((vec_uint4)x3, absmask);
        vec_float4 a4 = (vec_float4)spu_and((vec_uint4)x4, absmask);
        vec_float4 a5 = (vec_float4)spu_and((vec_uint4)x5, absmask);
        vec_float4 a6 = (vec_float4)spu_and((vec_uint4)x6, absmask);
        vec_float4 a7 = (vec_float4)spu_and((vec_uint4)x7, absmask);

        vec_float4 m0 = spu_sel(a1, a0, spu_cmpgt(a0, a1));
        vec_float4 m1 = spu_sel(a3, a2, spu_cmpgt(a2, a3));
        vec_float4 m2 = spu_sel(a5, a4, spu_cmpgt(a4, a5));
        vec_float4 m3 = spu_sel(a7, a6, spu_cmpgt(a6, a7));
        vec_float4 m4 = spu_sel(m1, m0, spu_cmpgt(m0, m1));
        vec_float4 m5 = spu_sel(m3, m2, spu_cmpgt(m2, m3));
        float max_abs = hmax_f4(spu_sel(m5, m4, spu_cmpgt(m4, m5)));

        float inv = (max_abs > 1e-30f) ? (2047.0f * spu_extract(spu_fast_recip(spu_splats(max_abs)), 0)) : 0.0f;
        dst_xscale[g] = max_abs * (1.0f / 32752.0f);
        vec_float4 vinv = spu_splats(inv);

        vec_float4 f0 = spu_mul(x0, vinv), f1 = spu_mul(x1, vinv);
        vec_float4 f2 = spu_mul(x2, vinv), f3 = spu_mul(x3, vinv);
        vec_float4 f4 = spu_mul(x4, vinv), f5 = spu_mul(x5, vinv);
        vec_float4 f6 = spu_mul(x6, vinv), f7 = spu_mul(x7, vinv);

        vec_int4 q0 = spu_convts(spu_add(f0, spu_sel(nhalf, half, spu_cmpgt(f0, zero))), 0);
        vec_int4 q1 = spu_convts(spu_add(f1, spu_sel(nhalf, half, spu_cmpgt(f1, zero))), 0);
        vec_int4 q2 = spu_convts(spu_add(f2, spu_sel(nhalf, half, spu_cmpgt(f2, zero))), 0);
        vec_int4 q3 = spu_convts(spu_add(f3, spu_sel(nhalf, half, spu_cmpgt(f3, zero))), 0);
        vec_int4 q4 = spu_convts(spu_add(f4, spu_sel(nhalf, half, spu_cmpgt(f4, zero))), 0);
        vec_int4 q5 = spu_convts(spu_add(f5, spu_sel(nhalf, half, spu_cmpgt(f5, zero))), 0);
        vec_int4 q6 = spu_convts(spu_add(f6, spu_sel(nhalf, half, spu_cmpgt(f6, zero))), 0);
        vec_int4 q7 = spu_convts(spu_add(f7, spu_sel(nhalf, half, spu_cmpgt(f7, zero))), 0);

        vec_int4 s0 = spu_add(spu_add(q0, q1), spu_add(q2, q3));
        vec_int4 s1 = spu_add(spu_add(q4, q5), spu_add(q6, q7));
        dst_xsum128[g] = hsum_i4(spu_add(s0, s1)) << 7;

        qp[0] = (vec_short8)spu_shuffle(spu_sl(q0, 4u), spu_sl(q2, 4u), pack_s16);
        qp[1] = (vec_short8)spu_shuffle(spu_sl(q4, 4u), spu_sl(q6, 4u), pack_s16);
        qp[2] = (vec_short8)spu_shuffle(q1, q3, pack_s16);
        qp[3] = (vec_short8)spu_shuffle(q5, q7, pack_s16);
        qp += 4;
    }
}

static inline void gemm_4rows_batch(const vec_uint4 *tile, uint32_t n_groups, uint32_t B,
                                    vec_float4 *acc_out) {
    const vec_uint4 mask0f = spu_splats(0x0F0F0F0Fu);
    const vec_uint4 maskf0 = spu_splats(0xF0F0F0F0u);
    const vec_uint4 vzero  = spu_splats(0u);
    const vec_uchar16 sh_32 = { 0,19, 0,18,  0,23, 0,22,  0,27, 0,26,  0,31, 0,30 };
    const vec_uchar16 sh_10 = { 0,17, 0,16,  0,21, 0,20,  0,25, 0,24,  0,29, 0,28 };
    const vec_uchar16 sh_lo = { 0,1,2,3, 16,17,18,19, 4,5,6,7, 20,21,22,23 };
    const vec_uchar16 sh_hi = { 8,9,10,11, 24,25,26,27, 12,13,14,15, 28,29,30,31 };
    const vec_uchar16 sh_p0 = { 0,1,2,3, 4,5,6,7, 16,17,18,19, 20,21,22,23 };
    const vec_uchar16 sh_p1 = { 8,9,10,11, 12,13,14,15, 24,25,26,27, 28,29,30,31 };

    vec_float4 acc[GEMM_MAX_B];
    for (uint32_t b = 0; b < B; b++) acc[b] = spu_splats(0.0f);
    uint32_t xq_stride = n_groups << 2;

    for (uint32_t g = 0; g < n_groups; g++) {
        vec_float4 scales = (vec_float4)tile[0];
        vec_uint4 pk0 = tile[1], pk1 = tile[2], pk2 = tile[3], pk3 = tile[4];
        tile += 5;

        vec_uint4 lo0 = spu_and(pk0, mask0f), lo1 = spu_and(pk1, mask0f);
        vec_uint4 lo2 = spu_and(pk2, mask0f), lo3 = spu_and(pk3, mask0f);
        vec_uint4 hi0 = spu_and(pk0, maskf0), hi1 = spu_and(pk1, maskf0);
        vec_uint4 hi2 = spu_and(pk2, maskf0), hi3 = spu_and(pk3, maskf0);

        vec_short8 wl0_0 = (vec_short8)spu_shuffle(vzero, lo0, sh_32);
        vec_short8 wl1_0 = (vec_short8)spu_shuffle(vzero, lo1, sh_32);
        vec_short8 wl2_0 = (vec_short8)spu_shuffle(vzero, lo2, sh_32);
        vec_short8 wl3_0 = (vec_short8)spu_shuffle(vzero, lo3, sh_32);
        vec_short8 wl0_1 = (vec_short8)spu_shuffle(vzero, lo0, sh_10);
        vec_short8 wl1_1 = (vec_short8)spu_shuffle(vzero, lo1, sh_10);
        vec_short8 wl2_1 = (vec_short8)spu_shuffle(vzero, lo2, sh_10);
        vec_short8 wl3_1 = (vec_short8)spu_shuffle(vzero, lo3, sh_10);
        vec_short8 wh0_0 = (vec_short8)spu_shuffle(vzero, hi0, sh_32);
        vec_short8 wh1_0 = (vec_short8)spu_shuffle(vzero, hi1, sh_32);
        vec_short8 wh2_0 = (vec_short8)spu_shuffle(vzero, hi2, sh_32);
        vec_short8 wh3_0 = (vec_short8)spu_shuffle(vzero, hi3, sh_32);
        vec_short8 wh0_1 = (vec_short8)spu_shuffle(vzero, hi0, sh_10);
        vec_short8 wh1_1 = (vec_short8)spu_shuffle(vzero, hi1, sh_10);
        vec_short8 wh2_1 = (vec_short8)spu_shuffle(vzero, hi2, sh_10);
        vec_short8 wh3_1 = (vec_short8)spu_shuffle(vzero, hi3, sh_10);

        const vec_short8 *qp = g_ls.gemm.xq + (g << 2);
        const int32_t *sp_sum = g_ls.gemm.xsum128_i + g;
        const float   *sp_sc  = g_ls.gemm.xscale + g;

        for (uint32_t b = 0; b < B; b++) {
            vec_short8 xl0 = qp[0], xl1 = qp[1], xh0 = qp[2], xh1 = qp[3];
            qp += xq_stride;

            vec_int4 a0 = spu_mule(wl0_0, xl0), a1 = spu_mule(wl1_0, xl0);
            vec_int4 a2 = spu_mule(wl2_0, xl0), a3 = spu_mule(wl3_0, xl0);
            vec_int4 b0 = spu_mulo(wl0_0, xl0), b1 = spu_mulo(wl1_0, xl0);
            vec_int4 b2 = spu_mulo(wl2_0, xl0), b3 = spu_mulo(wl3_0, xl0);

            a0 = spu_mhhadd(wl0_1, xl1, a0); a1 = spu_mhhadd(wl1_1, xl1, a1);
            a2 = spu_mhhadd(wl2_1, xl1, a2); a3 = spu_mhhadd(wl3_1, xl1, a3);
            b0 = spu_madd(wl0_1, xl1, b0);   b1 = spu_madd(wl1_1, xl1, b1);
            b2 = spu_madd(wl2_1, xl1, b2);   b3 = spu_madd(wl3_1, xl1, b3);

            a0 = spu_mhhadd(wh0_0, xh0, a0); a1 = spu_mhhadd(wh1_0, xh0, a1);
            a2 = spu_mhhadd(wh2_0, xh0, a2); a3 = spu_mhhadd(wh3_0, xh0, a3);
            b0 = spu_madd(wh0_0, xh0, b0);   b1 = spu_madd(wh1_0, xh0, b1);
            b2 = spu_madd(wh2_0, xh0, b2);   b3 = spu_madd(wh3_0, xh0, b3);

            a0 = spu_mhhadd(wh0_1, xh1, a0); a1 = spu_mhhadd(wh1_1, xh1, a1);
            a2 = spu_mhhadd(wh2_1, xh1, a2); a3 = spu_mhhadd(wh3_1, xh1, a3);
            b0 = spu_madd(wh0_1, xh1, b0);   b1 = spu_madd(wh1_1, xh1, b1);
            b2 = spu_madd(wh2_1, xh1, b2);   b3 = spu_madd(wh3_1, xh1, b3);

            a0 = spu_add(a0, b0); a1 = spu_add(a1, b1);
            a2 = spu_add(a2, b2); a3 = spu_add(a3, b3);

            vec_int4 t0 = spu_shuffle(a0, a1, sh_lo), t1 = spu_shuffle(a0, a1, sh_hi);
            vec_int4 t2 = spu_shuffle(a2, a3, sh_lo), t3 = spu_shuffle(a2, a3, sh_hi);
            vec_int4 c0 = spu_shuffle(t0, t2, sh_p0), c1 = spu_shuffle(t0, t2, sh_p1);
            vec_int4 c2 = spu_shuffle(t1, t3, sh_p0), c3 = spu_shuffle(t1, t3, sh_p1);

            vec_int4 rsum = spu_add(spu_add(c0, c1), spu_add(c2, c3));
            vec_int4 adj_i = spu_sub(rsum, spu_splats(*sp_sum));
            vec_float4 eff_s = spu_mul(scales, spu_splats(*sp_sc));
            acc[b] = spu_madd(spu_convtf(adj_i, 0), eff_s, acc[b]);

            sp_sum += n_groups;
            sp_sc  += n_groups;
        }
    }
    for (uint32_t b = 0; b < B; b++) acc_out[b] = acc[b];
}

static void run_gemm_q4(void) {
    uint32_t M = g_job.M, K = g_job.K;
    uint32_t B_total = g_job.p0, act_flag = g_job.p1, out_stride = g_job.p2;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;
    uint32_t tiles_per_spe = (M >> 2) / g_job.spe_count;
    uint32_t tile_start = g_init.spe_id * tiles_per_spe;

    uint32_t max_b = GEMM_MAX_G / n_groups;
    if (max_b > GEMM_MAX_B) max_b = GEMM_MAX_B;
    if (max_b == 0u) max_b = 1u;

    uint32_t batch_tiles = GEMM_W_BYTES / tile_bytes;
    if ((tile_bytes & 127u) != 0u && batch_tiles >= 4u) batch_tiles &= ~3u;
    if (batch_tiles == 0u) batch_tiles = 1u;
    if (batch_tiles > tiles_per_spe) batch_tiles = tiles_per_spe;

    int has_bias = (g_job.ea_aux0 != 0ULL);
    if (has_bias) {
        mfc_get(g_ls.gemm.bias, g_job.ea_aux0 + (uint64_t)tile_start * 16ULL,
                tiles_per_spe * 16u, TAG_CTRL, 0, 0);
        dma_wait(1u << TAG_CTRL);
    }

    uint64_t ea_w_base = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;

    for (uint32_t b0 = 0; b0 < B_total; b0 += max_b) {
        uint32_t B = B_total - b0;
        if (B > max_b) B = max_b;

        for (uint32_t b = 0; b < B; b++) {
            uint64_t ea_xb = g_job.ea_x + (uint64_t)(b0 + b) * (uint64_t)K * 4ULL;
            mfc_get(g_ls.gemm.x_tmp, ea_xb, K * 4u, TAG_CTRL, 0, 0);
            dma_wait(1u << TAG_CTRL);
            quantize_groups(g_ls.gemm.x_tmp, n_groups,
                            g_ls.gemm.xq + b * (n_groups << 2),
                            g_ls.gemm.xsum128_i + b * n_groups,
                            g_ls.gemm.xscale + b * n_groups);
        }

        uint64_t ea_w = ea_w_base;
        uint32_t rem = tiles_per_spe;
        uint32_t slot_n[4] = {0, 0, 0, 0};
        for (uint32_t s = 0; s < 3u && rem > 0u; s++) {
            uint32_t take = rem > batch_tiles ? batch_tiles : rem;
            mfc_get(g_ls.gemm.wbuf[s], ea_w, take * tile_bytes, TAG_W0 + s, 0, 0);
            ea_w += (uint64_t)take * (uint64_t)tile_bytes;
            rem -= take;
            slot_n[s] = take;
        }

        uint32_t cur = 0, out_t = 0;
        while (slot_n[cur] > 0u) {
            uint32_t cur_n = slot_n[cur];
            slot_n[cur] = 0;
            uint32_t pf = (cur + 3u) & 3u;
            if (rem > 0u) {
                uint32_t take = rem > batch_tiles ? batch_tiles : rem;
                mfc_get(g_ls.gemm.wbuf[pf], ea_w, take * tile_bytes, TAG_W0 + pf, 0, 0);
                ea_w += (uint64_t)take * (uint64_t)tile_bytes;
                rem -= take;
                slot_n[pf] = take;
            }
            dma_wait(1u << (TAG_W0 + cur));
            const uint8_t *wp = g_ls.gemm.wbuf[cur];
            for (uint32_t t = 0; t < cur_n; t++) {
                vec_float4 acc[GEMM_MAX_B];
                gemm_4rows_batch((const vec_uint4 *)wp, n_groups, B, acc);
                wp += tile_bytes;
                uint32_t ti = out_t + t;
                if (has_bias) {
                    vec_float4 bv = g_ls.gemm.bias[ti];
                    for (uint32_t b = 0; b < B; b++) acc[b] = spu_add(acc[b], bv);
                }
                if (act_flag == CELL_ACT_GELU_TANH) {
                    for (uint32_t b = 0; b < B; b++) acc[b] = spu_gelu_tanh(acc[b]);
                }
                for (uint32_t b = 0; b < B; b++) g_ls.gemm.y_out[b][ti] = acc[b];
            }
            out_t += cur_n;
            cur = (cur + 1u) & 3u;
        }

        for (uint32_t b = 0; b < B; b++) {
            uint64_t ea_yb = g_job.ea_y + (uint64_t)(b0 + b) * (uint64_t)out_stride * 4ULL
                           + (uint64_t)tile_start * 16ULL;
            mfc_put(g_ls.gemm.y_out[b], ea_yb, tiles_per_spe * 16u, TAG_PUT0, 0, 0);
        }
        dma_wait(1u << TAG_PUT0);
    }
    g_stat.jobs_done++;
}

static void run_lm_argmax(void) {
    uint32_t K = g_job.K;
    uint32_t n_groups = K >> 5;
    uint32_t tile_bytes = n_groups * 80u;

    uint32_t total_tiles = g_job.M >> 2;
    uint32_t total_quads = total_tiles >> 2;
    uint32_t base_q = total_quads / g_job.spe_count;
    uint32_t rem_q  = total_quads % g_job.spe_count;
    uint32_t tiles_per_spe = (base_q + (g_init.spe_id < rem_q ? 1u : 0u)) << 2;
    uint32_t tile_start = (g_init.spe_id * base_q + (g_init.spe_id < rem_q ? g_init.spe_id : rem_q)) << 2;
    if (g_init.spe_id == g_job.spe_count - 1u) tiles_per_spe += (total_tiles & 3u);

    uint32_t batch_tiles = GEMM_W_BYTES / tile_bytes;
    if ((tile_bytes & 127u) != 0u && batch_tiles >= 4u) batch_tiles &= ~3u;
    if (batch_tiles > tiles_per_spe) batch_tiles = tiles_per_spe;

    mfc_get(g_ls.gemm.x_tmp, g_job.ea_x, K * 4u, TAG_CTRL, 0, 0);
    int use_supp = (g_job.ea_aux0 != 0ULL && g_job.p2 != 0u);
    uint32_t supp_bit_base = 0u;
    if (use_supp) {
        uint32_t row_start = tile_start * 4u;
        uint32_t b_start = (row_start >> 3) & ~15u;
        uint32_t b_end = (((row_start + tiles_per_spe * 4u + 7u) >> 3) + 15u) & ~15u;
        uint32_t nbytes = b_end - b_start;
        if (nbytes > sizeof(g_supp)) nbytes = sizeof(g_supp);
        supp_bit_base = row_start - (b_start << 3);
        mfc_get(g_supp, g_job.ea_aux0 + b_start, nbytes, TAG_CTRL, 0, 0);
    }

    uint64_t ea_w = g_job.ea_w + (uint64_t)tile_start * (uint64_t)tile_bytes;
    uint32_t rem = tiles_per_spe;
    uint32_t slot_n[4] = {0, 0, 0, 0};
    for (uint32_t s = 0; s < 3u && rem > 0u; s++) {
        uint32_t take = rem > batch_tiles ? batch_tiles : rem;
        mfc_get(g_ls.gemm.wbuf[s], ea_w, take * tile_bytes, TAG_W0 + s, 0, 0);
        ea_w += (uint64_t)take * (uint64_t)tile_bytes;
        rem -= take;
        slot_n[s] = take;
    }

    dma_wait(1u << TAG_CTRL);
    quantize_groups(g_ls.gemm.x_tmp, n_groups, g_ls.gemm.xq, g_ls.gemm.xsum128_i, g_ls.gemm.xscale);

    uint32_t cur = 0, row_base = tile_start * 4u, bit_pos = supp_bit_base;
    vec_float4 vbest = spu_splats(-1e30f);
    vec_uint4  vidx  = { row_base, row_base + 1u, row_base + 2u, row_base + 3u };
    vec_uint4  vcur  = vidx;
    const vec_uint4 vfour = spu_splats(4u);

    while (slot_n[cur] > 0u) {
        uint32_t cur_n = slot_n[cur];
        slot_n[cur] = 0;
        uint32_t pf = (cur + 3u) & 3u;
        if (rem > 0u) {
            uint32_t take = rem > batch_tiles ? batch_tiles : rem;
            mfc_get(g_ls.gemm.wbuf[pf], ea_w, take * tile_bytes, TAG_W0 + pf, 0, 0);
            ea_w += (uint64_t)take * (uint64_t)tile_bytes;
            rem -= take;
            slot_n[pf] = take;
        }
        dma_wait(1u << (TAG_W0 + cur));
        const uint8_t *wp = g_ls.gemm.wbuf[cur];
        for (uint32_t t = 0; t < cur_n; t++) {
            vec_float4 r;
            gemm_4rows_batch((const vec_uint4 *)wp, n_groups, 1u, &r);
            wp += tile_bytes;
            if (use_supp) {
                uint32_t bits = (g_supp[bit_pos >> 3] >> (bit_pos & 7u)) & 15u;
                if (__builtin_expect(bits != 0u, 0)) {
                    float v0 = (bits & 1u) ? -1e30f : spu_extract(r, 0);
                    float v1 = (bits & 2u) ? -1e30f : spu_extract(r, 1);
                    float v2 = (bits & 4u) ? -1e30f : spu_extract(r, 2);
                    float v3 = (bits & 8u) ? -1e30f : spu_extract(r, 3);
                    vec_float4 rr = { v0, v1, v2, v3 };
                    r = rr;
                }
                bit_pos += 4u;
            }
            vec_uint4 gt = spu_cmpgt(r, vbest);
            vbest = spu_sel(vbest, r, gt);
            vidx  = spu_sel(vidx, vcur, gt);
            vcur  = spu_add(vcur, vfour);
        }
        cur = (cur + 1u) & 3u;
    }

    float best_v = spu_extract(vbest, 0);
    uint32_t best_i = spu_extract(vidx, 0);
    for (int lane = 1; lane < 4; lane++) {
        float v = spu_extract(vbest, lane);
        if (v > best_v) { best_v = v; best_i = spu_extract(vidx, lane); }
    }
    g_stat.best_idx = best_i;
    g_stat.best_val = best_v;
    g_stat.jobs_done++;
}

static void quantize_q64_spu(const vec_float4 *q, vec_short8 *qq_out, int32_t *qsum128_out, float *qscale_out) {
    const vec_uint4  absmask = spu_splats(0x7FFFFFFFu);
    const vec_float4 zero    = spu_splats(0.0f);
    const vec_float4 half    = spu_splats(0.5f);
    const vec_float4 nhalf   = spu_splats(-0.5f);
    const vec_uchar16 pack_s16 = { 2,3,6,7,10,11,14,15, 18,19,22,23,26,27,30,31 };
    vec_float4 mx = zero;
    for (uint32_t j = 0; j < 16u; j++) {
        vec_float4 a = (vec_float4)spu_and((vec_uint4)q[j], absmask);
        mx = spu_sel(mx, a, spu_cmpgt(a, mx));
    }
    float max_abs = hmax_f4(mx);
    float inv = (max_abs > 1e-30f) ? (2047.0f * spu_extract(spu_fast_recip(spu_splats(max_abs)), 0)) : 0.0f;
    *qscale_out = max_abs * (1.0f / 2047.0f) * 0.125f;
    vec_float4 vinv = spu_splats(inv);
    vec_int4 sumv = spu_splats(0);
    for (uint32_t j = 0; j < 8u; j++) {
        vec_float4 f0 = spu_mul(q[2*j], vinv), f1 = spu_mul(q[2*j + 1], vinv);
        vec_int4 i0 = spu_convts(spu_add(f0, spu_sel(nhalf, half, spu_cmpgt(f0, zero))), 0);
        vec_int4 i1 = spu_convts(spu_add(f1, spu_sel(nhalf, half, spu_cmpgt(f1, zero))), 0);
        sumv = spu_add(sumv, spu_add(i0, i1));
        qq_out[j] = (vec_short8)spu_shuffle(i0, i1, pack_s16);
    }
    *qsum128_out = hsum_i4(sumv) << 7;
}

/* Online Q8 FlashAttention for 1 or 2 queries over seq_len (1 head per SPE = all 6 heads in parallel!) */
static void run_q8_attn_queries(uint32_t h, uint32_t q_count, uint32_t seq_len, uint32_t stride_n,
                                uint64_t ea_qh, uint64_t ea_oh) {
    uint64_t ea_k = g_job.ea_x    + (uint64_t)h * (uint64_t)stride_n * 64ULL;
    uint64_t ea_v = g_job.ea_aux0 + (uint64_t)h * (uint64_t)stride_n * 64ULL;
    uint64_t ea_ks = g_job.ea_aux1 + (uint64_t)h * (uint64_t)stride_n * 4ULL;
    uint64_t ea_vs = g_job.ea_aux2 + (uint64_t)h * (uint64_t)stride_n * 4ULL;

    const vec_uint4   vzero  = spu_splats(0u);
    const vec_uchar16 u8_lo8 = { 0,16, 0,17, 0,18, 0,19, 0,20, 0,21, 0,22, 0,23 };
    const vec_uchar16 u8_hi8 = { 0,24, 0,25, 0,26, 0,27, 0,28, 0,29, 0,30, 0,31 };
    const vec_uchar16 u8_w0  = { 0,0,0,16, 0,0,0,17, 0,0,0,18, 0,0,0,19 };
    const vec_uchar16 u8_w1  = { 0,0,0,20, 0,0,0,21, 0,0,0,22, 0,0,0,23 };
    const vec_uchar16 u8_w2  = { 0,0,0,24, 0,0,0,25, 0,0,0,26, 0,0,0,27 };
    const vec_uchar16 u8_w3  = { 0,0,0,28, 0,0,0,29, 0,0,0,30, 0,0,0,31 };

    for (uint32_t q0 = 0; q0 < q_count; q0 += 2u) {
        uint32_t qm = (q0 + 2u <= q_count) ? 2u : 1u;
        mfc_get(g_ls.attn.q_blk, ea_qh + (uint64_t)q0 * 256ULL, qm * 256u, TAG_CTRL, 0, 0);

        uint32_t cur_n = seq_len > ATTN_BLK ? ATTN_BLK : seq_len;
        uint32_t cur_kv_b = (cur_n * 64u + 127u) & ~127u;
        uint32_t cur_sc_b = (cur_n * 4u  + 15u)  & ~15u;
        mfc_get(g_ls.attn.k_q8[0], ea_k,  cur_kv_b, TAG_W0, 0, 0);
        mfc_get(g_ls.attn.v_q8[0], ea_v,  cur_kv_b, TAG_W0, 0, 0);
        mfc_get(g_ls.attn.k_sc[0], ea_ks, cur_sc_b, TAG_W0, 0, 0);
        mfc_get(g_ls.attn.v_sc[0], ea_vs, cur_sc_b, TAG_W0, 0, 0);

        dma_wait(1u << TAG_CTRL);

        vec_short8 qq[2][8] __attribute__((aligned(16)));
        int32_t qsum128[2] = {0, 0};
        float   qscale[2]  = {0.0f, 0.0f};
        for (uint32_t j = 0; j < qm; j++) {
            quantize_q64_spu(g_ls.attn.q_blk + j * 16u, qq[j], &qsum128[j], &qscale[j]);
        }

        float run_max[2] = { -1e30f, -1e30f };
        float run_sum[2] = { 0.0f, 0.0f };
        float run_vbias[2] = { 0.0f, 0.0f };
        for (uint32_t j = 0; j < qm * 16u; j++) g_ls.attn.o_blk[j] = spu_splats(0.0f);

        uint32_t cur = 0, t_done = 0, next_t = cur_n;
        for (;;) {
            uint32_t nxt = cur ^ 1u;
            uint32_t rem = seq_len - next_t;
            uint32_t next_n = 0;
            if (rem > 0u) {
                next_n = rem > ATTN_BLK ? ATTN_BLK : rem;
                uint32_t n_kv_b = (next_n * 64u + 127u) & ~127u;
                uint32_t n_sc_b = (next_n * 4u  + 15u)  & ~15u;
                mfc_get(g_ls.attn.k_q8[nxt], ea_k  + (uint64_t)next_t * 64ULL, n_kv_b, TAG_W0 + nxt, 0, 0);
                mfc_get(g_ls.attn.v_q8[nxt], ea_v  + (uint64_t)next_t * 64ULL, n_kv_b, TAG_W0 + nxt, 0, 0);
                mfc_get(g_ls.attn.k_sc[nxt], ea_ks + (uint64_t)next_t * 4ULL,  n_sc_b, TAG_W0 + nxt, 0, 0);
                mfc_get(g_ls.attn.v_sc[nxt], ea_vs + (uint64_t)next_t * 4ULL,  n_sc_b, TAG_W0 + nxt, 0, 0);
            }
            dma_wait(1u << (TAG_W0 + cur));

            float blk_max[2] = { -1e30f, -1e30f };
            const vec_uint4 *kp = (const vec_uint4 *)g_ls.attn.k_q8[cur];
            const float *ks_p = g_ls.attn.k_sc[cur];

            for (uint32_t b = 0; b < cur_n; b++) {
                vec_short8 k0 = (vec_short8)spu_shuffle(vzero, kp[0], u8_lo8);
                vec_short8 k1 = (vec_short8)spu_shuffle(vzero, kp[0], u8_hi8);
                vec_short8 k2 = (vec_short8)spu_shuffle(vzero, kp[1], u8_lo8);
                vec_short8 k3 = (vec_short8)spu_shuffle(vzero, kp[1], u8_hi8);
                vec_short8 k4 = (vec_short8)spu_shuffle(vzero, kp[2], u8_lo8);
                vec_short8 k5 = (vec_short8)spu_shuffle(vzero, kp[2], u8_hi8);
                vec_short8 k6 = (vec_short8)spu_shuffle(vzero, kp[3], u8_lo8);
                vec_short8 k7 = (vec_short8)spu_shuffle(vzero, kp[3], u8_hi8);
                kp += 4;
                float ks = ks_p[b];

                vec_int4 a0 = spu_mule(qq[0][0], k0), a1 = spu_mulo(qq[0][0], k0);
                a0 = spu_mhhadd(qq[0][1], k1, a0); a1 = spu_madd(qq[0][1], k1, a1);
                a0 = spu_mhhadd(qq[0][2], k2, a0); a1 = spu_madd(qq[0][2], k2, a1);
                a0 = spu_mhhadd(qq[0][3], k3, a0); a1 = spu_madd(qq[0][3], k3, a1);
                a0 = spu_mhhadd(qq[0][4], k4, a0); a1 = spu_madd(qq[0][4], k4, a1);
                a0 = spu_mhhadd(qq[0][5], k5, a0); a1 = spu_madd(qq[0][5], k5, a1);
                a0 = spu_mhhadd(qq[0][6], k6, a0); a1 = spu_madd(qq[0][6], k6, a1);
                a0 = spu_mhhadd(qq[0][7], k7, a0); a1 = spu_madd(qq[0][7], k7, a1);
                float sa = (float)(hsum_i4(spu_add(a0, a1)) - qsum128[0]) * (qscale[0] * ks);
                g_ls.attn.scores[0][b] = sa;
                if (sa > blk_max[0]) blk_max[0] = sa;

                if (qm == 2u) {
                    vec_int4 b0 = spu_mule(qq[1][0], k0), b1 = spu_mulo(qq[1][0], k0);
                    b0 = spu_mhhadd(qq[1][1], k1, b0); b1 = spu_madd(qq[1][1], k1, b1);
                    b0 = spu_mhhadd(qq[1][2], k2, b0); b1 = spu_madd(qq[1][2], k2, b1);
                    b0 = spu_mhhadd(qq[1][3], k3, b0); b1 = spu_madd(qq[1][3], k3, b1);
                    b0 = spu_mhhadd(qq[1][4], k4, b0); b1 = spu_madd(qq[1][4], k4, b1);
                    b0 = spu_mhhadd(qq[1][5], k5, b0); b1 = spu_madd(qq[1][5], k5, b1);
                    b0 = spu_mhhadd(qq[1][6], k6, b0); b1 = spu_madd(qq[1][6], k6, b1);
                    b0 = spu_mhhadd(qq[1][7], k7, b0); b1 = spu_madd(qq[1][7], k7, b1);
                    float sb = (float)(hsum_i4(spu_add(b0, b1)) - qsum128[1]) * (qscale[1] * ks);
                    g_ls.attn.scores[1][b] = sb;
                    if (sb > blk_max[1]) blk_max[1] = sb;
                }
            }

            for (uint32_t j = 0; j < qm; j++) {
                float nm = blk_max[j] > run_max[j] ? blk_max[j] : run_max[j];
                vec_float4 *ov = g_ls.attn.o_blk + j * 16u;
                if (t_done > 0u && nm > run_max[j]) {
                    float alpha = scalar_fast_expf(run_max[j] - nm);
                    vec_float4 va = spu_splats(alpha);
                    run_sum[j] *= alpha;
                    run_vbias[j] *= alpha;
                    for (uint32_t c = 0; c < 16u; c++) ov[c] = spu_mul(ov[c], va);
                }
                run_max[j] = nm;
                uint32_t n4 = (cur_n + 3u) & ~3u;
                for (uint32_t b = cur_n; b < n4; b++) g_ls.attn.scores[j][b] = -100.0f;
                vec_float4 vmax = spu_splats(nm);
                vec_float4 *sp = (vec_float4 *)g_ls.attn.scores[j];
                for (uint32_t b = 0; b < (n4 >> 2); b++) sp[b] = spu_fast_expf(spu_sub(sp[b], vmax));
            }

            const vec_uint4 *vp = (const vec_uint4 *)g_ls.attn.v_q8[cur];
            const float *vs_p = g_ls.attn.v_sc[cur];
            vec_float4 *ova = g_ls.attn.o_blk;
            vec_float4 *ovb = g_ls.attn.o_blk + 16u;
            for (uint32_t b = 0; b < cur_n; b++) {
                float w0 = g_ls.attn.scores[0][b];
                float w1 = (qm == 2u) ? g_ls.attn.scores[1][b] : 0.0f;
                if (w0 > 1e-5f || w1 > 1e-5f) {
                    const vec_uint4 *vv = vp + (b << 2);
                    float vs = vs_p[b];
                    vec_float4 v0  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w0), 0);
                    vec_float4 v1  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w1), 0);
                    vec_float4 v2  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w2), 0);
                    vec_float4 v3  = spu_convtf(spu_shuffle(vzero, vv[0], u8_w3), 0);
                    vec_float4 v4  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w0), 0);
                    vec_float4 v5  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w1), 0);
                    vec_float4 v6  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w2), 0);
                    vec_float4 v7  = spu_convtf(spu_shuffle(vzero, vv[1], u8_w3), 0);
                    vec_float4 v8  = spu_convtf(spu_shuffle(vzero, vv[2], u8_w0), 0);
                    vec_float4 v9  = spu_convtf(spu_shuffle(vzero, vv[2], u8_w1), 0);
                    vec_float4 v10 = spu_convtf(spu_shuffle(vzero, vv[2], u8_w2), 0);
                    vec_float4 v11 = spu_convtf(spu_shuffle(vzero, vv[2], u8_w3), 0);
                    vec_float4 v12 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w0), 0);
                    vec_float4 v13 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w1), 0);
                    vec_float4 v14 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w2), 0);
                    vec_float4 v15 = spu_convtf(spu_shuffle(vzero, vv[3], u8_w3), 0);

                    if (w0 > 1e-5f) {
                        run_sum[0] += w0;
                        float we0 = w0 * vs;
                        run_vbias[0] += we0;
                        vec_float4 vw0 = spu_splats(we0);
                        ova[0]  = spu_madd(vw0, v0,  ova[0]);  ova[1]  = spu_madd(vw0, v1,  ova[1]);
                        ova[2]  = spu_madd(vw0, v2,  ova[2]);  ova[3]  = spu_madd(vw0, v3,  ova[3]);
                        ova[4]  = spu_madd(vw0, v4,  ova[4]);  ova[5]  = spu_madd(vw0, v5,  ova[5]);
                        ova[6]  = spu_madd(vw0, v6,  ova[6]);  ova[7]  = spu_madd(vw0, v7,  ova[7]);
                        ova[8]  = spu_madd(vw0, v8,  ova[8]);  ova[9]  = spu_madd(vw0, v9,  ova[9]);
                        ova[10] = spu_madd(vw0, v10, ova[10]); ova[11] = spu_madd(vw0, v11, ova[11]);
                        ova[12] = spu_madd(vw0, v12, ova[12]); ova[13] = spu_madd(vw0, v13, ova[13]);
                        ova[14] = spu_madd(vw0, v14, ova[14]); ova[15] = spu_madd(vw0, v15, ova[15]);
                    }
                    if (w1 > 1e-5f) {
                        run_sum[1] += w1;
                        float we1 = w1 * vs;
                        run_vbias[1] += we1;
                        vec_float4 vw1 = spu_splats(we1);
                        ovb[0]  = spu_madd(vw1, v0,  ovb[0]);  ovb[1]  = spu_madd(vw1, v1,  ovb[1]);
                        ovb[2]  = spu_madd(vw1, v2,  ovb[2]);  ovb[3]  = spu_madd(vw1, v3,  ovb[3]);
                        ovb[4]  = spu_madd(vw1, v4,  ovb[4]);  ovb[5]  = spu_madd(vw1, v5,  ovb[5]);
                        ovb[6]  = spu_madd(vw1, v6,  ovb[6]);  ovb[7]  = spu_madd(vw1, v7,  ovb[7]);
                        ovb[8]  = spu_madd(vw1, v8,  ovb[8]);  ovb[9]  = spu_madd(vw1, v9,  ovb[9]);
                        ovb[10] = spu_madd(vw1, v10, ovb[10]); ovb[11] = spu_madd(vw1, v11, ovb[11]);
                        ovb[12] = spu_madd(vw1, v12, ovb[12]); ovb[13] = spu_madd(vw1, v13, ovb[13]);
                        ovb[14] = spu_madd(vw1, v14, ovb[14]); ovb[15] = spu_madd(vw1, v15, ovb[15]);
                    }
                }
            }

            t_done += cur_n;
            if (next_n == 0u) break;
            cur = nxt; cur_n = next_n; next_t += next_n;
        }

        for (uint32_t j = 0; j < qm; j++) {
            vec_float4 inv = spu_fast_recip(spu_splats(run_sum[j]));
            vec_float4 b128 = spu_splats(128.0f * run_vbias[j]);
            vec_float4 *ov = g_ls.attn.o_blk + j * 16u;
            for (uint32_t c = 0; c < 16u; c++) ov[c] = spu_mul(spu_sub(ov[c], b128), inv);
        }

        mfc_put(g_ls.attn.o_blk, ea_oh + (uint64_t)q0 * 256ULL, qm * 256u, TAG_PUT0, 0, 0);
        dma_wait(1u << TAG_PUT0);
    }
}

static void run_enc_attn(void) {
    uint32_t h = g_init.spe_id; /* 6 heads = 1 head per SPE! */
    uint32_t N = g_job.K;       /* 1500 */
    uint32_t stride_n = g_job.p0;
    uint64_t ea_qh = g_job.ea_w + (uint64_t)h * (uint64_t)stride_n * 256ULL;
    uint64_t ea_oh = g_job.ea_y + (uint64_t)h * (uint64_t)stride_n * 256ULL;
    run_q8_attn_queries(h, N, N, stride_n, ea_qh, ea_oh);
    g_stat.jobs_done++;
}

static void run_dec_attn(void) {
    uint32_t h = g_init.spe_id; /* 6 heads = 1 head per SPE! */
    uint32_t seq_len = g_job.K;
    uint32_t stride_n = g_job.p0;
    uint64_t ea_qh = g_job.ea_w + (uint64_t)h * 256ULL;
    uint64_t ea_oh = g_job.ea_y + (uint64_t)h * 256ULL;
    run_q8_attn_queries(h, 1u, seq_len, stride_n, ea_qh, ea_oh);
    g_stat.jobs_done++;
}

int main(unsigned long long speid, unsigned long long argp, unsigned long long envp) {
    (void)speid; (void)envp;
    mfc_get(&g_init, argp, sizeof(g_init), TAG_CTRL, 0, 0);
    dma_wait(1u << TAG_CTRL);

    g_stat.spe_id = g_init.spe_id;
    uint64_t ea_my_stat = g_init.ea_stats + (uint64_t)g_init.spe_id * (uint64_t)sizeof(cell_spe_stat_t);
    spu_write_out_mbox(0xCAFE0000u | g_init.spe_id);

    for (;;) {
        uint32_t seq = spu_read_in_mbox();
        mfc_get(&g_job, g_init.ea_job, sizeof(g_job), TAG_CTRL, 0, 0);
        dma_wait(1u << TAG_CTRL);

        if (g_job.cmd == CELL_CMD_SHUTDOWN) {
            mfc_put(&g_stat, ea_my_stat, sizeof(g_stat), TAG_PUT0, 0, 0);
            dma_wait(1u << TAG_PUT0);
            spu_write_out_mbox(seq);
            break;
        }

        int want_stat = (g_job.cmd == CELL_CMD_LM_ARGMAX || g_job.cmd == CELL_CMD_ENC_ATTN);
        uint32_t t0 = 0;
        if (want_stat) { spu_write_decrementer(0xFFFFFFFFu); t0 = spu_read_decrementer(); }

        if (g_job.cmd == CELL_CMD_GEMM_Q4)        run_gemm_q4();
        else if (g_job.cmd == CELL_CMD_ENC_ATTN)  run_enc_attn();
        else if (g_job.cmd == CELL_CMD_DEC_ATTN)  run_dec_attn();
        else if (g_job.cmd == CELL_CMD_LM_ARGMAX) run_lm_argmax();

        if (want_stat) {
            uint32_t dt = t0 - spu_read_decrementer();
            g_stat.last_ticks = dt;
            g_stat.total_ticks += dt;
            mfc_put(&g_stat, ea_my_stat, sizeof(g_stat), TAG_PUT0, 0, 0);
            dma_wait(1u << TAG_PUT0);
        }
        spu_write_out_mbox(seq);
    }
    return 0;
}
