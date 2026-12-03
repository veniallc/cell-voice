/*
 * cell_speak_spu.c - Bare-Metal 6-SPE Cell SPU Conv1d Q8 Accelerator for VITS / HiFi-GAN TTS.
 * Splits the time axis T evenly across all 6 Cell SPEs (zero write conflicts, linear 6x scaling):
 *   - Fast LS-resident weight path when C_out*K*C_in <= 64 KiB (HiFi-GAN stages 1-3: T=12k..48k!)
 *   - Double-buffered streaming weight path for larger Conv1d layers (Flow & HiFi-GAN stage 0)
 *   - Pure integer Q11 x Q8 mpya/mpyhha dot products + optional fused LeakyReLU / bias!
 */
#include "../include/cell_voice_ipc.h"
#include <spu_intrinsics.h>
#include <spu_mfcio.h>
#include <stdint.h>

#define TAG_CTRL 0u
#define TAG_W0   1u
#define TAG_W1   2u
#define TAG_PUT0 3u

#define RES_W_MAX   65536u  /* 64 KiB LS-resident weights */
#define STREAM_BLK  16384u  /* 16 KiB double-buffer weight chunk */
#define MAX_KCIN    3072u   /* max K*C_in (256*11 = 2816 <= 3072) */
#define MAX_COUT    512u
#define MAX_B_STR   4u      /* batch 4 time frames for streaming path */

/* Job parameter packing for CELL_CMD_TTS_CONV_Q8:
 *   ea_w    : Q8 weights [C_out, K*C_in] (uint8 q+128, 128B aligned)
 *   ea_x    : X[T, C_in] (fp32, channel-last, 128B aligned)
 *   ea_aux0 : scales[C_out] (fp32, 128B aligned)
 *   ea_aux1 : bias[C_out] (fp32, 128B aligned, or 0)
 *   ea_y    : Y[T, C_out] (fp32, channel-last, 128B aligned)
 *   M       : C_out (multiple of 4, <= 512)
 *   K       : C_in  (multiple of 32, <= 512)
 *   p0      : T (time steps)
 *   p1      : (kernel_size) | (dilation << 8) | (pad << 16) | (lrelu_pre << 24)
 *   p2      : add_residual (1 = Y += out, 0 = Y = out)
 */

static cell_spe_init_t g_init __attribute__((aligned(128)));
static cell_job_t      g_job  __attribute__((aligned(128)));
static cell_spe_stat_t g_stat __attribute__((aligned(128)));

static float      g_scales[MAX_COUT] __attribute__((aligned(128)));
static float      g_bias[MAX_COUT]   __attribute__((aligned(128)));
static uint8_t    g_wls[RES_W_MAX]   __attribute__((aligned(128))); /* 64 KiB: either full W or 2x16K stream */
static vec_float4 g_xrow[MAX_KCIN / 4u] __attribute__((aligned(128))); /* 12 KiB */
static vec_short8 g_xq[MAX_B_STR][MAX_KCIN / 8u] __attribute__((aligned(128))); /* 24 KiB */
static int32_t    g_xsum128[MAX_B_STR] __attribute__((aligned(128)));
static float      g_xscale[MAX_B_STR]  __attribute__((aligned(128)));
static float      g_yrow[MAX_B_STR][MAX_COUT] __attribute__((aligned(128))); /* 8 KiB */
static float      g_yold[MAX_B_STR][MAX_COUT] __attribute__((aligned(128))); /* 8 KiB */

static inline void dma_wait(uint32_t mask) {
    mfc_write_tag_mask(mask);
    mfc_read_tag_status_all();
}

static inline void dma_get_large(void *ls, uint64_t ea, uint32_t bytes, uint32_t tag) {
    uint8_t *dst = (uint8_t *)ls;
    while (bytes > 0u) {
        uint32_t chunk = bytes > 16384u ? 16384u : bytes;
        mfc_get(dst, ea, chunk, tag, 0, 0);
        dst += chunk; ea += chunk; bytes -= chunk;
    }
}

static inline vec_float4 spu_fast_recip(vec_float4 a) {
    vec_float4 y = spu_re(a);
    const vec_float4 one = spu_splats(1.0f);
    y = spu_madd(spu_nmsub(a, y, one), y, y);
    y = spu_madd(spu_nmsub(a, y, one), y, y);
    return y;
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

/* Fetch K taps of X for frame t, apply optional pre-LeakyReLU(0.1), and quantize to Q11 int16 */
static void fetch_and_quant_frame(int32_t t, int32_t T, uint32_t C_in, uint32_t K,
                                  int32_t dil, int32_t pad, uint32_t lrelu_pre,
                                  uint32_t b_idx) {
    uint32_t row_bytes = C_in * 4u;
    uint32_t nvec_c = C_in >> 2;
    uint32_t total_vecs = K * nvec_c;
    const vec_float4 zero = spu_splats(0.0f);

    for (uint32_t k = 0; k < K; k++) {
        int32_t src_t = t + ((int32_t)k - pad) * dil;
        vec_float4 *dst = g_xrow + k * nvec_c;
        if (src_t >= 0 && src_t < T) {
            mfc_get(dst, g_job.ea_x + (uint64_t)(uint32_t)src_t * (uint64_t)row_bytes, row_bytes, TAG_CTRL, 0, 0);
        } else {
            for (uint32_t j = 0; j < nvec_c; j++) dst[j] = zero;
        }
    }
    dma_wait(1u << TAG_CTRL);

    if (lrelu_pre) {
        const vec_float4 slope = spu_splats(0.1f);
        for (uint32_t j = 0; j < total_vecs; j++) {
            vec_float4 v = g_xrow[j];
            g_xrow[j] = spu_sel(spu_mul(v, slope), v, spu_cmpgt(v, zero));
        }
    }

    /* Quantize total_vecs*4 floats -> Q11 int16 (max_abs -> 2047) */
    const vec_uint4 absmask = spu_splats(0x7FFFFFFFu);
    const vec_float4 half = spu_splats(0.5f), nhalf = spu_splats(-0.5f);
    const vec_uchar16 pack_s16 = { 2,3,6,7,10,11,14,15, 18,19,22,23,26,27,30,31 };

    vec_float4 mx = zero;
    for (uint32_t j = 0; j < total_vecs; j++) {
        vec_float4 a = (vec_float4)spu_and((vec_uint4)g_xrow[j], absmask);
        mx = spu_sel(mx, a, spu_cmpgt(a, mx));
    }
    float max_abs = hmax_f4(mx);
    float inv = (max_abs > 1e-30f) ? (2047.0f * spu_extract(spu_fast_recip(spu_splats(max_abs)), 0)) : 0.0f;
    g_xscale[b_idx] = max_abs * (1.0f / 2047.0f);
    vec_float4 vinv = spu_splats(inv);
    vec_int4 sumv = spu_splats(0);

    vec_short8 *qp = g_xq[b_idx];
    uint32_t n_pairs = total_vecs >> 1;
    for (uint32_t j = 0; j < n_pairs; j++) {
        vec_float4 f0 = spu_mul(g_xrow[2 * j], vinv);
        vec_float4 f1 = spu_mul(g_xrow[2 * j + 1], vinv);
        vec_int4 i0 = spu_convts(spu_add(f0, spu_sel(nhalf, half, spu_cmpgt(f0, zero))), 0);
        vec_int4 i1 = spu_convts(spu_add(f1, spu_sel(nhalf, half, spu_cmpgt(f1, zero))), 0);
        sumv = spu_add(sumv, spu_add(i0, i1));
        qp[j] = (vec_short8)spu_shuffle(i0, i1, pack_s16);
    }
    g_xsum128[b_idx] = hsum_i4(sumv) << 7;
}

/* Compute dot product of 1 Q8 weight row [row_len bytes, multiple of 32] against B quantized frames */
static inline void dot_q8_row_batch(const uint8_t *wrow, uint32_t row_len, uint32_t B,
                                    float w_sc, float b_val, uint32_t o_idx) {
    const vec_uint4 vzero = spu_splats(0u);
    const vec_uchar16 u8_lo8 = { 0,16, 0,17, 0,18, 0,19, 0,20, 0,21, 0,22, 0,23 };
    const vec_uchar16 u8_hi8 = { 0,24, 0,25, 0,26, 0,27, 0,28, 0,29, 0,30, 0,31 };

    vec_int4 acc0[MAX_B_STR], acc1[MAX_B_STR];
    for (uint32_t b = 0; b < B; b++) { acc0[b] = spu_splats(0); acc1[b] = spu_splats(0); }

    const vec_uint4 *wp = (const vec_uint4 *)wrow;
    uint32_t n16 = row_len >> 4; /* 16 bytes = 2 vec_short8 */
    for (uint32_t j = 0; j < n16; j++) {
        vec_uint4 wv = wp[j];
        vec_short8 w0 = (vec_short8)spu_shuffle(vzero, wv, u8_lo8);
        vec_short8 w1 = (vec_short8)spu_shuffle(vzero, wv, u8_hi8);
        uint32_t qi = j << 1;
        for (uint32_t b = 0; b < B; b++) {
            vec_short8 x0 = g_xq[b][qi];
            vec_short8 x1 = g_xq[b][qi + 1u];
            acc0[b] = spu_mhhadd(x0, w0, acc0[b]);
            acc1[b] = spu_madd(x0, w0, acc1[b]);
            acc0[b] = spu_mhhadd(x1, w1, acc0[b]);
            acc1[b] = spu_madd(x1, w1, acc1[b]);
        }
    }

    for (uint32_t b = 0; b < B; b++) {
        int32_t raw = hsum_i4(spu_add(acc0[b], acc1[b])) - g_xsum128[b];
        g_yrow[b][o_idx] = (float)raw * (g_xscale[b] * w_sc) + b_val;
    }
}

static void run_conv1d_q8(void) {
    uint32_t C_out = g_job.M;
    uint32_t C_in  = g_job.K;
    uint32_t T     = g_job.p0;
    uint32_t p1    = g_job.p1;
    uint32_t K     = p1 & 0xFFu;
    int32_t  dil   = (int32_t)((p1 >> 8) & 0xFFu);
    int32_t  pad   = (int32_t)((p1 >> 16) & 0xFFu);
    uint32_t lrelu = (p1 >> 24) & 0xFFu;
    uint32_t add_res = g_job.p2;

    uint32_t row_len = K * C_in;
    uint32_t total_w_bytes = C_out * row_len;

    /* Partition time axis T across 6 SPEs */
    uint32_t base_t = T / g_job.spe_count;
    uint32_t rem_t  = T % g_job.spe_count;
    uint32_t my_t_n = base_t + (g_init.spe_id < rem_t ? 1u : 0u);
    uint32_t my_t0  = g_init.spe_id * base_t + (g_init.spe_id < rem_t ? g_init.spe_id : rem_t);
    if (my_t_n == 0u) return;

    /* Load scales & bias once */
    mfc_get(g_scales, g_job.ea_aux0, (C_out * 4u + 15u) & ~15u, TAG_CTRL, 0, 0);
    if (g_job.ea_aux1 != 0ULL) {
        mfc_get(g_bias, g_job.ea_aux1, (C_out * 4u + 15u) & ~15u, TAG_CTRL, 0, 0);
    } else {
        for (uint32_t o = 0; o < C_out; o++) g_bias[o] = 0.0f;
    }
    dma_wait(1u << TAG_CTRL);

    uint32_t out_bytes = C_out * 4u;

    if (total_w_bytes <= RES_W_MAX) {
        /* FAST PATH: Entire Q8 weight matrix fits 100% inside 64 KiB Local Store! */
        dma_get_large(g_wls, g_job.ea_w, (total_w_bytes + 15u) & ~15u, TAG_W0);
        dma_wait(1u << TAG_W0);

        for (uint32_t ti = 0; ti < my_t_n; ti += MAX_B_STR) {
            uint32_t B = my_t_n - ti;
            if (B > MAX_B_STR) B = MAX_B_STR;
            for (uint32_t b = 0; b < B; b++) {
                fetch_and_quant_frame((int32_t)(my_t0 + ti + b), (int32_t)T, C_in, K, dil, pad, lrelu, b);
            }
            for (uint32_t o = 0; o < C_out; o++) {
                dot_q8_row_batch(g_wls + o * row_len, row_len, B, g_scales[o], g_bias[o], o);
            }
            if (add_res) {
                for (uint32_t b = 0; b < B; b++) {
                    mfc_get(g_yold[b], g_job.ea_y + (uint64_t)(my_t0 + ti + b) * out_bytes, out_bytes, TAG_CTRL, 0, 0);
                }
                dma_wait(1u << TAG_CTRL);
                for (uint32_t b = 0; b < B; b++)
                    for (uint32_t o = 0; o < C_out; o++) g_yrow[b][o] += g_yold[b][o];
            }
            for (uint32_t b = 0; b < B; b++) {
                mfc_put(g_yrow[b], g_job.ea_y + (uint64_t)(my_t0 + ti + b) * out_bytes, out_bytes, TAG_PUT0, 0, 0);
            }
            dma_wait(1u << TAG_PUT0);
        }
    } else {
        /* STREAMING PATH: Double-buffer weight rows in 2 x 16 KiB slots across B=4 frames */
        uint32_t rows_per_blk = STREAM_BLK / row_len;
        if (rows_per_blk == 0u) rows_per_blk = 1u;
        if (rows_per_blk > C_out) rows_per_blk = C_out;
        uint8_t *slot[2] = { g_wls, g_wls + STREAM_BLK };

        for (uint32_t ti = 0; ti < my_t_n; ti += MAX_B_STR) {
            uint32_t B = my_t_n - ti;
            if (B > MAX_B_STR) B = MAX_B_STR;
            for (uint32_t b = 0; b < B; b++) {
                fetch_and_quant_frame((int32_t)(my_t0 + ti + b), (int32_t)T, C_in, K, dil, pad, lrelu, b);
            }

            uint32_t o_next = 0;
            uint32_t take0 = C_out > rows_per_blk ? rows_per_blk : C_out;
            mfc_get(slot[0], g_job.ea_w, take0 * row_len, TAG_W0, 0, 0);
            o_next = take0;

            uint32_t cur = 0, o_cur = 0, n_cur = take0;
            while (n_cur > 0u) {
                uint32_t nxt = cur ^ 1u;
                uint32_t n_nxt = 0;
                if (o_next < C_out) {
                    n_nxt = C_out - o_next;
                    if (n_nxt > rows_per_blk) n_nxt = rows_per_blk;
                    mfc_get(slot[nxt], g_job.ea_w + (uint64_t)o_next * row_len, n_nxt * row_len, TAG_W0 + nxt, 0, 0);
                    o_next += n_nxt;
                }
                dma_wait(1u << (TAG_W0 + cur));
                for (uint32_t r = 0; r < n_cur; r++) {
                    uint32_t o = o_cur + r;
                    dot_q8_row_batch(slot[cur] + r * row_len, row_len, B, g_scales[o], g_bias[o], o);
                }
                o_cur += n_cur;
                n_cur = n_nxt;
                cur = nxt;
            }

            if (add_res) {
                for (uint32_t b = 0; b < B; b++) {
                    mfc_get(g_yold[b], g_job.ea_y + (uint64_t)(my_t0 + ti + b) * out_bytes, out_bytes, TAG_CTRL, 0, 0);
                }
                dma_wait(1u << TAG_CTRL);
                for (uint32_t b = 0; b < B; b++)
                    for (uint32_t o = 0; o < C_out; o++) g_yrow[b][o] += g_yold[b][o];
            }
            for (uint32_t b = 0; b < B; b++) {
                mfc_put(g_yrow[b], g_job.ea_y + (uint64_t)(my_t0 + ti + b) * out_bytes, out_bytes, TAG_PUT0, 0, 0);
            }
            dma_wait(1u << TAG_PUT0);
        }
    }

    g_stat.total_flops += 2ULL * (uint64_t)my_t_n * (uint64_t)C_out * (uint64_t)row_len;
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

        spu_write_decrementer(0xFFFFFFFFu);
        uint32_t t0 = spu_read_decrementer();

        if (g_job.cmd == CELL_CMD_TTS_CONV_Q8) run_conv1d_q8();

        uint32_t dt = t0 - spu_read_decrementer();
        g_stat.last_ticks = dt;
        g_stat.total_ticks += dt;
        mfc_put(&g_stat, ea_my_stat, sizeof(g_stat), TAG_PUT0, 0, 0);
        dma_wait(1u << TAG_PUT0);
        spu_write_out_mbox(seq);
    }
    return 0;
}
