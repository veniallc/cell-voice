/*
 * cell_ear.c - Bare-Metal Whisper-tiny.en Speech-to-Text Engine
 * for 2006 Sony PlayStation 3 (Cell Broadband Engine: PPE + 6x SPE = 1 head/SPE!).
 *
 * Zero whisper.cpp, zero Python, zero PyTorch, zero FFmpeg runtime.
 * Reads any 16-bit PCM .wav -> 80-bin Slaney Log-Mel -> 6-SPE 4L Encoder + 4L Decoder -> text.
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/cell_voice_ipc.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef USE_CELL_SPE
#include <libspe2.h>
#include <cbea_map.h>
#include <pthread.h>
#endif
#ifdef __ALTIVEC__
#include <altivec.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define N_SAMPLES  480000
#define N_FFT      400
#define HOP_LEN    160
#define N_FREQS    201
#define N_MELS     80
#define N_FRAMES   3000
#define ENC_N      1500
#define ENC_STRIDE 1536 /* 128B-aligned stride */
#define DEC_STRIDE 448  /* 128B-aligned stride */

#define TOK_EOT          50256u
#define TOK_SOT          50257u
#define TOK_NOTIMESTAMPS 50362u

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
static inline uint16_t be16(uint16_t x) { return x; }
static inline uint32_t be32(uint32_t x) { return x; }
static inline float bef32(const void *p) { float f; memcpy(&f, p, 4); return f; }
static inline uint16_t le16(const void *p) { uint16_t u; memcpy(&u, p, 2); return __builtin_bswap16(u); }
static inline uint32_t le32(const void *p) { uint32_t u; memcpy(&u, p, 4); return __builtin_bswap32(u); }
#else
static inline uint16_t be16(uint16_t x) { return __builtin_bswap16(x); }
static inline uint32_t be32(uint32_t x) { return __builtin_bswap32(x); }
static inline float bef32(const void *p) { uint32_t u; memcpy(&u, p, 4); u = __builtin_bswap32(u); float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t le16(const void *p) { uint16_t u; memcpy(&u, p, 2); return u; }
static inline uint32_t le32(const void *p) { uint32_t u; memcpy(&u, p, 4); return u; }
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *alloc_aligned128(size_t n) {
    void *p = NULL;
    size_t sz = (n + 127u) & ~127u;
    if (sz == 0) sz = 128u;
    if (posix_memalign(&p, 128, sz) != 0 || !p) { fprintf(stderr, "FATAL: alloc(%zu)\n", n); exit(1); }
    memset(p, 0, sz);
    return p;
}

static size_t align128(size_t x) { return (x + 127u) & ~127u; }
static size_t q4_matrix_bytes(int M, int K) { return (size_t)(M / 4) * (size_t)(K / 32) * 80u; }
static uint64_t read_u64_be_pair(const uint32_t *h, int idx) { return ((uint64_t)be32(h[idx]) << 32) | (uint64_t)be32(h[idx + 1]); }

static void load_be_f32_array(const uint8_t *src, float *dst, size_t n) {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    memcpy(dst, src, n * 4);
#else
    for (size_t i = 0; i < n; i++) dst[i] = bef32(src + i * 4);
#endif
}

/* ==================== Persistent 6-SPE Pool ==================== */
#ifdef USE_CELL_SPE
typedef struct {
    spe_context_ptr_t ctx[CELL_VOICE_NUM_SPES];
    volatile spe_spu_control_area_t *ctrl[CELL_VOICE_NUM_SPES];
    pthread_t         thr[CELL_VOICE_NUM_SPES];
    cell_spe_init_t  *inits;
    cell_job_t       *job;
    cell_spe_stat_t  *stats;
    spe_program_handle_t *prog;
    uint32_t seq;
    int active, mmio_ok;
} spe_pool_t;

typedef struct { spe_context_ptr_t ctx; uint64_t argp; } spe_thr_arg_t;
static spe_thr_arg_t g_thr_args[CELL_VOICE_NUM_SPES];

static void *spe_worker_thread(void *p) {
    spe_thr_arg_t *a = (spe_thr_arg_t *)p;
    unsigned int entry = SPE_DEFAULT_ENTRY;
    spe_context_run(a->ctx, &entry, 0, (void *)(uintptr_t)a->argp, NULL, NULL);
    return NULL;
}

static inline void ppc_eieio(void) {
#if defined(__powerpc__) || defined(__powerpc64__)
    __asm__ volatile("eieio" ::: "memory");
#else
    __sync_synchronize();
#endif
}
static inline void ppc_lwsync(void) {
#if defined(__powerpc__) || defined(__powerpc64__)
    __asm__ volatile("lwsync" ::: "memory");
#else
    __sync_synchronize();
#endif
}

static void spe_pool_init(spe_pool_t *pool, const char *elf_path) {
    memset(pool, 0, sizeof(*pool));
    pool->prog = spe_image_open(elf_path);
    if (!pool->prog) { fprintf(stderr, "FATAL: spe_image_open(%s)\n", elf_path); exit(1); }
    pool->inits = (cell_spe_init_t *)alloc_aligned128(CELL_VOICE_NUM_SPES * sizeof(cell_spe_init_t));
    pool->job   = (cell_job_t *)alloc_aligned128(sizeof(cell_job_t));
    pool->stats = (cell_spe_stat_t *)alloc_aligned128(CELL_VOICE_NUM_SPES * sizeof(cell_spe_stat_t));
    pool->mmio_ok = 1;
    for (int i = 0; i < CELL_VOICE_NUM_SPES; i++) {
        pool->ctx[i] = spe_context_create(SPE_MAP_PS, NULL);
        if (!pool->ctx[i]) { pool->ctx[i] = spe_context_create(0, NULL); pool->mmio_ok = 0; }
        if (!pool->ctx[i]) { perror("spe_context_create"); exit(1); }
        if (pool->mmio_ok) {
            pool->ctrl[i] = (volatile spe_spu_control_area_t *)spe_ps_area_get(pool->ctx[i], SPE_CONTROL_AREA);
            if (!pool->ctrl[i]) pool->mmio_ok = 0;
        }
        if (spe_program_load(pool->ctx[i], pool->prog) != 0) { perror("spe_program_load"); exit(1); }
        pool->inits[i].ea_job    = (uint64_t)(uintptr_t)pool->job;
        pool->inits[i].ea_stats  = (uint64_t)(uintptr_t)pool->stats;
        pool->inits[i].spe_id    = (uint32_t)i;
        pool->inits[i].spe_count = CELL_VOICE_NUM_SPES;
        g_thr_args[i].ctx  = pool->ctx[i];
        g_thr_args[i].argp = (uint64_t)(uintptr_t)&pool->inits[i];
        if (pthread_create(&pool->thr[i], NULL, spe_worker_thread, &g_thr_args[i]) != 0) { perror("pthread"); exit(1); }
    }
    for (int i = 0; i < CELL_VOICE_NUM_SPES; i++) {
        unsigned int msg = 0;
        if (pool->mmio_ok) { while ((pool->ctrl[i]->SPU_Mbox_Stat & 0xFFu) == 0u) {} msg = pool->ctrl[i]->SPU_Out_Mbox; }
        else { while (spe_out_mbox_status(pool->ctx[i]) == 0) {} spe_out_mbox_read(pool->ctx[i], &msg, 1); }
        (void)msg;
    }
    pool->active = 1;
}

static void spe_pool_dispatch(spe_pool_t *pool) {
    ppc_lwsync();
    unsigned int msg = pool->seq;
    if (pool->mmio_ok) {
        for (int i = 0; i < CELL_VOICE_NUM_SPES; i++) pool->ctrl[i]->SPU_In_Mbox = msg;
        ppc_eieio();
        for (int i = 0; i < CELL_VOICE_NUM_SPES; i++) {
            while ((pool->ctrl[i]->SPU_Mbox_Stat & 0xFFu) == 0u) {}
            unsigned int ack = pool->ctrl[i]->SPU_Out_Mbox; (void)ack;
        }
    } else {
        for (int i = 0; i < CELL_VOICE_NUM_SPES; i++) spe_in_mbox_write(pool->ctx[i], &msg, 1, SPE_MBOX_ALL_BLOCKING);
        for (int i = 0; i < CELL_VOICE_NUM_SPES; i++) {
            unsigned int ack = 0; while (spe_out_mbox_status(pool->ctx[i]) == 0) {} spe_out_mbox_read(pool->ctx[i], &ack, 1);
        }
    }
}

static void spe_gemm_q4(spe_pool_t *pool, const uint8_t *w, const float *x, const float *bias,
                        float *y, int B, int M, int K, int out_stride, uint32_t act_flag) {
    pool->seq++;
    pool->job->ea_w = (uint64_t)(uintptr_t)w;
    pool->job->ea_x = (uint64_t)(uintptr_t)x;
    pool->job->ea_aux0 = (uint64_t)(uintptr_t)bias;
    pool->job->ea_y = (uint64_t)(uintptr_t)y;
    pool->job->ea_stats = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd = CELL_CMD_GEMM_Q4;
    pool->job->seq = pool->seq;
    pool->job->M = (uint32_t)M;
    pool->job->K = (uint32_t)K;
    pool->job->p0 = (uint32_t)B;
    pool->job->p1 = act_flag;
    pool->job->p2 = (uint32_t)out_stride;
    pool->job->spe_count = CELL_VOICE_NUM_SPES;
    spe_pool_dispatch(pool);
}

static void spe_enc_attn(spe_pool_t *pool, const float *q, const uint8_t *kq8, const uint8_t *vq8,
                         const float *ksc, const float *vsc, float *o, int N, int stride_n) {
    pool->seq++;
    pool->job->ea_w = (uint64_t)(uintptr_t)q;
    pool->job->ea_x = (uint64_t)(uintptr_t)kq8;
    pool->job->ea_aux0 = (uint64_t)(uintptr_t)vq8;
    pool->job->ea_y = (uint64_t)(uintptr_t)o;
    pool->job->ea_aux1 = (uint64_t)(uintptr_t)ksc;
    pool->job->ea_aux2 = (uint64_t)(uintptr_t)vsc;
    pool->job->ea_stats = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd = CELL_CMD_ENC_ATTN;
    pool->job->seq = pool->seq;
    pool->job->M = 6u;
    pool->job->K = (uint32_t)N;
    pool->job->p0 = (uint32_t)stride_n;
    pool->job->spe_count = CELL_VOICE_NUM_SPES;
    spe_pool_dispatch(pool);
}

static void spe_dec_attn(spe_pool_t *pool, const float *q, const uint8_t *kq8, const uint8_t *vq8,
                         const float *ksc, const float *vsc, float *o, int seq_len, int stride_n) {
    pool->seq++;
    pool->job->ea_w = (uint64_t)(uintptr_t)q;
    pool->job->ea_x = (uint64_t)(uintptr_t)kq8;
    pool->job->ea_aux0 = (uint64_t)(uintptr_t)vq8;
    pool->job->ea_y = (uint64_t)(uintptr_t)o;
    pool->job->ea_aux1 = (uint64_t)(uintptr_t)ksc;
    pool->job->ea_aux2 = (uint64_t)(uintptr_t)vsc;
    pool->job->cmd = CELL_CMD_DEC_ATTN;
    pool->job->seq = pool->seq;
    pool->job->M = 6u;
    pool->job->K = (uint32_t)seq_len;
    pool->job->p0 = (uint32_t)stride_n;
    pool->job->spe_count = CELL_VOICE_NUM_SPES;
    spe_pool_dispatch(pool);
}

static uint32_t spe_lm_argmax(spe_pool_t *pool, const uint8_t *w, const float *x,
                              const uint8_t *supp, int M, int K) {
    pool->seq++;
    pool->job->ea_w = (uint64_t)(uintptr_t)w;
    pool->job->ea_x = (uint64_t)(uintptr_t)x;
    pool->job->ea_aux0 = (uint64_t)(uintptr_t)supp;
    pool->job->ea_stats = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd = CELL_CMD_LM_ARGMAX;
    pool->job->seq = pool->seq;
    pool->job->M = (uint32_t)M;
    pool->job->K = (uint32_t)K;
    pool->job->p2 = (supp != NULL) ? 1u : 0u;
    pool->job->spe_count = CELL_VOICE_NUM_SPES;
    spe_pool_dispatch(pool);

    uint32_t bi = pool->stats[0].best_idx;
    float bv = pool->stats[0].best_val;
    for (int i = 1; i < CELL_VOICE_NUM_SPES; i++) {
        if (pool->stats[i].best_val > bv) { bv = pool->stats[i].best_val; bi = pool->stats[i].best_idx; }
    }
    return bi;
}

static void spe_pool_shutdown(spe_pool_t *pool) {
    if (!pool->active) return;
    pool->seq++;
    pool->job->cmd = CELL_CMD_SHUTDOWN;
    pool->job->seq = pool->seq;
    spe_pool_dispatch(pool);
    for (int i = 0; i < CELL_VOICE_NUM_SPES; i++) {
        pthread_join(pool->thr[i], NULL);
        spe_context_destroy(pool->ctx[i]);
    }
    spe_image_close(pool->prog);
    pool->active = 0;
}
#endif

/* ==================== CPU Fallbacks & Math ==================== */
static inline float gelu_f(float x) {
    float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

static void layernorm_row(float *out, const float *x, const float *w, const float *b, int D) {
    float mean = 0.0f;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= (float)D;
    float var = 0.0f;
    for (int i = 0; i < D; i++) { float d = x[i] - mean; var += d * d; }
    float inv = 1.0f / sqrtf(var / (float)D + 1e-5f);
    for (int i = 0; i < D; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

static inline void quantize_q8_vec64(const float *src, uint8_t *dst_q8, float *dst_sc) {
    float amax = 0.0f;
    for (int i = 0; i < 64; i++) { float a = fabsf(src[i]); if (a > amax) amax = a; }
    float sc = amax * (1.0f / 127.0f);
    float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
    *dst_sc = sc;
    for (int i = 0; i < 64; i++) {
        float v = src[i] * inv;
        int q = (int)(v + (v >= 0.0f ? 0.5f : -0.5f));
        if (q < -127) q = -127;
        if (q > 127)  q = 127;
        dst_q8[i] = (uint8_t)(q + 128);
    }
}

static void dequant_row_q4(const uint8_t *w, int row, int K, float *out) {
    int ng = K / 32;
    const uint8_t *tile = w + (size_t)(row / 4) * (size_t)ng * 80u;
    int r = row & 3;
    for (int g = 0; g < ng; g++) {
        const uint8_t *gp = tile + (size_t)g * 80u;
        float sc = bef32(gp + r * 4);
        const uint8_t *pk = gp + 16 + r * 16;
        for (int lane = 0; lane < 4; lane++) {
            uint32_t word; memcpy(&word, pk + lane * 4, 4); word = be32(word);
            for (int v = 0; v < 8; v++) out[g * 32 + v * 4 + lane] = (float)((int)((word >> (v * 4)) & 15u) - 8) * sc;
        }
    }
}

static void cpu_matvec_q4(const uint8_t *w, const float *x, const float *bias,
                          float *y, int M, int K, uint32_t act_flag) {
    int ng = K / 32;
    size_t tb = (size_t)ng * 80u;
    for (int r0 = 0; r0 < M; r0 += 4) {
        const uint8_t *tile = w + (size_t)(r0 / 4) * tb;
        float acc[4] = {0, 0, 0, 0};
        for (int g = 0; g < ng; g++) {
            const uint8_t *gp = tile + (size_t)g * 80u;
            const float *xg = x + g * 32;
            float sc[4];
            for (int r = 0; r < 4; r++) sc[r] = bef32(gp + r * 4);
            for (int r = 0; r < 4; r++) {
                const uint8_t *pk = gp + 16 + r * 16;
                float s = 0.0f;
                for (int lane = 0; lane < 4; lane++) {
                    uint32_t word; memcpy(&word, pk + lane * 4, 4); word = be32(word);
                    for (int v = 0; v < 8; v++) s += (float)((int)((word >> (v * 4)) & 15u) - 8) * xg[v * 4 + lane];
                }
                acc[r] += s * sc[r];
            }
        }
        for (int r = 0; r < 4; r++) {
            float v = acc[r] + (bias ? bias[r0 + r] : 0.0f);
            if (act_flag == CELL_ACT_GELU_TANH) v = gelu_f(v);
            y[r0 + r] = v;
        }
    }
}

static void cpu_gemm_q4(const uint8_t *w, const float *x, const float *bias,
                        float *y, int B, int M, int K, int out_stride, uint32_t act_flag) {
    for (int b = 0; b < B; b++)
        cpu_matvec_q4(w, x + (size_t)b * K, bias, y + (size_t)b * out_stride, M, K, act_flag);
}

static void cpu_q8_attn(const float *q, const uint8_t *kq8, const uint8_t *vq8,
                        const float *ksc, const float *vsc, float *o,
                        int n_heads, int q_count, int seq_len, int stride_n) {
    float scores[ENC_N];
    for (int h = 0; h < n_heads; h++) {
        const float   *qh = q   + (size_t)h * (q_count > 1 ? stride_n : 1) * 64;
        float         *oh = o   + (size_t)h * (q_count > 1 ? stride_n : 1) * 64;
        const uint8_t *kh = kq8 + (size_t)h * stride_n * 64;
        const uint8_t *vh = vq8 + (size_t)h * stride_n * 64;
        const float   *ks = ksc + (size_t)h * stride_n;
        const float   *vs = vsc + (size_t)h * stride_n;
        for (int qi = 0; qi < q_count; qi++) {
            const float *qv = qh + (size_t)qi * 64;
            float mx = -1e30f;
            for (int ki = 0; ki < seq_len; ki++) {
                const uint8_t *kv = kh + (size_t)ki * 64;
                float d = 0.0f;
                for (int c = 0; c < 64; c++) d += qv[c] * (float)((int)kv[c] - 128);
                float s = d * ks[ki] * 0.125f;
                scores[ki] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int ki = 0; ki < seq_len; ki++) { scores[ki] = expf(scores[ki] - mx); sum += scores[ki]; }
            float inv = 1.0f / sum;
            float *ov = oh + (size_t)qi * 64;
            memset(ov, 0, 64 * 4);
            for (int ki = 0; ki < seq_len; ki++) {
                float w = scores[ki] * inv;
                if (w > 1e-5f) {
                    float we = w * vs[ki];
                    const uint8_t *vv = vh + (size_t)ki * 64;
                    for (int c = 0; c < 64; c++) ov[c] += we * (float)((int)vv[c] - 128);
                }
            }
        }
    }
}

/* ==================== WAV Reader + Exact OpenAI Whisper Log-Mel ==================== */
static int load_wav_16k(const char *path, float *out_480k) {
    memset(out_480k, 0, (size_t)N_SAMPLES * sizeof(float));
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); exit(1); }
    fseek(fp, 0, SEEK_END);
    size_t fsz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf || fread(buf, 1, fsz, fp) != fsz) { perror("fread wav"); exit(1); }
    fclose(fp);

    if (fsz < 44 || memcmp(buf, "RIFF", 4) != 0 || memcmp(buf + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "FATAL: %s is not a valid WAV file\n", path); exit(1);
    }
    int channels = 1, sr = 16000, bits = 16;
    const uint8_t *pcm = NULL;
    size_t pcm_bytes = 0;
    size_t pos = 12;
    while (pos + 8 <= fsz) {
        uint32_t csz = le32(buf + pos + 4);
        if (memcmp(buf + pos, "fmt ", 4) == 0 && csz >= 16) {
            channels = (int)le16(buf + pos + 10);
            sr       = (int)le32(buf + pos + 12);
            bits     = (int)le16(buf + pos + 22);
        } else if (memcmp(buf + pos, "data", 4) == 0) {
            pcm = buf + pos + 8;
            pcm_bytes = (pos + 8 + csz <= fsz) ? csz : (fsz - pos - 8);
            break;
        }
        pos += 8 + csz + (csz & 1u);
    }
    if (!pcm || bits != 16) { fprintf(stderr, "FATAL: need 16-bit PCM WAV (got bits=%d)\n", bits); exit(1); }

    size_t n_in = pcm_bytes / (size_t)(2 * channels);
    float *mono = (float *)malloc(n_in * sizeof(float));
    for (size_t i = 0; i < n_in; i++) {
        float acc = 0.0f;
        for (int ch = 0; ch < channels; ch++) {
            int16_t s = (int16_t)le16(pcm + (i * (size_t)channels + (size_t)ch) * 2u);
            acc += (float)s / 32768.0f;
        }
        mono[i] = acc / (float)channels;
    }

    int n_out = 0;
    if (sr == 16000) {
        n_out = (int)(n_in > N_SAMPLES ? N_SAMPLES : n_in);
        memcpy(out_480k, mono, (size_t)n_out * sizeof(float));
    } else {
        double ratio = (double)sr / 16000.0;
        int est = (int)((double)n_in / ratio);
        n_out = est > N_SAMPLES ? N_SAMPLES : est;
        for (int i = 0; i < n_out; i++) {
            double src_f = (double)i * ratio;
            size_t i0 = (size_t)src_f;
            float frac = (float)(src_f - (double)i0);
            size_t i1 = (i0 + 1 < n_in) ? (i0 + 1) : (n_in - 1);
            out_480k[i] = mono[i0] * (1.0f - frac) + mono[i1] * frac;
        }
    }
    free(mono);
    free(buf);
    fprintf(stderr, "[cell-ear] Loaded WAV '%s' (%d Hz, %d ch, %.2fs audio)\n", path, sr, channels, (double)n_out / 16000.0);
    return n_out;
}

static void compute_log_mel(const float *pcm_480k, int n_active_samples, const float *mel_fb_80x201,
                            float *mel_out_3000x80) {
    /* Precompute periodic Hann window & DFT trig tables [201 x 400] */
    float hann[N_FFT];
    for (int i = 0; i < N_FFT; i++) hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)N_FFT));

    float *cos_tbl = (float *)alloc_aligned128((size_t)N_FREQS * N_FFT * 4);
    float *sin_tbl = (float *)alloc_aligned128((size_t)N_FREQS * N_FFT * 4);
    for (int k = 0; k < N_FREQS; k++) {
        float w = 2.0f * (float)M_PI * (float)k / (float)N_FFT;
        for (int n = 0; n < N_FFT; n++) {
            cos_tbl[k * N_FFT + n] = cosf(w * (float)n);
            sin_tbl[k * N_FFT + n] = sinf(w * (float)n);
        }
    }

    int active_frames = (n_active_samples + 200) / HOP_LEN + 2;
    if (active_frames > N_FRAMES) active_frames = N_FRAMES;

    float frame[N_FFT] __attribute__((aligned(16)));
    float power[N_FREQS];
    float max_log = -1e30f;

    for (int t = 0; t < N_FRAMES; t++) {
        float *dst = mel_out_3000x80 + (size_t)t * N_MELS;
        if (t >= active_frames) {
            for (int m = 0; m < N_MELS; m++) dst[m] = -10.0f;
            continue;
        }
        int center = t * HOP_LEN;
        for (int i = 0; i < N_FFT; i++) {
            int idx = center + i - (N_FFT / 2);
            if (idx < 0) idx = -idx; /* reflect pad */
            else if (idx >= N_SAMPLES) idx = 2 * (N_SAMPLES - 1) - idx;
            frame[i] = pcm_480k[idx] * hann[i];
        }
        for (int k = 0; k < N_FREQS; k++) {
            const float *ct = cos_tbl + (size_t)k * N_FFT;
            const float *st = sin_tbl + (size_t)k * N_FFT;
            float re = 0.0f, im = 0.0f;
#ifdef __ALTIVEC__
            vector float vre = {0,0,0,0}, vim = {0,0,0,0};
            for (int n = 0; n < N_FFT; n += 4) {
                vector float vf = *(const vector float *)(frame + n);
                vre = vec_madd(vf, *(const vector float *)(ct + n), vre);
                vim = vec_madd(vf, *(const vector float *)(st + n), vim);
            }
            float tr[4] __attribute__((aligned(16))), ti[4] __attribute__((aligned(16)));
            *(vector float *)tr = vre; *(vector float *)ti = vim;
            re = (tr[0] + tr[1]) + (tr[2] + tr[3]);
            im = (ti[0] + ti[1]) + (ti[2] + ti[3]);
#else
            for (int n = 0; n < N_FFT; n++) { re += frame[n] * ct[n]; im += frame[n] * st[n]; }
#endif
            power[k] = re * re + im * im;
        }
        for (int m = 0; m < N_MELS; m++) {
            const float *fb = mel_fb_80x201 + (size_t)m * N_FREQS;
            float e = 0.0f;
            for (int k = 0; k < N_FREQS; k++) e += fb[k] * power[k];
            if (e < 1e-10f) e = 1e-10f;
            float lg = log10f(e);
            dst[m] = lg;
            if (lg > max_log) max_log = lg;
        }
    }
    float floor_v = max_log - 8.0f;
    for (int i = 0; i < N_FRAMES * N_MELS; i++) {
        float v = mel_out_3000x80[i];
        if (v < floor_v) v = floor_v;
        mel_out_3000x80[i] = (v + 4.0f) * 0.25f;
    }
    free(cos_tbl);
    free(sin_tbl);
}

/* ==================== Whisper Vocab & Official Suppress Mask ==================== */
typedef struct {
    uint32_t vocab_size;
    char **pieces;
    uint16_t *lens;
} wvoc_t;

static void wvoc_load(wvoc_t *v, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); exit(1); }
    fseek(fp, 0, SEEK_END); size_t sz = (size_t)ftell(fp); fseek(fp, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf || fread(buf, 1, sz, fp) != sz) { perror("fread wvoc"); exit(1); }
    fclose(fp);
    if (memcmp(buf, "WVOC", 4) != 0) { fprintf(stderr, "FATAL: bad wvoc magic\n"); exit(1); }
    const uint8_t *p = buf + 4;
    uint32_t vs; memcpy(&vs, p, 4); p += 4;
    v->vocab_size = be32(vs);
    v->pieces = (char **)calloc(v->vocab_size, sizeof(char *));
    v->lens   = (uint16_t *)calloc(v->vocab_size, sizeof(uint16_t));
    for (uint32_t i = 0; i < v->vocab_size; i++) {
        uint16_t ln; memcpy(&ln, p, 2); p += 2; ln = be16(ln);
        v->lens[i] = ln;
        v->pieces[i] = (char *)malloc((size_t)ln + 1);
        memcpy(v->pieces[i], p, ln);
        v->pieces[i][ln] = '\0';
        p += ln;
    }
    free(buf);
}

static void build_suppress_bitmap(uint8_t *bits, int vocab_size, int is_first_token) {
    static const uint32_t supp_ids[] = {
        1,2,7,8,9,10,14,25,26,27,28,29,31,58,59,60,61,62,63,90,91,92,93,357,366,438,532,685,705,796,
        930,1058,1220,1267,1279,1303,1343,1377,1391,1635,1782,1875,2162,2361,2488,3467,4008,4211,4600,
        4808,5299,5855,6329,7203,9609,9959,10563,10786,11420,11709,11907,13163,13697,13700,14808,15306,
        16410,16791,17992,19203,19510,20724,22305,22935,27007,30109,30420,33409,34949,40283,40493,40549,
        47282,49146,50257,50357,50358,50359,50360,50361,50362
    };
    memset(bits, 0, (size_t)((vocab_size + 7) / 8) + 64u);
    for (size_t i = 0; i < sizeof(supp_ids) / sizeof(supp_ids[0]); i++) {
        uint32_t id = supp_ids[i];
        bits[id >> 3] |= (uint8_t)(1u << (id & 7));
    }
    /* Suppress all timestamp tokens >= 50363 */
    for (int id = 50363; id < vocab_size; id++) bits[id >> 3] |= (uint8_t)(1u << (id & 7));
    if (is_first_token) {
        bits[220 >> 3] |= (uint8_t)(1u << (220 & 7));
        bits[TOK_EOT >> 3] |= (uint8_t)(1u << (TOK_EOT & 7));
    }
}

int main(int argc, char **argv) {
    const char *model_path = "weights/whisper-tiny-en.cbin";
    const char *voc_path   = "weights/whisper.wvoc";
    const char *spu_path   = "spu/cell_ear_spu.elf";
    const char *wav_path   = NULL;
    int ppe_only = 0;
    int max_tokens = 128;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) voc_path = argv[++i];
        else if (strcmp(argv[i], "--spu") == 0 && i + 1 < argc) spu_path = argv[++i];
        else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) wav_path = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ppe-only") == 0) ppe_only = 1;
        else if (argv[i][0] != '-') wav_path = argv[i];
    }
    if (!wav_path) { fprintf(stderr, "usage: %s --wav <audio.wav> [--model ...] [--vocab ...] [--spu ...]\n", argv[0]); return 1; }

    int use_spe = !ppe_only;
#ifndef USE_CELL_SPE
    use_spe = 0;
    (void)use_spe;
    (void)spu_path;
#endif

    double t_start = now_sec();
    int fd = open(model_path, O_RDONLY);
    if (fd < 0) { perror(model_path); return 1; }
    struct stat st; fstat(fd, &st);
    size_t map_sz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, map_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }
    close(fd);
    (void)mlock(base, map_sz);

    const uint32_t *h = (const uint32_t *)base;
    if (be32(h[0]) != CELL_WHISPER_MAGIC) { fprintf(stderr, "FATAL: bad whisper magic\n"); return 1; }
    int D = (int)be32(h[2]), FFN = (int)be32(h[3]), NE = (int)be32(h[4]), ND = (int)be32(h[5]);
    int NH = (int)be32(h[6]), HD = (int)be32(h[7]), MSRC = (int)be32(h[9]), MTGT = (int)be32(h[10]), V = (int)be32(h[11]);
    uint64_t off_mel    = read_u64_be_pair(h, 12);
    uint64_t off_front  = read_u64_be_pair(h, 14);
    uint64_t off_enc    = read_u64_be_pair(h, 16);
    uint64_t enc_stride = read_u64_be_pair(h, 18);
    uint64_t off_dec    = read_u64_be_pair(h, 20);
    uint64_t dec_stride = read_u64_be_pair(h, 22);
    uint64_t off_embed  = read_u64_be_pair(h, 24);

    wvoc_t voc;
    wvoc_load(&voc, voc_path);

#ifdef USE_CELL_SPE
    spe_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    if (use_spe) {
        spe_pool_init(&pool, spu_path);
        fprintf(stderr, "[cell-ear] 6x Cell SPE pool active (MMIO=%d, 1 head/SPE)\n", pool.mmio_ok);
    }
#endif
    double t_load = now_sec() - t_start;

    /* 1. Audio -> Log-Mel [3000 x 80] */
    double t_mel0 = now_sec();
    float *pcm = (float *)alloc_aligned128((size_t)N_SAMPLES * 4);
    int n_active = load_wav_16k(wav_path, pcm);
    float *mel_fb = (float *)alloc_aligned128(N_MELS * N_FREQS * 4);
    load_be_f32_array(base + off_mel, mel_fb, N_MELS * N_FREQS);
    float *mel = (float *)alloc_aligned128((size_t)(N_FRAMES + 2) * N_MELS * 4); /* +2 zero pad frames (t=-1, t=3000) */
    compute_log_mel(pcm, n_active, mel_fb, mel + N_MELS);
    free(pcm); free(mel_fb);
    double t_mel = now_sec() - t_mel0;

    /* 2. Frontend Conv1 (80->384, k=3) + Conv2 (384->384, k=3, stride=2 on 6x SPE!) + pos_emb */
    double t_enc0 = now_sec();
    const uint8_t *fp = base + off_front;
    float *c1_w = (float *)alloc_aligned128((size_t)D * N_MELS * 3 * 4);
    float *c1_b = (float *)alloc_aligned128((size_t)D * 4);
    load_be_f32_array(fp, c1_w, (size_t)D * N_MELS * 3); fp += (size_t)D * N_MELS * 3 * 4;
    load_be_f32_array(fp, c1_b, D); fp += (size_t)D * 4;
    fp = base + align128((size_t)(fp - base));
    const uint8_t *c2_q4 = fp;
    fp += align128(q4_matrix_bytes(D, 3 * D));
    float *c2_b = (float *)alloc_aligned128((size_t)D * 4);
    float *enc_pos = (float *)alloc_aligned128((size_t)MSRC * D * 4);
    float *enc_ln_w = (float *)alloc_aligned128((size_t)D * 4);
    float *enc_ln_b = (float *)alloc_aligned128((size_t)D * 4);
    float *dec_pos = (float *)alloc_aligned128((size_t)MTGT * D * 4);
    float *dec_ln_w = (float *)alloc_aligned128((size_t)D * 4);
    float *dec_ln_b = (float *)alloc_aligned128((size_t)D * 4);
    load_be_f32_array(fp, c2_b, D); fp += (size_t)D * 4;
    load_be_f32_array(fp, enc_pos, (size_t)MSRC * D); fp += (size_t)MSRC * D * 4;
    load_be_f32_array(fp, enc_ln_w, D); fp += (size_t)D * 4;
    load_be_f32_array(fp, enc_ln_b, D); fp += (size_t)D * 4;
    load_be_f32_array(fp, dec_pos, (size_t)MTGT * D); fp += (size_t)MTGT * D * 4;
    load_be_f32_array(fp, dec_ln_w, D); fp += (size_t)D * 4;
    load_be_f32_array(fp, dec_ln_b, D);

    /* Conv1 output padded with 1 zero frame on each end: [3002 x 384] */
    float *c1_out = (float *)alloc_aligned128((size_t)(N_FRAMES + 2) * D * 4);
    for (int t = 0; t < N_FRAMES; t++) {
        const float *win = mel + (size_t)t * N_MELS; /* 3 contiguous frames [t-1, t, t+1] = 240 floats! */
        float *dst = c1_out + (size_t)(t + 1) * D;
        for (int o = 0; o < D; o++) {
            const float *wo = c1_w + (size_t)o * (3 * N_MELS);
            float sum = c1_b[o];
#ifdef __ALTIVEC__
            vector float va = {0,0,0,0};
            for (int k = 0; k < 240; k += 4) va = vec_madd(*(const vector float *)(win + k), *(const vector float *)(wo + k), va);
            float tb[4] __attribute__((aligned(16))); *(vector float *)tb = va;
            sum += (tb[0] + tb[1]) + (tb[2] + tb[3]);
#else
            for (int k = 0; k < 240; k++) sum += win[k] * wo[k];
#endif
            dst[o] = gelu_f(sum);
        }
    }
    free(mel); free(c1_w); free(c1_b);

    /* Conv2 (stride=2 -> 1500 frames) via 6-SPE GEMM_Q4 with fused GELU! */
    float *enc_x = (float *)alloc_aligned128((size_t)MSRC * D * 4);
    float *c2_in = (float *)alloc_aligned128((size_t)128 * (3 * D) * 4);
    for (int t0 = 0; t0 < MSRC; t0 += 128) {
        int bn = MSRC - t0; if (bn > 128) bn = 128;
        for (int i = 0; i < bn; i++) {
            int src_t = (t0 + i) * 2; /* padded offset: c1_out[src_t..src_t+2] = [2*t-1, 2*t, 2*t+1]! */
            memcpy(c2_in + (size_t)i * (3 * D), c1_out + (size_t)src_t * D, (size_t)(3 * D) * 4);
        }
#ifdef USE_CELL_SPE
        if (use_spe) spe_gemm_q4(&pool, c2_q4, c2_in, c2_b, enc_x + (size_t)t0 * D, bn, D, 3 * D, D, CELL_ACT_GELU_TANH);
        else
#endif
            cpu_gemm_q4(c2_q4, c2_in, c2_b, enc_x + (size_t)t0 * D, bn, D, 3 * D, D, CELL_ACT_GELU_TANH);
    }
    for (int i = 0; i < MSRC * D; i++) enc_x[i] += enc_pos[i];
    free(c1_out); free(c2_in); free(c2_b); free(enc_pos);

    /* 3. 4 Whisper Encoder Layers (6x Cell SPE) */
    float   *enc_norm = (float *)alloc_aligned128((size_t)MSRC * D * 4);
    float   *q_h      = (float *)alloc_aligned128((size_t)NH * ENC_STRIDE * HD * 4);
    float   *o_h      = (float *)alloc_aligned128((size_t)NH * ENC_STRIDE * HD * 4);
    uint8_t *k_q8     = (uint8_t *)alloc_aligned128((size_t)NH * ENC_STRIDE * HD);
    uint8_t *v_q8     = (uint8_t *)alloc_aligned128((size_t)NH * ENC_STRIDE * HD);
    float   *k_sc     = (float *)alloc_aligned128((size_t)NH * ENC_STRIDE * 4);
    float   *v_sc     = (float *)alloc_aligned128((size_t)NH * ENC_STRIDE * 4);
    float   *chunk    = (float *)alloc_aligned128((size_t)128 * FFN * 4);
    float   *chunk2   = (float *)alloc_aligned128((size_t)128 * D * 4);
    float   *vec_tmp  = (float *)alloc_aligned128((size_t)(16 * D + FFN) * 4);

    size_t enc_bias_bytes = align128((size_t)(4 * D + 3 * D + D + FFN + D) * 4u);
    size_t eo_qkv = enc_bias_bytes;
    size_t eo_o   = eo_qkv + align128(q4_matrix_bytes(3 * D, D));
    size_t eo_fc1 = eo_o   + align128(q4_matrix_bytes(D, D));
    size_t eo_fc2 = eo_fc1 + align128(q4_matrix_bytes(FFN, D));

    for (int l = 0; l < NE; l++) {
        const uint8_t *lb = base + off_enc + (uint64_t)l * enc_stride;
        load_be_f32_array(lb, vec_tmp, (size_t)(4 * D + 3 * D + D + FFN + D));
        float *ln1_w = vec_tmp, *ln1_b = ln1_w + D, *ln2_w = ln1_b + D, *ln2_b = ln2_w + D;
        float *b_qkv = ln2_b + D, *b_o = b_qkv + 3 * D, *b_fc1 = b_o + D, *b_fc2 = b_fc1 + FFN;

        for (int t = 0; t < MSRC; t++) layernorm_row(enc_norm + (size_t)t * D, enc_x + (size_t)t * D, ln1_w, ln1_b, D);

        for (int t0 = 0; t0 < MSRC; t0 += 128) {
            int bn = MSRC - t0; if (bn > 128) bn = 128;
#ifdef USE_CELL_SPE
            if (use_spe) spe_gemm_q4(&pool, lb + eo_qkv, enc_norm + (size_t)t0 * D, b_qkv, chunk, bn, 3 * D, D, 3 * D, CELL_ACT_NONE);
            else
#endif
                cpu_gemm_q4(lb + eo_qkv, enc_norm + (size_t)t0 * D, b_qkv, chunk, bn, 3 * D, D, 3 * D, CELL_ACT_NONE);

            for (int i = 0; i < bn; i++) {
                int t = t0 + i;
                const float *row = chunk + (size_t)i * (3 * D);
                for (int hd = 0; hd < NH; hd++) {
                    memcpy(q_h + ((size_t)hd * ENC_STRIDE + t) * HD, row + hd * HD, (size_t)HD * 4);
                    quantize_q8_vec64(row + D + hd * HD, k_q8 + ((size_t)hd * ENC_STRIDE + t) * HD, &k_sc[(size_t)hd * ENC_STRIDE + t]);
                    quantize_q8_vec64(row + 2 * D + hd * HD, v_q8 + ((size_t)hd * ENC_STRIDE + t) * HD, &v_sc[(size_t)hd * ENC_STRIDE + t]);
                }
            }
        }

#ifdef USE_CELL_SPE
        if (use_spe) spe_enc_attn(&pool, q_h, k_q8, v_q8, k_sc, v_sc, o_h, MSRC, ENC_STRIDE);
        else
#endif
            cpu_q8_attn(q_h, k_q8, v_q8, k_sc, v_sc, o_h, NH, MSRC, MSRC, ENC_STRIDE);

        for (int t = 0; t < MSRC; t++) {
            float *dst = enc_norm + (size_t)t * D;
            for (int hd = 0; hd < NH; hd++) memcpy(dst + hd * HD, o_h + ((size_t)hd * ENC_STRIDE + t) * HD, (size_t)HD * 4);
        }

        for (int t0 = 0; t0 < MSRC; t0 += 128) {
            int bn = MSRC - t0; if (bn > 128) bn = 128;
#ifdef USE_CELL_SPE
            if (use_spe) spe_gemm_q4(&pool, lb + eo_o, enc_norm + (size_t)t0 * D, b_o, chunk2, bn, D, D, D, CELL_ACT_NONE);
            else
#endif
                cpu_gemm_q4(lb + eo_o, enc_norm + (size_t)t0 * D, b_o, chunk2, bn, D, D, D, CELL_ACT_NONE);
            float *xp = enc_x + (size_t)t0 * D;
            for (int i = 0; i < bn * D; i++) xp[i] += chunk2[i];
        }

        for (int t = 0; t < MSRC; t++) layernorm_row(enc_norm + (size_t)t * D, enc_x + (size_t)t * D, ln2_w, ln2_b, D);
        for (int t0 = 0; t0 < MSRC; t0 += 128) {
            int bn = MSRC - t0; if (bn > 128) bn = 128;
#ifdef USE_CELL_SPE
            if (use_spe) {
                spe_gemm_q4(&pool, lb + eo_fc1, enc_norm + (size_t)t0 * D, b_fc1, chunk, bn, FFN, D, FFN, CELL_ACT_GELU_TANH);
                spe_gemm_q4(&pool, lb + eo_fc2, chunk, b_fc2, chunk2, bn, D, FFN, D, CELL_ACT_NONE);
            } else
#endif
            {
                cpu_gemm_q4(lb + eo_fc1, enc_norm + (size_t)t0 * D, b_fc1, chunk, bn, FFN, D, FFN, CELL_ACT_GELU_TANH);
                cpu_gemm_q4(lb + eo_fc2, chunk, b_fc2, chunk2, bn, D, FFN, D, CELL_ACT_NONE);
            }
            float *xp = enc_x + (size_t)t0 * D;
            for (int i = 0; i < bn * D; i++) xp[i] += chunk2[i];
        }
    }

    for (int t = 0; t < MSRC; t++) layernorm_row(enc_x + (size_t)t * D, enc_x + (size_t)t * D, enc_ln_w, enc_ln_b, D);
    free(enc_norm); free(q_h); free(o_h); free(k_q8); free(v_q8); free(k_sc); free(v_sc);
    double t_enc = now_sec() - t_enc0;

    /* 4. Precompute Decoder Cross-Attention Q8 KV for all 4 layers (4.4 MiB total!) */
    double t_ckv0 = now_sec();
    size_t dec_bias_floats = (size_t)(6 * D + 4 * D + 4 * D + FFN + D);
    size_t dec_bias_bytes  = align128(dec_bias_floats * 4u);
    size_t do_sqkv = dec_bias_bytes;
    size_t do_so   = do_sqkv + align128(q4_matrix_bytes(3 * D, D));
    size_t do_cq   = do_so   + align128(q4_matrix_bytes(D, D));
    size_t do_ckv  = do_cq   + align128(q4_matrix_bytes(D, D));
    size_t do_co   = do_ckv  + align128(q4_matrix_bytes(2 * D, D));
    size_t do_fc1  = do_co   + align128(q4_matrix_bytes(D, D));
    size_t do_fc2  = do_fc1  + align128(q4_matrix_bytes(FFN, D));

    size_t cross_kv_layer_b = (size_t)NH * ENC_STRIDE * HD;
    size_t cross_sc_layer_f = (size_t)NH * ENC_STRIDE;
    uint8_t *ck_q8 = (uint8_t *)alloc_aligned128((size_t)ND * cross_kv_layer_b);
    uint8_t *cv_q8 = (uint8_t *)alloc_aligned128((size_t)ND * cross_kv_layer_b);
    float   *ck_sc = (float *)alloc_aligned128((size_t)ND * cross_sc_layer_f * 4);
    float   *cv_sc = (float *)alloc_aligned128((size_t)ND * cross_sc_layer_f * 4);

    for (int l = 0; l < ND; l++) {
        const uint8_t *lb = base + off_dec + (uint64_t)l * dec_stride;
        load_be_f32_array(lb, vec_tmp, dec_bias_floats);
        float *b_ckv = vec_tmp + 11 * D; /* b_cross_k (zeros) + b_cross_v */
        for (int t0 = 0; t0 < MSRC; t0 += 128) {
            int bn = MSRC - t0; if (bn > 128) bn = 128;
#ifdef USE_CELL_SPE
            if (use_spe) spe_gemm_q4(&pool, lb + do_ckv, enc_x + (size_t)t0 * D, b_ckv, chunk, bn, 2 * D, D, 2 * D, CELL_ACT_NONE);
            else
#endif
                cpu_gemm_q4(lb + do_ckv, enc_x + (size_t)t0 * D, b_ckv, chunk, bn, 2 * D, D, 2 * D, CELL_ACT_NONE);
            for (int i = 0; i < bn; i++) {
                int t = t0 + i;
                const float *row = chunk + (size_t)i * (2 * D);
                for (int hd = 0; hd < NH; hd++) {
                    quantize_q8_vec64(row + hd * HD,
                                      ck_q8 + (size_t)l * cross_kv_layer_b + ((size_t)hd * ENC_STRIDE + t) * HD,
                                      &ck_sc[(size_t)l * cross_sc_layer_f + (size_t)hd * ENC_STRIDE + t]);
                    quantize_q8_vec64(row + D + hd * HD,
                                      cv_q8 + (size_t)l * cross_kv_layer_b + ((size_t)hd * ENC_STRIDE + t) * HD,
                                      &cv_sc[(size_t)l * cross_sc_layer_f + (size_t)hd * ENC_STRIDE + t]);
                }
            }
        }
    }
    free(enc_x); free(chunk); free(chunk2);
    double t_ckv = now_sec() - t_ckv0;

    /* 5. Autoregressive Whisper Decoder (4 layers, 6x SPE!) */
    double t_dec0 = now_sec();
    size_t self_kv_layer_b = (size_t)NH * DEC_STRIDE * HD;
    size_t self_sc_layer_f = (size_t)NH * DEC_STRIDE;
    uint8_t *sk_q8 = (uint8_t *)alloc_aligned128((size_t)ND * self_kv_layer_b);
    uint8_t *sv_q8 = (uint8_t *)alloc_aligned128((size_t)ND * self_kv_layer_b);
    float   *sk_sc = (float *)alloc_aligned128((size_t)ND * self_sc_layer_f * 4);
    float   *sv_sc = (float *)alloc_aligned128((size_t)ND * self_sc_layer_f * 4);

    float *dx = (float *)alloc_aligned128((size_t)D * 4);
    float *dxb = (float *)alloc_aligned128((size_t)D * 4);
    float *dqkv = (float *)alloc_aligned128((size_t)(3 * D) * 4);
    float *datt = (float *)alloc_aligned128((size_t)D * 4);
    float *dffn = (float *)alloc_aligned128((size_t)FFN * 4);
    float *logits = (float *)alloc_aligned128((size_t)V * 4);
    uint8_t *supp_first = (uint8_t *)alloc_aligned128((size_t)((V + 7) / 8) + 128u);
    uint8_t *supp_rest  = (uint8_t *)alloc_aligned128((size_t)((V + 7) / 8) + 128u);
    build_suppress_bitmap(supp_first, V, 1);
    build_suppress_bitmap(supp_rest,  V, 0);

    /* Load all 4 decoder layers' biases/norms once into RAM (~44 KB) */
    float *dec_params = (float *)alloc_aligned128((size_t)ND * dec_bias_floats * 4);
    for (int l = 0; l < ND; l++)
        load_be_f32_array(base + off_dec + (uint64_t)l * dec_stride, dec_params + (size_t)l * dec_bias_floats, dec_bias_floats);

    uint32_t prompt[2] = { TOK_SOT, TOK_NOTIMESTAMPS };
    uint32_t tok = prompt[0];
    int gen = 0;

    for (int pos = 0; pos < max_tokens + 2 && pos < MTGT; pos++) {
        dequant_row_q4(base + off_embed, (int)tok, D, dx);
        const float *dp = dec_pos + (size_t)pos * D;
        for (int i = 0; i < D; i++) dx[i] += dp[i];

        for (int l = 0; l < ND; l++) {
            const uint8_t *lb = base + off_dec + (uint64_t)l * dec_stride;
            const float *p = dec_params + (size_t)l * dec_bias_floats;
            const float *ln_s_w = p,         *ln_s_b = p + D;
            const float *ln_c_w = p + 2 * D, *ln_c_b = p + 3 * D;
            const float *ln_m_w = p + 4 * D, *ln_m_b = p + 5 * D;
            const float *b_sqkv = p + 6 * D, *b_so   = p + 9 * D;
            const float *b_cq   = p + 10 * D,*b_co   = p + 13 * D;
            const float *b_fc1  = p + 14 * D,*b_fc2  = p + 14 * D + FFN;

            /* 1) Causal Self-Attention */
            layernorm_row(dxb, dx, ln_s_w, ln_s_b, D);
#ifdef USE_CELL_SPE
            if (use_spe) spe_gemm_q4(&pool, lb + do_sqkv, dxb, b_sqkv, dqkv, 1, 3 * D, D, 3 * D, CELL_ACT_NONE);
            else
#endif
                cpu_matvec_q4(lb + do_sqkv, dxb, b_sqkv, dqkv, 3 * D, D, CELL_ACT_NONE);

            for (int hd = 0; hd < NH; hd++) {
                quantize_q8_vec64(dqkv + D + hd * HD,
                                  sk_q8 + (size_t)l * self_kv_layer_b + ((size_t)hd * DEC_STRIDE + pos) * HD,
                                  &sk_sc[(size_t)l * self_sc_layer_f + (size_t)hd * DEC_STRIDE + pos]);
                quantize_q8_vec64(dqkv + 2 * D + hd * HD,
                                  sv_q8 + (size_t)l * self_kv_layer_b + ((size_t)hd * DEC_STRIDE + pos) * HD,
                                  &sv_sc[(size_t)l * self_sc_layer_f + (size_t)hd * DEC_STRIDE + pos]);
            }
#ifdef USE_CELL_SPE
            if (use_spe) spe_dec_attn(&pool, dqkv,
                                      sk_q8 + (size_t)l * self_kv_layer_b, sv_q8 + (size_t)l * self_kv_layer_b,
                                      sk_sc + (size_t)l * self_sc_layer_f, sv_sc + (size_t)l * self_sc_layer_f,
                                      datt, pos + 1, DEC_STRIDE);
            else
#endif
                cpu_q8_attn(dqkv, sk_q8 + (size_t)l * self_kv_layer_b, sv_q8 + (size_t)l * self_kv_layer_b,
                            sk_sc + (size_t)l * self_sc_layer_f, sv_sc + (size_t)l * self_sc_layer_f,
                            datt, NH, 1, pos + 1, DEC_STRIDE);

#ifdef USE_CELL_SPE
            if (use_spe) spe_gemm_q4(&pool, lb + do_so, datt, b_so, dxb, 1, D, D, D, CELL_ACT_NONE);
            else
#endif
                cpu_matvec_q4(lb + do_so, datt, b_so, dxb, D, D, CELL_ACT_NONE);
            for (int i = 0; i < D; i++) dx[i] += dxb[i];

            /* 2) Cross-Attention over 1500 encoder audio frames */
            layernorm_row(dxb, dx, ln_c_w, ln_c_b, D);
#ifdef USE_CELL_SPE
            if (use_spe) {
                spe_gemm_q4(&pool, lb + do_cq, dxb, b_cq, dqkv, 1, D, D, D, CELL_ACT_NONE);
                spe_dec_attn(&pool, dqkv,
                             ck_q8 + (size_t)l * cross_kv_layer_b, cv_q8 + (size_t)l * cross_kv_layer_b,
                             ck_sc + (size_t)l * cross_sc_layer_f, cv_sc + (size_t)l * cross_sc_layer_f,
                             datt, MSRC, ENC_STRIDE);
                spe_gemm_q4(&pool, lb + do_co, datt, b_co, dxb, 1, D, D, D, CELL_ACT_NONE);
            } else
#endif
            {
                cpu_matvec_q4(lb + do_cq, dxb, b_cq, dqkv, D, D, CELL_ACT_NONE);
                cpu_q8_attn(dqkv, ck_q8 + (size_t)l * cross_kv_layer_b, cv_q8 + (size_t)l * cross_kv_layer_b,
                            ck_sc + (size_t)l * cross_sc_layer_f, cv_sc + (size_t)l * cross_sc_layer_f,
                            datt, NH, 1, MSRC, ENC_STRIDE);
                cpu_matvec_q4(lb + do_co, datt, b_co, dxb, D, D, CELL_ACT_NONE);
            }
            for (int i = 0; i < D; i++) dx[i] += dxb[i];

            /* 3) MLP (FC1+GELU -> FC2) */
            layernorm_row(dxb, dx, ln_m_w, ln_m_b, D);
#ifdef USE_CELL_SPE
            if (use_spe) {
                spe_gemm_q4(&pool, lb + do_fc1, dxb, b_fc1, dffn, 1, FFN, D, FFN, CELL_ACT_GELU_TANH);
                spe_gemm_q4(&pool, lb + do_fc2, dffn, b_fc2, dxb, 1, D, FFN, D, CELL_ACT_NONE);
            } else
#endif
            {
                cpu_matvec_q4(lb + do_fc1, dxb, b_fc1, dffn, FFN, D, CELL_ACT_GELU_TANH);
                cpu_matvec_q4(lb + do_fc2, dffn, b_fc2, dxb, D, FFN, CELL_ACT_NONE);
            }
            for (int i = 0; i < D; i++) dx[i] += dxb[i];
        }

        if (pos == 0) { tok = prompt[1]; continue; }

        layernorm_row(dxb, dx, dec_ln_w, dec_ln_b, D);
        const uint8_t *supp = (gen == 0) ? supp_first : supp_rest;
        uint32_t next_tok = 0;
#ifdef USE_CELL_SPE
        if (use_spe) {
            next_tok = spe_lm_argmax(&pool, base + off_embed, dxb, supp, V, D);
        } else
#endif
        {
            cpu_matvec_q4(base + off_embed, dxb, NULL, logits, V, D, CELL_ACT_NONE);
            float bv = -1e30f;
            for (int i = 0; i < V; i++) {
                if ((supp[i >> 3] >> (i & 7)) & 1u) continue;
                if (logits[i] > bv) { bv = logits[i]; next_tok = (uint32_t)i; }
            }
        }
        if (next_tok == TOK_EOT) break;
        if (next_tok < voc.vocab_size) {
            fwrite(voc.pieces[next_tok], 1, voc.lens[next_tok], stdout);
            fflush(stdout);
        }
        tok = next_tok;
        gen++;
    }
    printf("\n");
    double t_dec = now_sec() - t_dec0;
    double t_tot = t_mel + t_enc + t_ckv + t_dec;
    fprintf(stderr,
            "[cell-ear] Whisper-tiny.en: %.2fs total (load=%.2fs mel=%.2fs enc=%.2fs ckv=%.2fs dec=%.2fs -> %.1f tok/s, %d tok)\n",
            t_tot, t_load, t_mel, t_enc, t_ckv, t_dec, (gen > 0 && t_dec > 0.0) ? ((double)gen / t_dec) : 0.0, gen);

#ifdef USE_CELL_SPE
    if (use_spe) spe_pool_shutdown(&pool);
#endif
    (void)munlock(base, map_sz);
    munmap(base, map_sz);
    return 0;
}
