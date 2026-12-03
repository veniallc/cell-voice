/*
 * cell_speak.c - Bare-Metal Neural Text-to-Speech Engine (facebook/mms-tts-eng VITS)
 * for 2006 Sony PlayStation 3 (Cell Broadband Engine: PPE + 6x SPE).
 *
 * Zero espeak-ng, zero phonemizer, zero Python, zero ONNX Runtime, zero PyTorch!
 * Raw English text -> 6L Relative-Pos Text Encoder -> Stochastic Duration Predictor
 * -> 4L Reverse WaveNet Flow (6x SPE) -> HiFi-GAN Vocoder (6x SPE) -> 16 kHz PCM .wav!
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/cell_voice_ipc.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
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

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
static inline uint32_t be32(uint32_t x) { return x; }
static inline float bef32(const void *p) { float f; memcpy(&f, p, 4); return f; }
static inline void put_le16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static inline void put_le32(uint8_t *p, uint32_t v) { p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); p[3]=(uint8_t)(v>>24); }
#else
static inline uint32_t be32(uint32_t x) { return __builtin_bswap32(x); }
static inline float bef32(const void *p) { uint32_t u; memcpy(&u, p, 4); u = __builtin_bswap32(u); float f; memcpy(&f, &u, 4); return f; }
static inline void put_le16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static inline void put_le32(uint8_t *p, uint32_t v) { p[0]=(uint8_t)v; p[1]=(uint8_t)(v>>8); p[2]=(uint8_t)(v>>16); p[3]=(uint8_t)(v>>24); }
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
static inline void ppc_eieio(void) { __asm__ volatile("eieio" ::: "memory"); }
static inline void ppc_lwsync(void) { __asm__ volatile("lwsync" ::: "memory"); }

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

static void spe_conv1d_q8(spe_pool_t *pool, const uint8_t *w_q8, const float *scales,
                          const float *bias, const float *x, float *y,
                          int T, int C_in, int C_out, int K, int dil, int pad,
                          int lrelu_pre, int add_res) {
    pool->seq++;
    pool->job->ea_w     = (uint64_t)(uintptr_t)w_q8;
    pool->job->ea_x     = (uint64_t)(uintptr_t)x;
    pool->job->ea_aux0  = (uint64_t)(uintptr_t)scales;
    pool->job->ea_aux1  = (uint64_t)(uintptr_t)bias;
    pool->job->ea_y     = (uint64_t)(uintptr_t)y;
    pool->job->ea_stats = (uint64_t)(uintptr_t)pool->stats;
    pool->job->cmd      = CELL_CMD_TTS_CONV_Q8;
    pool->job->seq      = pool->seq;
    pool->job->M        = (uint32_t)C_out;
    pool->job->K        = (uint32_t)C_in;
    pool->job->p0       = (uint32_t)T;
    pool->job->p1       = ((uint32_t)K) | ((uint32_t)dil << 8) | ((uint32_t)pad << 16) | ((uint32_t)lrelu_pre << 24);
    pool->job->p2       = (uint32_t)add_res;
    pool->job->spe_count = CELL_VOICE_NUM_SPES;
    spe_pool_dispatch(pool);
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

/* ==================== CTTS Binary TOC Loader ==================== */
typedef struct {
    char name[80];
    uint32_t dtype, d0, d1, d2;
    uint64_t offset, nbytes;
    float   *f32_host; /* host-endian cached fp32 (scales for Q8, values for F32) */
    const uint8_t *q8_data;
} tentry_t;

typedef struct {
    uint8_t *base;
    size_t map_size;
    int n_entries;
    tentry_t *entries;
    int use_spe;
#ifdef USE_CELL_SPE
    spe_pool_t *pool;
#endif
} tts_model_t;

static void tts_load(tts_model_t *m, const char *path) {
    memset(m, 0, sizeof(*m));
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st; fstat(fd, &st);
    m->map_size = (size_t)st.st_size;
    m->base = (uint8_t *)mmap(NULL, m->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m->base == MAP_FAILED) { perror("mmap tts"); exit(1); }
    close(fd);
    (void)mlock(m->base, m->map_size);

    const uint32_t *h = (const uint32_t *)m->base;
    if (be32(h[0]) != CELL_TTS_MAGIC) { fprintf(stderr, "FATAL: bad CTTS magic\n"); exit(1); }
    m->n_entries = (int)be32(h[2]);
    m->entries = (tentry_t *)calloc((size_t)m->n_entries, sizeof(tentry_t));

    const uint8_t *p = m->base + 256;
    for (int i = 0; i < m->n_entries; i++) {
        tentry_t *e = &m->entries[i];
        memcpy(e->name, p, 80);
        uint32_t meta[8];
        memcpy(meta, p + 80, 32);
        p += 112;
        e->dtype  = be32(meta[0]);
        e->d0     = be32(meta[1]);
        e->d1     = be32(meta[2]);
        e->d2     = be32(meta[3]);
        e->offset = ((uint64_t)be32(meta[4]) << 32) | be32(meta[5]);
        e->nbytes = ((uint64_t)be32(meta[6]) << 32) | be32(meta[7]);

        if (e->dtype == 0) {
            size_t n = e->nbytes / 4u;
            e->f32_host = (float *)alloc_aligned128(n * 4u);
            const uint8_t *src = m->base + e->offset;
            for (size_t j = 0; j < n; j++) e->f32_host[j] = bef32(src + j * 4u);
        } else {
            /* Per-channel Q8: d0 fp32 scales (padded 128B) + d0*d1*d2 uint8 q8_data */
            e->f32_host = (float *)alloc_aligned128((size_t)e->d0 * 4u);
            const uint8_t *src = m->base + e->offset;
            for (uint32_t j = 0; j < e->d0; j++) e->f32_host[j] = bef32(src + j * 4u);
            e->q8_data = src + align128((size_t)e->d0 * 4u);
        }
    }
}

static const tentry_t *tfind(const tts_model_t *m, const char *name) {
    for (int i = 0; i < m->n_entries; i++)
        if (strcmp(m->entries[i].name, name) == 0) return &m->entries[i];
    fprintf(stderr, "FATAL: missing TTS tensor '%s'\n", name);
    exit(1);
}

/* ==================== Deterministic Seeded Gaussian PRNG ==================== */
static uint64_t g_rng = 0x123456789ABCDEF1ULL;
static float rand_uniform(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    return (float)((g_rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}
static float rand_normal(void) {
    float u1 = rand_uniform(); if (u1 < 1e-7f) u1 = 1e-7f;
    float u2 = rand_uniform();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}

/* ==================== Core Math Ops (Channel-Last [T, C]) ==================== */
static void layernorm_tc(float *x, const float *w, const float *b, int T, int C) {
    for (int t = 0; t < T; t++) {
        float *row = x + (size_t)t * C;
        float mean = 0.0f;
        for (int c = 0; c < C; c++) mean += row[c];
        mean /= (float)C;
        float var = 0.0f;
        for (int c = 0; c < C; c++) { float d = row[c] - mean; var += d * d; }
        float inv = 1.0f / sqrtf(var / (float)C + 1e-5f);
        for (int c = 0; c < C; c++) row[c] = (row[c] - mean) * inv * w[c] + b[c];
    }
}

static void linear_f32_tc(const float *x, const float *w, const float *b, float *y, int T, int C_in, int C_out) {
    for (int t = 0; t < T; t++) {
        const float *xr = x + (size_t)t * C_in;
        float *yr = y + (size_t)t * C_out;
        for (int o = 0; o < C_out; o++) {
            const float *wo = w + (size_t)o * C_in;
            float s = b ? b[o] : 0.0f;
            for (int c = 0; c < C_in; c++) s += xr[c] * wo[c];
            yr[o] = s;
        }
    }
}

static void conv1d_f32_tc(const float *x, const float *w_oik, const float *b, float *y,
                          int T, int C_in, int C_out, int K, int dil, int pad) {
    for (int t = 0; t < T; t++) {
        float *yr = y + (size_t)t * C_out;
        for (int o = 0; o < C_out; o++) {
            float s = b ? b[o] : 0.0f;
            for (int c = 0; c < C_in; c++) {
                const float *woc = w_oik + ((size_t)o * C_in + c) * K;
                for (int k = 0; k < K; k++) {
                    int st = t + (k - pad) * dil;
                    if (st >= 0 && st < T) s += x[(size_t)st * C_in + c] * woc[k];
                }
            }
            yr[o] = s;
        }
    }
}

/* Depthwise Conv1d (groups = C_in = C_out, w[C, 1, K]) */
static void dw_conv1d_f32_tc(const float *x, const float *w, const float *b, float *y,
                             int T, int C, int K, int dil, int pad) {
    for (int t = 0; t < T; t++) {
        float *yr = y + (size_t)t * C;
        for (int c = 0; c < C; c++) {
            float s = b ? b[c] : 0.0f;
            const float *wc = w + (size_t)c * K;
            for (int k = 0; k < K; k++) {
                int st = t + (k - pad) * dil;
                if (st >= 0 && st < T) s += x[(size_t)st * C + c] * wc[k];
            }
            yr[c] = s;
        }
    }
}

/* Dispatch Q8 Conv1d (runs on 6x Cell SPEs on PS3, CPU fallback on x86-64!) */
static void conv1d_q8_dispatch(const tts_model_t *m, const tentry_t *wt, const float *bias,
                               const float *x, float *y, int T, int dil, int pad,
                               int lrelu_pre, int add_res) {
    int C_out = (int)wt->d0, C_in = (int)wt->d1, K = (int)wt->d2;
#ifdef USE_CELL_SPE
    if (m->use_spe && (C_in % 32 == 0) && (C_out % 4 == 0) && (K * C_in <= 3072) && (C_out <= 512)) {
        spe_conv1d_q8(m->pool, wt->q8_data, wt->f32_host, bias, x, y,
                      T, C_in, C_out, K, dil, pad, lrelu_pre, add_res);
        return;
    }
#endif
    (void)m;
    size_t row_len = (size_t)K * (size_t)C_in;
    float *xt = (float *)malloc(row_len * 4);
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < K; k++) {
            int st = t + (k - pad) * dil;
            float *dst = xt + (size_t)k * C_in;
            if (st >= 0 && st < T) {
                const float *src = x + (size_t)st * C_in;
                if (lrelu_pre) {
                    for (int c = 0; c < C_in; c++) dst[c] = src[c] > 0.0f ? src[c] : 0.1f * src[c];
                } else {
                    memcpy(dst, src, (size_t)C_in * 4);
                }
            } else {
                memset(dst, 0, (size_t)C_in * 4);
            }
        }
        float *yr = y + (size_t)t * C_out;
        for (int o = 0; o < C_out; o++) {
            const uint8_t *wrow = wt->q8_data + (size_t)o * row_len;
            float s = 0.0f;
            for (size_t j = 0; j < row_len; j++) s += xt[j] * (float)((int)wrow[j] - 128);
            float val = s * wt->f32_host[o] + (bias ? bias[o] : 0.0f);
            if (add_res) yr[o] += val; else yr[o] = val;
        }
    }
    free(xt);
}

/* ConvTranspose1d (Q8 [C_in, K, C_out]) for HiFi-GAN upsamplers */
static void conv_transpose1d_q8(const tentry_t *wt, const float *bias,
                                const float *x, float *y, int T_in, int stride, int pad) {
    int C_in = (int)wt->d0, C_out = (int)wt->d1, K = (int)wt->d2;
    int T_out = T_in * stride;
    for (int t = 0; t < T_out; t++) {
        float *yr = y + (size_t)t * C_out;
        if (bias) memcpy(yr, bias, (size_t)C_out * 4);
        else memset(yr, 0, (size_t)C_out * 4);
    }
    size_t row_len = (size_t)K * (size_t)C_out;
    for (int ti = 0; ti < T_in; ti++) {
        const float *xr = x + (size_t)ti * C_in;
        for (int ci = 0; ci < C_in; ci++) {
            float xv = xr[ci] * wt->f32_host[ci];
            if (fabsf(xv) < 1e-12f) continue;
            const uint8_t *wci = wt->q8_data + (size_t)ci * row_len;
            for (int k = 0; k < K; k++) {
                int to = ti * stride + k - pad;
                if (to < 0 || to >= T_out) continue;
                float *yr = y + (size_t)to * C_out;
                const uint8_t *wk = wci + (size_t)k * C_out;
                for (int co = 0; co < C_out; co++) yr[co] += xv * (float)((int)wk[co] - 128);
            }
        }
    }
}

/* ==================== 1. Text Tokenizer (mms-tts-eng 38-char vocab + add_blank=true) ==================== */
static int mms_char_to_id(char ch) {
    switch (ch) {
        case 'k': return 0;  case '\'': return 1; case 'z': return 2;  case 'y': return 3;
        case 'u': return 4;  case 'd': return 5;  case 'h': return 6;  case 'e': return 7;
        case 's': return 8;  case 'w': return 9;  case '3': return 11; case 'c': return 12;
        case 'p': return 13; case '-': return 14; case '1': return 15; case 'j': return 16;
        case 'm': return 17; case 'i': return 18; case ' ': return 19; case 'f': return 20;
        case 'l': return 21; case 'o': return 22; case '0': return 23; case 'b': return 24;
        case 'r': return 25; case 'a': return 26; case '4': return 27; case '2': return 28;
        case 'n': return 29; case '_': return 30; case 'x': return 31; case 'v': return 32;
        case 't': return 33; case 'q': return 34; case '5': return 35; case '6': return 36;
        case 'g': return 37;
        default: return -1;
    }
}

static int tokenize_mms_eng(const char *text, int *ids, int max_ids) {
    int n = 0;
    if (n < max_ids) ids[n++] = 0; /* leading blank */
    int prev_space = 1;
    for (const char *p = text; *p && n + 2 < max_ids; p++) {
        char c = (char)tolower((unsigned char)*p);
        if (c == '.' || c == ',' || c == '!' || c == '?' || c == ':' || c == ';' || c == '\n') c = ' ';
        int id = mms_char_to_id(c);
        if (id < 0) continue;
        if (id == 19) { if (prev_space) continue; prev_space = 1; }
        else prev_space = 0;
        ids[n++] = id;
        ids[n++] = 0; /* interleave blank (add_blank=true) */
    }
    return n;
}

/* ==================== 2. Text Encoder (6L Relative-Position Transformer) ==================== */
static void run_text_encoder(const tts_model_t *m, const int *ids, int L,
                             float *enc_out, float *prior_m, float *prior_lv) {
    const int D = 192, FFN = 768, NH = 2, HD = 96, WIN = 4;
    const tentry_t *emb = tfind(m, "text_encoder.embed_tokens.weight");
    float scale_emb = sqrtf((float)D);
    for (int t = 0; t < L; t++) {
        const float *src = emb->f32_host + (size_t)ids[t] * D;
        float *dst = enc_out + (size_t)t * D;
        for (int c = 0; c < D; c++) dst[c] = src[c] * scale_emb;
    }

    float *Q = (float *)alloc_aligned128((size_t)L * D * 4);
    float *K = (float *)alloc_aligned128((size_t)L * D * 4);
    float *V = (float *)alloc_aligned128((size_t)L * D * 4);
    float *O = (float *)alloc_aligned128((size_t)L * D * 4);
    float *tmp = (float *)alloc_aligned128((size_t)L * D * 4);
    float *ff = (float *)alloc_aligned128((size_t)L * FFN * 4);
    float *scores = (float *)malloc((size_t)L * 4);
    char nm[96];

    for (int l = 0; l < 6; l++) {
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.q_proj.weight", l); const tentry_t *wq = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.q_proj.bias", l);   const tentry_t *bq = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.k_proj.weight", l); const tentry_t *wk = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.k_proj.bias", l);   const tentry_t *bk = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.v_proj.weight", l); const tentry_t *wv = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.v_proj.bias", l);   const tentry_t *bv = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.out_proj.weight", l); const tentry_t *wo = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.out_proj.bias", l);   const tentry_t *bo = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.emb_rel_k", l);     const tentry_t *rk = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.attention.emb_rel_v", l);     const tentry_t *rv = tfind(m, nm);

        linear_f32_tc(enc_out, wq->f32_host, bq->f32_host, Q, L, D, D);
        linear_f32_tc(enc_out, wk->f32_host, bk->f32_host, K, L, D, D);
        linear_f32_tc(enc_out, wv->f32_host, bv->f32_host, V, L, D, D);

        float inv_sq = 1.0f / sqrtf((float)HD);
        for (int h = 0; h < NH; h++) {
            for (int i = 0; i < L; i++) {
                const float *qi = Q + (size_t)i * D + h * HD;
                float mx = -1e30f;
                for (int j = 0; j < L; j++) {
                    const float *kj = K + (size_t)j * D + h * HD;
                    int rel = j - i; if (rel < -WIN) rel = -WIN; if (rel > WIN) rel = WIN;
                    const float *ek = rk->f32_host + (size_t)(rel + WIN) * HD;
                    float s = 0.0f;
                    for (int d = 0; d < HD; d++) s += qi[d] * (kj[d] + ek[d]);
                    s *= inv_sq;
                    scores[j] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (int j = 0; j < L; j++) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
                float inv = 1.0f / sum;
                float *oi = O + (size_t)i * D + h * HD;
                memset(oi, 0, (size_t)HD * 4);
                for (int j = 0; j < L; j++) {
                    float a = scores[j] * inv;
                    const float *vj = V + (size_t)j * D + h * HD;
                    int rel = j - i; if (rel < -WIN) rel = -WIN; if (rel > WIN) rel = WIN;
                    const float *ev = rv->f32_host + (size_t)(rel + WIN) * HD;
                    for (int d = 0; d < HD; d++) oi[d] += a * (vj[d] + ev[d]);
                }
            }
        }
        linear_f32_tc(O, wo->f32_host, bo->f32_host, tmp, L, D, D);
        for (int i = 0; i < L * D; i++) enc_out[i] += tmp[i];
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.layer_norm.weight", l); const tentry_t *ln1w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.layer_norm.bias", l);   const tentry_t *ln1b = tfind(m, nm);
        layernorm_tc(enc_out, ln1w->f32_host, ln1b->f32_host, L, D);

        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.feed_forward.conv_1.weight", l); const tentry_t *fc1w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.feed_forward.conv_1.bias", l);   const tentry_t *fc1b = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.feed_forward.conv_2.weight", l); const tentry_t *fc2w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.feed_forward.conv_2.bias", l);   const tentry_t *fc2b = tfind(m, nm);
        conv1d_q8_dispatch(m, fc1w, fc1b->f32_host, enc_out, ff, L, 1, 1, 0, 0);
        for (int i = 0; i < L * FFN; i++) if (ff[i] < 0.0f) ff[i] = 0.0f; /* ReLU */
        conv1d_q8_dispatch(m, fc2w, fc2b->f32_host, ff, tmp, L, 1, 1, 0, 0);
        for (int i = 0; i < L * D; i++) enc_out[i] += tmp[i];
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.final_layer_norm.weight", l); const tentry_t *ln2w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "text_encoder.encoder.layers.%d.final_layer_norm.bias", l);   const tentry_t *ln2b = tfind(m, nm);
        layernorm_tc(enc_out, ln2w->f32_host, ln2b->f32_host, L, D);
    }

    /* Project [L, 192] -> [L, 384] -> split prior_means [L, 192] & prior_log_vars [L, 192] */
    float *proj = (float *)alloc_aligned128((size_t)L * 384 * 4);
    conv1d_q8_dispatch(m, tfind(m, "text_encoder.project.weight"), tfind(m, "text_encoder.project.bias")->f32_host,
                       enc_out, proj, L, 1, 0, 0, 0);
    for (int t = 0; t < L; t++) {
        memcpy(prior_m  + (size_t)t * D, proj + (size_t)t * 384,     (size_t)D * 4);
        memcpy(prior_lv + (size_t)t * D, proj + (size_t)t * 384 + D, (size_t)D * 4);
    }
    free(Q); free(K); free(V); free(O); free(tmp); free(ff); free(scores); free(proj);
}

/* ==================== 3. Stochastic Duration Predictor (Reverse Rational Quadratic Spline) ==================== */
static void run_dds_conv(const tts_model_t *m, const char *prefix, float *x, const float *cond, int L) {
    const int C = 192;
    float *h1 = (float *)alloc_aligned128((size_t)L * C * 4);
    float *h2 = (float *)alloc_aligned128((size_t)L * C * 4);
    char nm[160];
    if (cond) { for (int i = 0; i < L * C; i++) x[i] += cond[i]; }
    int dils[3] = {1, 3, 9};
    for (int j = 0; j < 3; j++) {
        snprintf(nm, sizeof(nm), "%s.convs_dilated.%d.weight", prefix, j);   const tentry_t *dw = tfind(m, nm);
        snprintf(nm, sizeof(nm), "%s.convs_dilated.%d.bias", prefix, j);     const tentry_t *db = tfind(m, nm);
        snprintf(nm, sizeof(nm), "%s.norms_1.%d.weight", prefix, j);         const tentry_t *n1w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "%s.norms_1.%d.bias", prefix, j);           const tentry_t *n1b = tfind(m, nm);
        snprintf(nm, sizeof(nm), "%s.convs_pointwise.%d.weight", prefix, j); const tentry_t *pw = tfind(m, nm);
        snprintf(nm, sizeof(nm), "%s.convs_pointwise.%d.bias", prefix, j);   const tentry_t *pb = tfind(m, nm);
        snprintf(nm, sizeof(nm), "%s.norms_2.%d.weight", prefix, j);         const tentry_t *n2w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "%s.norms_2.%d.bias", prefix, j);           const tentry_t *n2b = tfind(m, nm);

        dw_conv1d_f32_tc(x, dw->f32_host, db->f32_host, h1, L, C, 3, dils[j], dils[j]);
        layernorm_tc(h1, n1w->f32_host, n1b->f32_host, L, C);
        for (int i = 0; i < L * C; i++) if (h1[i] < 0.0f) h1[i] = 0.0f;

        conv1d_q8_dispatch(m, pw, pb->f32_host, h1, h2, L, 1, 0, 0, 0);
        layernorm_tc(h2, n2w->f32_host, n2b->f32_host, L, C);
        for (int i = 0; i < L * C; i++) if (h2[i] < 0.0f) h2[i] = 0.0f;
        for (int i = 0; i < L * C; i++) x[i] += h2[i];
    }
    free(h1); free(h2);
}

static float rqs_reverse_scalar(float y, const float *uw, const float *uh, const float *ud) {
    const float B = 5.0f, min_w = 1e-3f, min_h = 1e-3f, min_d = 1e-3f;
    const int NB = 10;
    if (y < -B || y > B) return y;

    float w[10], h[10], cw[11], ch[11], d[11];
    float mw = uw[0], mh = uh[0];
    for (int i = 1; i < NB; i++) { if (uw[i] > mw) mw = uw[i]; if (uh[i] > mh) mh = uh[i]; }
    float sw = 0.0f, sh = 0.0f;
    for (int i = 0; i < NB; i++) { w[i] = expf(uw[i] - mw); sw += w[i]; h[i] = expf(uh[i] - mh); sh += h[i]; }
    cw[0] = -B; ch[0] = -B;
    for (int i = 0; i < NB; i++) {
        w[i] = (min_w + (1.0f - min_w * NB) * (w[i] / sw)) * (2.0f * B);
        h[i] = (min_h + (1.0f - min_h * NB) * (h[i] / sh)) * (2.0f * B);
        cw[i + 1] = cw[i] + w[i];
        ch[i + 1] = ch[i] + h[i];
    }
    cw[NB] = B; ch[NB] = B;
    for (int i = 0; i < NB; i++) { w[i] = cw[i + 1] - cw[i]; h[i] = ch[i + 1] - ch[i]; }

    float cst = logf(expf(1.0f - min_d) - 1.0f);
    d[0] = min_d + log1pf(expf(cst));
    d[NB] = d[0];
    for (int i = 1; i < NB; i++) {
        float v = ud[i - 1];
        float sp = (v > 20.0f) ? v : log1pf(expf(v));
        d[i] = min_d + sp;
    }

    int k = NB - 1;
    for (int i = 0; i < NB; i++) { if (y < ch[i + 1]) { k = i; break; } }

    float delta = h[k] / w[k];
    float dy = y - ch[k];
    float dd = d[k] + d[k + 1] - 2.0f * delta;
    float a = dy * dd + h[k] * (delta - d[k]);
    float b = h[k] * d[k] - dy * dd;
    float c = -delta * dy;
    float disc = b * b - 4.0f * a * c;
    if (disc < 0.0f) disc = 0.0f;
    float root = (2.0f * c) / (-b - sqrtf(disc));
    return root * w[k] + cw[k];
}

static int run_duration_predictor(const tts_model_t *m, const float *enc_out, int L, int *durs_out) {
    const int C = 192;
    float *cond = (float *)alloc_aligned128((size_t)L * C * 4);
    float *tmp  = (float *)alloc_aligned128((size_t)L * C * 4);
    conv1d_q8_dispatch(m, tfind(m, "duration_predictor.conv_pre.weight"),
                       tfind(m, "duration_predictor.conv_pre.bias")->f32_host, enc_out, tmp, L, 1, 0, 0, 0);
    run_dds_conv(m, "duration_predictor.conv_dds", tmp, NULL, L);
    conv1d_q8_dispatch(m, tfind(m, "duration_predictor.conv_proj.weight"),
                       tfind(m, "duration_predictor.conv_proj.bias")->f32_host, tmp, cond, L, 1, 0, 0, 0);

    /* Reverse flows: [flows.4, flows.3, flows.2, flows.0] with flip before each! */
    float *z0 = (float *)alloc_aligned128((size_t)L * 4);
    float *z1 = (float *)alloc_aligned128((size_t)L * 4);
    for (int t = 0; t < L; t++) {
        z0[t] = rand_normal() * 0.8f;
        z1[t] = rand_normal() * 0.8f;
    }

    float *proj29 = (float *)alloc_aligned128((size_t)L * 29 * 4);
    int flow_ids[3] = {4, 3, 2};
    char nm[96];
    float inv_sq = 1.0f / sqrtf((float)C);

    for (int fi = 0; fi < 3; fi++) {
        int fid = flow_ids[fi];
        /* Flip(z0, z1) */
        for (int t = 0; t < L; t++) { float s = z0[t]; z0[t] = z1[t]; z1[t] = s; }

        snprintf(nm, sizeof(nm), "duration_predictor.flows.%d.conv_pre.weight", fid); const tentry_t *cpre_w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "duration_predictor.flows.%d.conv_pre.bias", fid);   const tentry_t *cpre_b = tfind(m, nm);
        snprintf(nm, sizeof(nm), "duration_predictor.flows.%d.conv_proj.weight", fid); const tentry_t *cprj_w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "duration_predictor.flows.%d.conv_proj.bias", fid);   const tentry_t *cprj_b = tfind(m, nm);

        conv1d_f32_tc(z0, cpre_w->f32_host, cpre_b->f32_host, tmp, L, 1, C, 1, 1, 0);
        snprintf(nm, sizeof(nm), "duration_predictor.flows.%d.conv_dds", fid);
        run_dds_conv(m, nm, tmp, cond, L);
        conv1d_f32_tc(tmp, cprj_w->f32_host, cprj_b->f32_host, proj29, L, C, 29, 1, 1, 0);

        for (int t = 0; t < L; t++) {
            float uw[10], uh[10], ud[9];
            const float *pr = proj29 + (size_t)t * 29;
            for (int i = 0; i < 10; i++) { uw[i] = pr[i] * inv_sq; uh[i] = pr[10 + i] * inv_sq; }
            for (int i = 0; i < 9; i++)  ud[i] = pr[20 + i];
            z1[t] = rqs_reverse_scalar(z1[t], uw, uh, ud);
        }
    }

    /* Final flow: flip + ElementwiseAffine reverse */
    for (int t = 0; t < L; t++) { float s = z0[t]; z0[t] = z1[t]; z1[t] = s; }
    const float *tr = tfind(m, "duration_predictor.flows.0.translate")->f32_host;
    const float *ls = tfind(m, "duration_predictor.flows.0.log_scale")->f32_host;
    float inv_s0 = expf(-ls[0]);
    int total_frames = 0;
    for (int t = 0; t < L; t++) {
        float log_d = (z0[t] - tr[0]) * inv_s0;
        int d = (int)ceilf(expf(log_d));
        if (d < 1) d = 1;
        if (d > 40) d = 40;
        durs_out[t] = d;
        total_frames += d;
    }

    free(cond); free(tmp); free(z0); free(z1); free(proj29);
    return total_frames;
}

/* ==================== 4. Reverse Residual Coupling Flow (4x WaveNet on 6x SPE!) ==================== */
static void run_reverse_flow(const tts_model_t *m, float *z, int T) {
    const int C = 192, H = 96;
    float *x0   = (float *)alloc_aligned128((size_t)T * H * 4);
    float *h    = (float *)alloc_aligned128((size_t)T * C * 4);
    float *in_a = (float *)alloc_aligned128((size_t)T * (2 * C) * 4);
    float *acts = (float *)alloc_aligned128((size_t)T * C * 4);
    float *rs   = (float *)alloc_aligned128((size_t)T * (2 * C) * 4);
    float *out  = (float *)alloc_aligned128((size_t)T * C * 4);
    float *mean = (float *)alloc_aligned128((size_t)T * H * 4);
    char nm[96];

    for (int f = 3; f >= 0; f--) {
        /* torch.flip(z, [1]): reverse ALL 192 channels (0..191 -> 191..0)! */
        for (int t = 0; t < T; t++) {
            float *zr = z + (size_t)t * C;
            for (int c = 0; c < H; c++) { float s = zr[c]; zr[c] = zr[C - 1 - c]; zr[C - 1 - c] = s; }
            memcpy(x0 + (size_t)t * H, zr, (size_t)H * 4);
        }

        snprintf(nm, sizeof(nm), "flow.flows.%d.conv_pre.weight", f); const tentry_t *cpre_w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "flow.flows.%d.conv_pre.bias", f);   const tentry_t *cpre_b = tfind(m, nm);
        conv1d_q8_dispatch(m, cpre_w, cpre_b->f32_host, x0, h, T, 1, 0, 0, 0);

        memset(out, 0, (size_t)T * C * 4);
        for (int l = 0; l < 4; l++) {
            snprintf(nm, sizeof(nm), "flow.flows.%d.wavenet.in_layers.%d.weight", f, l);       const tentry_t *iw = tfind(m, nm);
            snprintf(nm, sizeof(nm), "flow.flows.%d.wavenet.in_layers.%d.bias", f, l);         const tentry_t *ib = tfind(m, nm);
            snprintf(nm, sizeof(nm), "flow.flows.%d.wavenet.res_skip_layers.%d.weight", f, l); const tentry_t *rw = tfind(m, nm);
            snprintf(nm, sizeof(nm), "flow.flows.%d.wavenet.res_skip_layers.%d.bias", f, l);   const tentry_t *rb = tfind(m, nm);

            conv1d_q8_dispatch(m, iw, ib->f32_host, h, in_a, T, 1, 2, 0, 0); /* k=5, pad=2 */
            for (int t = 0; t < T; t++) {
                const float *ia = in_a + (size_t)t * (2 * C);
                float *ac = acts + (size_t)t * C;
                for (int c = 0; c < C; c++) ac[c] = tanhf(ia[c]) * (1.0f / (1.0f + expf(-ia[C + c])));
            }
            conv1d_q8_dispatch(m, rw, rb->f32_host, acts, rs, T, 1, 0, 0, 0);
            if (l < 3) {
                for (int t = 0; t < T; t++) {
                    const float *rr = rs + (size_t)t * (2 * C);
                    float *hr = h + (size_t)t * C, *orow = out + (size_t)t * C;
                    for (int c = 0; c < C; c++) { hr[c] += rr[c]; orow[c] += rr[C + c]; }
                }
            } else {
                for (int i = 0; i < T * C; i++) out[i] += rs[i];
            }
        }

        snprintf(nm, sizeof(nm), "flow.flows.%d.conv_post.weight", f); const tentry_t *cpst_w = tfind(m, nm);
        snprintf(nm, sizeof(nm), "flow.flows.%d.conv_post.bias", f);   const tentry_t *cpst_b = tfind(m, nm);
        conv1d_q8_dispatch(m, cpst_w, cpst_b->f32_host, out, mean, T, 1, 0, 0, 0);

        for (int t = 0; t < T; t++) {
            float *z1 = z + (size_t)t * C + H;
            const float *mr = mean + (size_t)t * H;
            for (int c = 0; c < H; c++) z1[c] -= mr[c];
        }
    }
    free(x0); free(h); free(in_a); free(acts); free(rs); free(out); free(mean);
}

/* ==================== 5. HiFi-GAN Vocoder (6x Cell SPE Accelerated!) ==================== */
static float *run_hifigan(const tts_model_t *m, const float *z, int T_lat, int *out_samples) {
    float *cur = (float *)alloc_aligned128((size_t)T_lat * 512 * 4);
    conv1d_q8_dispatch(m, tfind(m, "decoder.conv_pre.weight"),
                       tfind(m, "decoder.conv_pre.bias")->f32_host, z, cur, T_lat, 1, 3, 0, 0);

    int rates[4]   = {8, 8, 2, 2};
    int kernels[4] = {16, 16, 4, 4};
    int rb_k[3]    = {3, 7, 11};
    int rb_d[3]    = {1, 3, 5};
    int T = T_lat, C = 512;
    char nm[96];

    for (int u = 0; u < 4; u++) {
        for (int i = 0; i < T * C; i++) if (cur[i] < 0.0f) cur[i] *= 0.1f;

        int next_T = T * rates[u];
        int next_C = C / 2;
        float *up = (float *)alloc_aligned128((size_t)next_T * next_C * 4);
        snprintf(nm, sizeof(nm), "decoder.upsampler.%d.weight", u); const tentry_t *uw = tfind(m, nm);
        snprintf(nm, sizeof(nm), "decoder.upsampler.%d.bias", u);   const tentry_t *ub = tfind(m, nm);
        conv_transpose1d_q8(uw, ub->f32_host, cur, up, T, rates[u], (kernels[u] - rates[u]) / 2);
        free(cur);

        float *acc = (float *)alloc_aligned128((size_t)next_T * next_C * 4);
        float *rb_x = (float *)alloc_aligned128((size_t)next_T * next_C * 4);
        float *rb_t = (float *)alloc_aligned128((size_t)next_T * next_C * 4);

        for (int j = 0; j < 3; j++) {
            int rb_id = u * 3 + j;
            int ksz = rb_k[j];
            memcpy(rb_x, up, (size_t)next_T * next_C * 4);
            for (int d = 0; d < 3; d++) {
                int dil = rb_d[d];
                int pad1 = (ksz - 1) / 2; /* note: conv1d_q8 uses (k - pad)*dil, so pad = (ksz-1)/2! */
                snprintf(nm, sizeof(nm), "decoder.resblocks.%d.convs1.%d.weight", rb_id, d); const tentry_t *c1w = tfind(m, nm);
                snprintf(nm, sizeof(nm), "decoder.resblocks.%d.convs1.%d.bias", rb_id, d);   const tentry_t *c1b = tfind(m, nm);
                snprintf(nm, sizeof(nm), "decoder.resblocks.%d.convs2.%d.weight", rb_id, d); const tentry_t *c2w = tfind(m, nm);
                snprintf(nm, sizeof(nm), "decoder.resblocks.%d.convs2.%d.bias", rb_id, d);   const tentry_t *c2b = tfind(m, nm);

                /* Fused pre-LeakyReLU(0.1) + conv1, then pre-LeakyReLU(0.1) + conv2 + residual add! */
                conv1d_q8_dispatch(m, c1w, c1b->f32_host, rb_x, rb_t, next_T, dil, pad1, 1, 0);
                conv1d_q8_dispatch(m, c2w, c2b->f32_host, rb_t, rb_x, next_T, 1,   pad1, 1, 1);
            }
            for (int i = 0; i < next_T * next_C; i++) acc[i] += rb_x[i];
        }
        float inv3 = 1.0f / 3.0f;
        for (int i = 0; i < next_T * next_C; i++) acc[i] *= inv3;
        free(up); free(rb_x); free(rb_t);
        cur = acc; T = next_T; C = next_C;
    }

    /* Final LeakyReLU(0.01!) -> conv_post(32->1, k=7, pad=3) -> tanh */
    for (int i = 0; i < T * C; i++) if (cur[i] < 0.0f) cur[i] *= 0.01f;
    float *wav = (float *)alloc_aligned128((size_t)T * 4);
    const tentry_t *cpw = tfind(m, "decoder.conv_post.weight");
    conv1d_f32_tc(cur, cpw->f32_host, NULL, wav, T, 32, 1, 7, 1, 3);
    for (int i = 0; i < T; i++) wav[i] = tanhf(wav[i]);
    free(cur);
    *out_samples = T;
    return wav;
}

static void write_wav_16k(const char *path, const float *wav, int n_samples) {
    FILE *fp = fopen(path, "wb");
    if (!fp) { perror(path); exit(1); }
    uint32_t data_bytes = (uint32_t)n_samples * 2u;
    uint8_t hdr[44];
    memcpy(hdr + 0, "RIFF", 4); put_le32(hdr + 4, 36u + data_bytes);
    memcpy(hdr + 8, "WAVE", 4); memcpy(hdr + 12, "fmt ", 4);
    put_le32(hdr + 16, 16u); put_le16(hdr + 20, 1u); put_le16(hdr + 22, 1u);
    put_le32(hdr + 24, 16000u); put_le32(hdr + 28, 32000u);
    put_le16(hdr + 32, 2u); put_le16(hdr + 34, 16u);
    memcpy(hdr + 36, "data", 4); put_le32(hdr + 40, data_bytes);
    fwrite(hdr, 1, 44, fp);

    int16_t *pcm = (int16_t *)malloc(data_bytes);
    for (int i = 0; i < n_samples; i++) {
        float v = wav[i]; if (v > 1.0f) v = 1.0f; if (v < -1.0f) v = -1.0f;
        int16_t s = (int16_t)lrintf(v * 32767.0f);
        put_le16((uint8_t *)&pcm[i], (uint16_t)s);
    }
    fwrite(pcm, 2, (size_t)n_samples, fp);
    free(pcm);
    fclose(fp);
}

int main(int argc, char **argv) {
    const char *model_path = "weights/mms-tts-eng.cbin";
    const char *spu_path   = "spu/cell_speak_spu.elf";
    const char *out_path   = "out.wav";
    const char *text       = NULL;
    int ppe_only = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--spu") == 0 && i + 1 < argc) spu_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--text") == 0 && i + 1 < argc) text = argv[++i];
        else if (strcmp(argv[i], "--ppe-only") == 0) ppe_only = 1;
        else if (argv[i][0] != '-') text = argv[i];
    }
    if (!text) { fprintf(stderr, "usage: %s --text \"Hello from PS3\" --out out.wav\n", argv[0]); return 1; }

    double t0 = now_sec();
    tts_model_t m;
    tts_load(&m, model_path);
    m.use_spe = !ppe_only;
#ifndef USE_CELL_SPE
    m.use_spe = 0;
    (void)spu_path;
#endif

#ifdef USE_CELL_SPE
    spe_pool_t pool;
    memset(&pool, 0, sizeof(pool));
    if (m.use_spe) {
        spe_pool_init(&pool, spu_path);
        m.pool = &pool;
        fprintf(stderr, "[cell-speak] 6x Cell SPE pool active (MMIO=%d, %s)\n", pool.mmio_ok, spu_path);
    }
#endif
    double t_load = now_sec() - t0;

    int ids[1024];
    int L = tokenize_mms_eng(text, ids, 1024);
    double t_s0 = now_sec();
    float *enc_out  = (float *)alloc_aligned128((size_t)L * 192 * 4);
    float *prior_m  = (float *)alloc_aligned128((size_t)L * 192 * 4);
    float *prior_lv = (float *)alloc_aligned128((size_t)L * 192 * 4);
    run_text_encoder(&m, ids, L, enc_out, prior_m, prior_lv);
    double t_enc = now_sec() - t_s0;

    double t_d0 = now_sec();
    int durs[1024];
    int T_lat = run_duration_predictor(&m, enc_out, L, durs);
    double t_dur = now_sec() - t_d0;

    /* Expand prior stats by predicted durations + sample z_p */
    float *z = (float *)alloc_aligned128((size_t)T_lat * 192 * 4);
    int cur_t = 0;
    for (int i = 0; i < L; i++) {
        for (int r = 0; r < durs[i]; r++) {
            float *dst = z + (size_t)cur_t * 192;
            const float *pm = prior_m  + (size_t)i * 192;
            const float *pl = prior_lv + (size_t)i * 192;
            for (int c = 0; c < 192; c++) dst[c] = pm[c] + rand_normal() * expf(pl[c]) * 0.667f;
            cur_t++;
        }
    }
    free(enc_out); free(prior_m); free(prior_lv);

    double t_f0 = now_sec();
    run_reverse_flow(&m, z, T_lat);
    double t_flow = now_sec() - t_f0;

    double t_g0 = now_sec();
    int n_samples = 0;
    float *wav = run_hifigan(&m, z, T_lat, &n_samples);
    double t_gan = now_sec() - t_g0;
    free(z);

    write_wav_16k(out_path, wav, n_samples);
    free(wav);

    double audio_sec = (double)n_samples / 16000.0;
    double synth_sec = t_enc + t_dur + t_flow + t_gan;
    fprintf(stderr,
            "[cell-speak] Synthesized %.2fs speech (%d samples) -> '%s' in %.2fs (%.2fx RT) "
            "[load=%.2fs enc=%.2fs dur=%.2fs flow=%.2fs hifigan=%.2fs]\n",
            audio_sec, n_samples, out_path, synth_sec, audio_sec / synth_sec,
            t_load, t_enc, t_dur, t_flow, t_gan);

#ifdef USE_CELL_SPE
    if (m.use_spe) spe_pool_shutdown(&pool);
#endif
    (void)munlock(m.base, m.map_size);
    munmap(m.base, m.map_size);
    return 0;
}
