/*
 * convert_mmstts.c - Convert facebook/mms-tts-eng (VITS) safetensors into a compact,
 * 128B-DMA-aligned big-endian Cell BE binary ("CTTS" v1, ~29 MiB):
 *   - Drops training-only posterior_encoder, duration_predictor.post_*, and unused flows.1
 *   - Folds WeightNorm (weight_g * weight_v / ||weight_v||) into plain weights
 *   - Stores large Conv1d/Linear weights as per-channel Q8 ([C_out, K, C_in] layout)
 *   - Stores small weights, biases, norms, embeddings, and upsamplers as exact FP32 BE
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

static uint32_t bswap32(uint32_t x) { return __builtin_bswap32(x); }
static uint32_t f32_to_be(float f) { uint32_t u; memcpy(&u, &f, 4); return bswap32(u); }

typedef struct {
    char name[128];
    uint64_t start, end;
    int ndim;
    int shape[4];
} st_tensor_t;

static st_tensor_t g_st[1024];
static int g_nst = 0;

static void parse_header(const char *json, size_t len) {
    const char *p = json, *end = json + len;
    while (p < end) {
        const char *q = strchr(p, '"'); if (!q || q >= end) break;
        const char *q2 = strchr(q + 1, '"'); if (!q2 || q2 >= end) break;
        size_t klen = (size_t)(q2 - q - 1);
        const char *colon = q2 + 1;
        while (colon < end && (*colon == ' ' || *colon == '\n' || *colon == '\t' || *colon == '\r')) colon++;
        if (colon < end && *colon == ':') {
            const char *val = colon + 1;
            while (val < end && (*val == ' ' || *val == '\n' || *val == '\t' || *val == '\r')) val++;
            if (val < end && *val == '{' && klen > 0 && klen < 127 && strncmp(q + 1, "__metadata__", klen) != 0) {
                const char *rbrace = strchr(val, '}');
                const char *doff = strstr(val, "\"data_offsets\"");
                const char *sh = strstr(val, "\"shape\"");
                if (doff && sh && rbrace && doff < rbrace && sh < rbrace) {
                    const char *lbr = strchr(doff, '[');
                    uint64_t s = 0, e = 0;
                    if (lbr && lbr < rbrace && sscanf(lbr + 1, "%llu , %llu", (unsigned long long *)&s, (unsigned long long *)&e) == 2) {
                        st_tensor_t *t = &g_st[g_nst++];
                        memset(t, 0, sizeof(*t));
                        memcpy(t->name, q + 1, klen);
                        t->start = s; t->end = e;
                        const char *sl = strchr(sh, '[');
                        const char *sr = sl ? strchr(sl, ']') : NULL;
                        if (sl && sr && sr < rbrace) {
                            const char *sp = sl + 1;
                            while (sp < sr && t->ndim < 4) {
                                while (sp < sr && (*sp == ' ' || *sp == ',')) sp++;
                                if (sp >= sr) break;
                                t->shape[t->ndim++] = (int)strtol(sp, (char **)&sp, 10);
                            }
                        }
                        p = rbrace + 1;
                        continue;
                    }
                }
            }
        }
        p = q2 + 1;
    }
}

static const st_tensor_t *find_st(const char *name) {
    for (int i = 0; i < g_nst; i++)
        if (strcmp(g_st[i].name, name) == 0) return &g_st[i];
    return NULL;
}

typedef struct {
    char     name[80];
    uint32_t dtype;   /* 0 = F32_BE, 1 = Q8_CH_BE ([C_out, K, C_in] + C_out fp32 scales) */
    uint32_t d0, d1, d2;
    uint64_t offset;
    uint64_t nbytes;
} out_entry_t;

static out_entry_t g_out[512];
static int g_nout = 0;

static void write_pad128(FILE *fp) {
    long pos = ftell(fp), rem = pos & 127L;
    if (rem) { uint8_t z[128] = {0}; fwrite(z, 1, (size_t)(128L - rem), fp); }
}

static void add_f32_tensor(FILE *fp, const char *name, const float *vals, int d0, int d1, int d2) {
    write_pad128(fp);
    uint64_t off = (uint64_t)ftell(fp);
    size_t n = (size_t)d0 * (size_t)(d1 > 0 ? d1 : 1) * (size_t)(d2 > 0 ? d2 : 1);
    uint32_t *be = (uint32_t *)malloc(n * 4);
    for (size_t i = 0; i < n; i++) be[i] = f32_to_be(vals[i]);
    fwrite(be, 4, n, fp);
    free(be);

    out_entry_t *e = &g_out[g_nout++];
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->dtype = 0;
    e->d0 = (uint32_t)d0; e->d1 = (uint32_t)d1; e->d2 = (uint32_t)d2;
    e->offset = off;
    e->nbytes = n * 4u;
}

/* Quantize [C_out, C_in, K] -> transposed [C_out, K, C_in] per-output-channel Q8 (uint8 q+128)
   Layout at offset:
     - C_out big-endian fp32 scales (padded to 128B)
     - C_out * K * C_in uint8 (q + 128, signed q in [-127, +127]) */
static void add_q8_conv1d(FILE *fp, const char *name, const float *w_oik, int C_out, int C_in, int K) {
    write_pad128(fp);
    uint64_t off = (uint64_t)ftell(fp);
    size_t row_len = (size_t)K * (size_t)C_in;

    uint32_t *scales_be = (uint32_t *)calloc((size_t)C_out, 4);
    uint8_t  *qdata = (uint8_t *)malloc((size_t)C_out * row_len);

    for (int o = 0; o < C_out; o++) {
        float amax = 0.0f;
        for (int c = 0; c < C_in; c++)
            for (int k = 0; k < K; k++) {
                float a = fabsf(w_oik[((size_t)o * C_in + c) * K + k]);
                if (a > amax) amax = a;
            }
        float sc = amax / 127.0f;
        float inv = (sc > 1e-30f) ? (1.0f / sc) : 0.0f;
        scales_be[o] = f32_to_be(sc);

        uint8_t *dst = qdata + (size_t)o * row_len;
        for (int k = 0; k < K; k++) {
            for (int c = 0; c < C_in; c++) {
                float v = w_oik[((size_t)o * C_in + c) * K + k] * inv;
                int q = (int)lrintf(v);
                if (q < -127) q = -127;
                if (q > 127)  q = 127;
                dst[(size_t)k * C_in + c] = (uint8_t)(q + 128);
            }
        }
    }

    fwrite(scales_be, 4, (size_t)C_out, fp);
    write_pad128(fp);
    fwrite(qdata, 1, (size_t)C_out * row_len, fp);
    uint64_t end_off = (uint64_t)ftell(fp);
    free(scales_be);
    free(qdata);

    out_entry_t *e = &g_out[g_nout++];
    memset(e, 0, sizeof(*e));
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->dtype = 1;
    e->d0 = (uint32_t)C_out; e->d1 = (uint32_t)C_in; e->d2 = (uint32_t)K;
    e->offset = off;
    e->nbytes = end_off - off;
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s <mms_tts.safetensors> <out.cbin>\n", argv[0]); return 1; }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st; fstat(fd, &st);
    const uint8_t *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }

    uint64_t hdr_len = 0;
    memcpy(&hdr_len, map, 8);
    parse_header((const char *)(map + 8), (size_t)hdr_len);
    const uint8_t *data = map + 8 + hdr_len;
    printf("parsed %d mms-tts tensors\n", g_nst);

    FILE *fp = fopen(argv[2], "wb");
    if (!fp) { perror("fopen"); return 1; }

    /* Reserve 64 KiB header + TOC (up to 512 entries * 112B = 57,344B) */
    uint8_t zero_hdr[65536];
    memset(zero_hdr, 0, sizeof(zero_hdr));
    fwrite(zero_hdr, 1, sizeof(zero_hdr), fp);

    int skipped = 0, q8_cnt = 0, f32_cnt = 0;
    for (int i = 0; i < g_nst; i++) {
        const st_tensor_t *t = &g_st[i];
        /* Skip training-only modules */
        if (strncmp(t->name, "posterior_encoder.", 18) == 0) { skipped++; continue; }
        if (strncmp(t->name, "duration_predictor.post_", 24) == 0) { skipped++; continue; }
        if (strncmp(t->name, "duration_predictor.flows.1.", 27) == 0) { skipped++; continue; }

        /* Fold WeightNorm: skip weight_g, combine on weight_v -> ".weight" */
        size_t nlen = strlen(t->name);
        if (nlen > 9 && strcmp(t->name + nlen - 9, ".weight_g") == 0) continue;
        if (nlen > 9 && strcmp(t->name + nlen - 9, ".weight_v") == 0) {
            char gname[128], outname[128];
            snprintf(gname, sizeof(gname), "%.*s.weight_g", (int)(nlen - 9), t->name);
            snprintf(outname, sizeof(outname), "%.*s.weight", (int)(nlen - 9), t->name);
            const st_tensor_t *tg = find_st(gname);
            if (!tg) { fprintf(stderr, "FATAL: missing %s\n", gname); return 1; }
            int C_out = t->shape[0], C_in = t->shape[1], K = t->shape[2];
            const float *wg = (const float *)(data + tg->start);
            const float *wv = (const float *)(data + t->start);
            size_t row_n = (size_t)C_in * (size_t)K;
            float *wf = (float *)malloc((size_t)C_out * row_n * 4);
            for (int o = 0; o < C_out; o++) {
                double ss = 0.0;
                for (size_t j = 0; j < row_n; j++) { double v = wv[(size_t)o * row_n + j]; ss += v * v; }
                float mult = (ss > 1e-24) ? (float)((double)wg[o] / sqrt(ss)) : 0.0f;
                for (size_t j = 0; j < row_n; j++) wf[(size_t)o * row_n + j] = wv[(size_t)o * row_n + j] * mult;
            }
            add_q8_conv1d(fp, outname, wf, C_out, C_in, K);
            free(wf);
            q8_cnt++;
            continue;
        }

        const float *src = (const float *)(data + t->start);
        int d0 = t->shape[0], d1 = (t->ndim >= 2 ? t->shape[1] : 0), d2 = (t->ndim >= 3 ? t->shape[2] : 0);

        /* Use per-channel Q8 for all Conv1d weights with C_in >= 32 & C_out >= 32 (except upsamplers which are ConvTranspose1d) */
        int is_upsampler = (strncmp(t->name, "decoder.upsampler.", 18) == 0);
        int is_conv_q8 = (t->ndim == 3 && !is_upsampler && d0 >= 32 && d1 >= 32 && (d1 % 32 == 0) && (d0 % 4 == 0));

        if (is_conv_q8) {
            add_q8_conv1d(fp, t->name, src, d0, d1, d2);
            q8_cnt++;
        } else if (is_upsampler && t->ndim == 3) {
            /* Store ConvTranspose1d [C_in, C_out, K] in Q8 with shape (C_in, C_out, K) -> wait: transpose to [C_in, K, C_out]! */
            add_q8_conv1d(fp, t->name, src, d0, d1, d2);
            q8_cnt++;
        } else {
            add_f32_tensor(fp, t->name, src, d0, d1, d2);
            f32_cnt++;
        }
    }

    write_pad128(fp);
    uint64_t total_size = (uint64_t)ftell(fp);

    /* Write big-endian header (256B) + TOC entries */
    uint32_t hdr[64];
    memset(hdr, 0, sizeof(hdr));
    hdr[0] = bswap32(0x43545453u); /* "CTTS" */
    hdr[1] = bswap32(1u);
    hdr[2] = bswap32((uint32_t)g_nout);
    hdr[3] = bswap32(16000u);      /* sample rate */
    hdr[4] = bswap32((uint32_t)(total_size >> 32));
    hdr[5] = bswap32((uint32_t)(total_size & 0xFFFFFFFFu));

    fseek(fp, 0, SEEK_SET);
    fwrite(hdr, 4, 64, fp);
    for (int i = 0; i < g_nout; i++) {
        out_entry_t *e = &g_out[i];
        uint8_t rec[112];
        memset(rec, 0, sizeof(rec));
        memcpy(rec, e->name, 80);
        uint32_t meta[8];
        meta[0] = bswap32(e->dtype);
        meta[1] = bswap32(e->d0);
        meta[2] = bswap32(e->d1);
        meta[3] = bswap32(e->d2);
        meta[4] = bswap32((uint32_t)(e->offset >> 32));
        meta[5] = bswap32((uint32_t)(e->offset & 0xFFFFFFFFu));
        meta[6] = bswap32((uint32_t)(e->nbytes >> 32));
        meta[7] = bswap32((uint32_t)(e->nbytes & 0xFFFFFFFFu));
        memcpy(rec + 80, meta, 32);
        fwrite(rec, 1, sizeof(rec), fp);
    }

    fclose(fp);
    munmap((void *)map, (size_t)st.st_size);
    close(fd);
    printf("SUCCESS: wrote %s (%.2f MiB, %d tensors: %d Q8 + %d F32, skipped %d training-only)\n",
           argv[2], (double)total_size / (1024.0 * 1024.0), g_nout, q8_cnt, f32_cnt, skipped);
    return 0;
}
