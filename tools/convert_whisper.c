/*
 * convert_whisper.c - Convert openai/whisper-tiny.en safetensors + Slaney mel filterbank
 * into a single big-endian 128B-DMA-aligned Cell BE binary ("CWHI" v1, ~26 MiB).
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

static inline float bf16_to_f32(uint16_t bf) {
    uint32_t u = (uint32_t)bf << 16;
    float f; memcpy(&f, &u, 4); return f;
}

typedef struct {
    char name[160];
    uint64_t start, end;
    int is_f32;
} tensor_t;

static tensor_t g_tensors[512];
static int g_ntensors = 0;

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
            if (val < end && *val == '{' && klen > 0 && klen < 159 && strncmp(q + 1, "__metadata__", klen) != 0) {
                const char *doff = strstr(val, "\"data_offsets\"");
                const char *rbrace = strchr(val, '}');
                if (doff && rbrace && doff < rbrace) {
                    const char *lbr = strchr(doff, '[');
                    if (lbr && lbr < rbrace) {
                        uint64_t s = 0, e = 0;
                        if (sscanf(lbr + 1, "%llu , %llu", (unsigned long long *)&s, (unsigned long long *)&e) == 2) {
                            tensor_t *t = &g_tensors[g_ntensors++];
                            memcpy(t->name, q + 1, klen); t->name[klen] = '\0';
                            t->start = s; t->end = e;
                            const char *dt = strstr(val, "\"F32\"");
                            t->is_f32 = (dt && dt < rbrace) ? 1 : 0;
                            p = rbrace + 1; continue;
                        }
                    }
                }
            }
        }
        p = q2 + 1;
    }
}

static const tensor_t *find_tensor(const char *name) {
    for (int i = 0; i < g_ntensors; i++)
        if (strcmp(g_tensors[i].name, name) == 0) return &g_tensors[i];
    fprintf(stderr, "FATAL: tensor not found: %s\n", name);
    exit(1);
}

static void load_f32(const uint8_t *base, const tensor_t *t, float *dst, size_t count) {
    size_t expect = t->is_f32 ? count * 4 : count * 2;
    if ((t->end - t->start) != expect) {
        fprintf(stderr, "FATAL: size mismatch for %s: got %llu, expected %zu\n",
                t->name, (unsigned long long)(t->end - t->start), expect);
        exit(1);
    }
    if (t->is_f32) memcpy(dst, base + t->start, count * 4);
    else {
        const uint16_t *src = (const uint16_t *)(base + t->start);
        for (size_t i = 0; i < count; i++) dst[i] = bf16_to_f32(src[i]);
    }
}

static void write_pad128(FILE *fp) {
    long pos = ftell(fp), rem = pos & 127L;
    if (rem) { uint8_t z[128] = {0}; fwrite(z, 1, (size_t)(128L - rem), fp); }
}

static void write_f32_vec_be(FILE *fp, const float *v, size_t n) {
    uint32_t *be = (uint32_t *)malloc(n * 4);
    for (size_t i = 0; i < n; i++) be[i] = f32_to_be(v[i]);
    fwrite(be, 4, n, fp);
    free(be);
}

static void write_q4_matrix(FILE *fp, const float *w, int M, int K, double *max_rel_err) {
    if ((M & 3) != 0 || (K & 31) != 0) { fprintf(stderr, "FATAL: bad dims M=%d K=%d\n", M, K); exit(1); }
    int n_groups = K / 32;
    uint32_t *buf = (uint32_t *)malloc((size_t)n_groups * 20 * sizeof(uint32_t));
    double sq_err = 0.0, sq_ref = 0.0;
    for (int r0 = 0; r0 < M; r0 += 4) {
        uint32_t *out = buf;
        for (int g = 0; g < n_groups; g++) {
            float sc[4];
            uint32_t pk[4][4];
            memset(pk, 0, sizeof(pk));
            for (int r = 0; r < 4; r++) {
                const float *row = w + (size_t)(r0 + r) * (size_t)K + (size_t)g * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; i++) { float a = fabsf(row[i]); if (a > amax) amax = a; }
                float s = amax / 7.0f;
                float inv = (s > 0.0f) ? (1.0f / s) : 0.0f;
                sc[r] = s;
                for (int v = 0; v < 8; v++) {
                    for (int lane = 0; lane < 4; lane++) {
                        float val = row[v * 4 + lane];
                        int q = (int)lrintf(val * inv);
                        if (q < -8) q = -8;
                        if (q > 7) q = 7;
                        pk[r][lane] |= ((uint32_t)(q + 8) << (v * 4));
                        double d = (double)((float)q * s) - (double)val;
                        sq_err += d * d; sq_ref += (double)val * (double)val;
                    }
                }
            }
            for (int r = 0; r < 4; r++) *out++ = f32_to_be(sc[r]);
            for (int r = 0; r < 4; r++)
                for (int lane = 0; lane < 4; lane++)
                    *out++ = bswap32(pk[r][lane]);
        }
        fwrite(buf, sizeof(uint32_t), (size_t)n_groups * 20, fp);
    }
    free(buf);
    double rel = (sq_ref > 0.0) ? sqrt(sq_err / sq_ref) : 0.0;
    if (rel > *max_rel_err) *max_rel_err = rel;
}

static void write_u64_be_pair(uint32_t *hdr, int idx, uint64_t val) {
    hdr[idx]     = bswap32((uint32_t)(val >> 32));
    hdr[idx + 1] = bswap32((uint32_t)(val & 0xFFFFFFFFu));
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <whisper.safetensors> <whisper_mel.bin> <out.cbin>\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st; fstat(fd, &st);
    const uint8_t *map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }

    uint64_t hdr_len = 0;
    memcpy(&hdr_len, map, 8);
    parse_header((const char *)(map + 8), (size_t)hdr_len);
    const uint8_t *data = map + 8 + hdr_len;
    printf("parsed %d whisper tensors\n", g_ntensors);

    const int D = 384, FFN = 1536, NE = 4, ND = 4, NH = 6, HD = 64, NMELS = 80, MSRC = 1500, MTGT = 448, V = 51864;
    float *tmp = (float *)malloc((size_t)V * D * sizeof(float));
    float *tmp2 = (float *)malloc((size_t)D * D * 3 * sizeof(float));
    float *zeros = (float *)calloc(D, sizeof(float));
    double max_err = 0.0;
    char tn[160];

    FILE *fp = fopen(argv[3], "wb");
    if (!fp) { perror("fopen"); return 1; }
    uint32_t hdr[64];
    memset(hdr, 0, sizeof(hdr));
    fwrite(hdr, 4, 64, fp);

    /* 1. Mel filterbank [80 x 201] (already big-endian fp32) */
    write_pad128(fp);
    uint64_t off_mel = (uint64_t)ftell(fp);
    FILE *fm = fopen(argv[2], "rb");
    if (!fm) { perror(argv[2]); return 1; }
    uint8_t mel_raw[80 * 201 * 4];
    if (fread(mel_raw, 1, sizeof(mel_raw), fm) != sizeof(mel_raw)) { fprintf(stderr, "short mel\n"); return 1; }
    fclose(fm);
    fwrite(mel_raw, 1, sizeof(mel_raw), fp);

    /* 2. Frontend + positional embeddings + final layer norms */
    write_pad128(fp);
    uint64_t off_front = (uint64_t)ftell(fp);
    /* conv1: [384, 80, 3] -> reorder to [384, 3, 80] for contiguous [t-1, t, t+1] frames (fp32 BE) */
    load_f32(data, find_tensor("model.encoder.conv1.weight"), tmp, (size_t)D * NMELS * 3);
    for (int o = 0; o < D; o++)
        for (int k = 0; k < 3; k++)
            for (int c = 0; c < NMELS; c++)
                tmp2[(o * 3 + k) * NMELS + c] = tmp[(o * NMELS + c) * 3 + k];
    write_f32_vec_be(fp, tmp2, (size_t)D * NMELS * 3);
    load_f32(data, find_tensor("model.encoder.conv1.bias"), tmp, D); write_f32_vec_be(fp, tmp, D);

    /* conv2: [384, 384, 3] -> reorder to [384, 3*384=1152] and store as CELL-Q4_32 for 6-SPE GEMM! */
    write_pad128(fp);
    load_f32(data, find_tensor("model.encoder.conv2.weight"), tmp, (size_t)D * D * 3);
    for (int o = 0; o < D; o++)
        for (int k = 0; k < 3; k++)
            for (int c = 0; c < D; c++)
                tmp2[(o * 3 + k) * D + c] = tmp[(o * D + c) * 3 + k];
    write_q4_matrix(fp, tmp2, D, 3 * D, &max_err);
    write_pad128(fp);
    load_f32(data, find_tensor("model.encoder.conv2.bias"), tmp, D); write_f32_vec_be(fp, tmp, D);

    load_f32(data, find_tensor("model.encoder.embed_positions.weight"), tmp, (size_t)MSRC * D);
    write_f32_vec_be(fp, tmp, (size_t)MSRC * D);
    load_f32(data, find_tensor("model.encoder.layer_norm.weight"), tmp, D); write_f32_vec_be(fp, tmp, D);
    load_f32(data, find_tensor("model.encoder.layer_norm.bias"), tmp, D); write_f32_vec_be(fp, tmp, D);

    load_f32(data, find_tensor("model.decoder.embed_positions.weight"), tmp, (size_t)MTGT * D);
    write_f32_vec_be(fp, tmp, (size_t)MTGT * D);
    load_f32(data, find_tensor("model.decoder.layer_norm.weight"), tmp, D); write_f32_vec_be(fp, tmp, D);
    load_f32(data, find_tensor("model.decoder.layer_norm.bias"), tmp, D); write_f32_vec_be(fp, tmp, D);

    /* 3. Encoder layers (4) */
    write_pad128(fp);
    uint64_t off_enc = (uint64_t)ftell(fp);
    uint64_t enc_stride = 0;
    for (int l = 0; l < NE; l++) {
        uint64_t ls = (uint64_t)ftell(fp);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.self_attn_layer_norm.weight", l); load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.self_attn_layer_norm.bias", l);   load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.final_layer_norm.weight", l);     load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.final_layer_norm.bias", l);       load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.self_attn.q_proj.bias", l);       load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        write_f32_vec_be(fp, zeros, D); /* k_proj has no bias in Whisper */
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.self_attn.v_proj.bias", l);       load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.self_attn.out_proj.bias", l);     load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.fc1.bias", l);                    load_f32(data, find_tensor(tn), tmp, FFN); write_f32_vec_be(fp, tmp, FFN);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.fc2.bias", l);                    load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        write_pad128(fp);

        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.self_attn.q_proj.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)D * D);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.self_attn.k_proj.weight", l); load_f32(data, find_tensor(tn), tmp + (size_t)D * D, (size_t)D * D);
        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.self_attn.v_proj.weight", l); load_f32(data, find_tensor(tn), tmp + (size_t)2 * D * D, (size_t)D * D);
        write_q4_matrix(fp, tmp, 3 * D, D, &max_err); write_pad128(fp);

        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.self_attn.out_proj.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)D * D);
        write_q4_matrix(fp, tmp, D, D, &max_err); write_pad128(fp);

        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.fc1.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)FFN * D);
        write_q4_matrix(fp, tmp, FFN, D, &max_err); write_pad128(fp);

        snprintf(tn, sizeof(tn), "model.encoder.layers.%d.fc2.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)D * FFN);
        write_q4_matrix(fp, tmp, D, FFN, &max_err); write_pad128(fp);

        uint64_t lsz = (uint64_t)ftell(fp) - ls;
        if (l == 0) enc_stride = lsz; else if (lsz != enc_stride) { fprintf(stderr, "enc stride err\n"); return 1; }
    }

    /* 4. Decoder layers (4) */
    write_pad128(fp);
    uint64_t off_dec = (uint64_t)ftell(fp);
    uint64_t dec_stride = 0;
    for (int l = 0; l < ND; l++) {
        uint64_t ls = (uint64_t)ftell(fp);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.self_attn_layer_norm.weight", l);    load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.self_attn_layer_norm.bias", l);      load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.encoder_attn_layer_norm.weight", l); load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.encoder_attn_layer_norm.bias", l);   load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.final_layer_norm.weight", l);        load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.final_layer_norm.bias", l);          load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);

        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.self_attn.q_proj.bias", l);          load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        write_f32_vec_be(fp, zeros, D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.self_attn.v_proj.bias", l);          load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.self_attn.out_proj.bias", l);        load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);

        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.encoder_attn.q_proj.bias", l);       load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        write_f32_vec_be(fp, zeros, D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.encoder_attn.v_proj.bias", l);       load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.encoder_attn.out_proj.bias", l);     load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);

        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.fc1.bias", l);                       load_f32(data, find_tensor(tn), tmp, FFN); write_f32_vec_be(fp, tmp, FFN);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.fc2.bias", l);                       load_f32(data, find_tensor(tn), tmp, D); write_f32_vec_be(fp, tmp, D);
        write_pad128(fp);

        /* Self-attn QKV [1152 x 384] */
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.self_attn.q_proj.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)D * D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.self_attn.k_proj.weight", l); load_f32(data, find_tensor(tn), tmp + (size_t)D * D, (size_t)D * D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.self_attn.v_proj.weight", l); load_f32(data, find_tensor(tn), tmp + (size_t)2 * D * D, (size_t)D * D);
        write_q4_matrix(fp, tmp, 3 * D, D, &max_err); write_pad128(fp);

        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.self_attn.out_proj.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)D * D);
        write_q4_matrix(fp, tmp, D, D, &max_err); write_pad128(fp);

        /* Cross-attn Q [384 x 384] */
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.encoder_attn.q_proj.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)D * D);
        write_q4_matrix(fp, tmp, D, D, &max_err); write_pad128(fp);

        /* Cross-attn KV [768 x 384] (precomputed once over enc_out!) */
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.encoder_attn.k_proj.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)D * D);
        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.encoder_attn.v_proj.weight", l); load_f32(data, find_tensor(tn), tmp + (size_t)D * D, (size_t)D * D);
        write_q4_matrix(fp, tmp, 2 * D, D, &max_err); write_pad128(fp);

        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.encoder_attn.out_proj.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)D * D);
        write_q4_matrix(fp, tmp, D, D, &max_err); write_pad128(fp);

        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.fc1.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)FFN * D);
        write_q4_matrix(fp, tmp, FFN, D, &max_err); write_pad128(fp);

        snprintf(tn, sizeof(tn), "model.decoder.layers.%d.fc2.weight", l); load_f32(data, find_tensor(tn), tmp, (size_t)D * FFN);
        write_q4_matrix(fp, tmp, D, FFN, &max_err); write_pad128(fp);

        uint64_t lsz = (uint64_t)ftell(fp) - ls;
        if (l == 0) dec_stride = lsz; else if (lsz != dec_stride) { fprintf(stderr, "dec stride err\n"); return 1; }
    }

    /* 5. Tied embed_tokens / lm_head [51864 x 384] Q4 */
    write_pad128(fp);
    uint64_t off_embed = (uint64_t)ftell(fp);
    load_f32(data, find_tensor("model.decoder.embed_tokens.weight"), tmp, (size_t)V * D);
    write_q4_matrix(fp, tmp, V, D, &max_err);
    write_pad128(fp);

    uint64_t total_size = (uint64_t)ftell(fp);

    hdr[0]  = bswap32(0x43574849u); /* "CWHI" */
    hdr[1]  = bswap32(1u);
    hdr[2]  = bswap32((uint32_t)D);
    hdr[3]  = bswap32((uint32_t)FFN);
    hdr[4]  = bswap32((uint32_t)NE);
    hdr[5]  = bswap32((uint32_t)ND);
    hdr[6]  = bswap32((uint32_t)NH);
    hdr[7]  = bswap32((uint32_t)HD);
    hdr[8]  = bswap32((uint32_t)NMELS);
    hdr[9]  = bswap32((uint32_t)MSRC);
    hdr[10] = bswap32((uint32_t)MTGT);
    hdr[11] = bswap32((uint32_t)V);
    write_u64_be_pair(hdr, 12, off_mel);
    write_u64_be_pair(hdr, 14, off_front);
    write_u64_be_pair(hdr, 16, off_enc);
    write_u64_be_pair(hdr, 18, enc_stride);
    write_u64_be_pair(hdr, 20, off_dec);
    write_u64_be_pair(hdr, 22, dec_stride);
    write_u64_be_pair(hdr, 24, off_embed);
    write_u64_be_pair(hdr, 26, total_size);

    fseek(fp, 0, SEEK_SET);
    fwrite(hdr, 4, 64, fp);
    fclose(fp);
    free(tmp); free(tmp2); free(zeros);
    munmap((void *)map, (size_t)st.st_size);
    close(fd);

    printf("SUCCESS: wrote %s (%.2f MiB, enc_stride=%llu, dec_stride=%llu, max_q4_rel_err=%.4f)\n",
           argv[3], (double)total_size / (1024.0 * 1024.0),
           (unsigned long long)enc_stride, (unsigned long long)dec_stride, max_err);
    return 0;
}
