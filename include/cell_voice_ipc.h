#ifndef CELL_VOICE_IPC_H
#define CELL_VOICE_IPC_H

#include <stdint.h>

#define CELL_VOICE_NUM_SPES 6
#define CELL_WHISPER_MAGIC  0x43574849u /* "CWHI" */
#define CELL_TTS_MAGIC      0x43545453u /* "CTTS" */

#define CELL_CMD_SHUTDOWN       0u
#define CELL_CMD_GEMM_Q4        1u /* Batched Q4xQ11 GEMM: Y[B,M] = act(X[B,K] @ W^T + bias) */
#define CELL_CMD_ENC_ATTN       2u /* 6-SPE Bidirectional Q8 Attention (6 heads, N=1500, HD=64) */
#define CELL_CMD_DEC_ATTN       3u /* 6-SPE Single-Query Q8 Attention (6 heads, seq_len<=1500, HD=64) */
#define CELL_CMD_LM_ARGMAX      4u /* 6-SPE Tied LM Head [51864 x 384] + suppress mask argmax */
#define CELL_CMD_TTS_CONV_Q8    5u /* 6-SPE Q8/FP32 1D Conv / Gemm for VITS HiFi-GAN TTS */

#define CELL_ACT_NONE           0u
#define CELL_ACT_GELU_TANH      1u

typedef struct {
    uint64_t ea_w;      /* GEMM/LM: W_q4 | ATTN: Q */
    uint64_t ea_x;      /* GEMM/LM: X    | ATTN: K_q8 */
    uint64_t ea_aux0;   /* GEMM: bias | LM: suppress_bits | ATTN: V_q8 */
    uint64_t ea_y;      /* GEMM: Y    | ATTN: O */
    uint64_t ea_aux1;   /* ATTN: K_sc */
    uint64_t ea_aux2;   /* ATTN: V_sc */
    uint64_t ea_stats;  /* cell_spe_stat_t[6] */
    uint32_t cmd;
    uint32_t seq;
    uint32_t M;         /* GEMM/LM: M | ATTN: n_heads (6) */
    uint32_t K;         /* GEMM/LM: K | ATTN: seq_len (<= 1500) */
    uint32_t spe_count; /* 6 */
    uint32_t p0;        /* GEMM: B | ATTN: stride_n (max_seq: 448 or 1500) */
    uint32_t p1;        /* GEMM: act_flag | LM: batch_tiles */
    uint32_t p2;        /* GEMM: out_stride | LM: use_suppress */
    uint32_t pad[10];
} __attribute__((aligned(128))) cell_job_t;

typedef struct {
    uint32_t spe_id;
    uint32_t last_ticks;
    uint64_t total_ticks;
    uint64_t total_bytes;
    uint64_t total_flops;
    uint32_t jobs_done;
    uint32_t best_idx;
    float    best_val;
    uint32_t pad[21];
} __attribute__((aligned(128))) cell_spe_stat_t;

typedef struct {
    uint64_t ea_job;
    uint64_t ea_stats;
    uint32_t spe_id;
    uint32_t spe_count;
    uint32_t pad[26];
} __attribute__((aligned(128))) cell_spe_init_t;

#endif /* CELL_VOICE_IPC_H */
