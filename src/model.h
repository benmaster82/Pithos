/* model.h - LFM2 / LFM2-MoE / LFM3 hybrid (short-conv + GQA attention + sparse MoE),
 * Qwen3.5 / 3.6 MoE (Gated DeltaNet + gated GQA attention + MoE with a shared expert) and
 * Inkling 2 (looped MoE transformer, relative-position attention, depth attention) forward pass. */
#ifndef PITHOS_MODEL_H
#define PITHOS_MODEL_H

#include <stdio.h>
#include "gguf.h"
#include "platform.h"
#include "quant.h"

typedef struct {
    uint32_t type;
    const uint8_t *data;
    int rows, cols;
    size_t row_bytes;
    size_t expert_stride;   /* bytes between experts for 3D expert tensors */
} Mat;

#define MAX_EXPERT 256

typedef struct {
    int is_attn, is_moe, is_swa;    /* is_swa: sliding-window attention (LFM3) */
    int is_delta;                   /* Gated DeltaNet (Qwen3.5); neither attention nor delta: short conv */
    int attn_idx, conv_idx, delta_idx;
    const float *attn_norm, *ffn_norm;
    const float *post_op_norm, *post_ffn_norm;  /* LFM3 sandwich norms, or NULL */
    /* short conv */
    Mat in_proj, out_proj;
    const float *conv_w;            /* [dim][l_cache] */
    /* attention */
    Mat wq, wk, wv, wo;
    const float *q_norm, *k_norm;
    Mat attn_gate;                  /* LFM3: per-head sigmoid output gate [n_head][dim], or no data */
    /* dense ffn */
    Mat w_gate, w_up, w_down;
    /* Gated DeltaNet: qkv and z projections, per-V-head alpha / beta, depthwise causal conv over
     * qkv, decay -exp(A_log) (ssm_a) and its bias (ssm_dt), the per-head output norm */
    Mat ssm_qkv, ssm_z, ssm_alpha, ssm_beta, ssm_out;
    const float *ssm_conv;          /* [2 * k_dim + v_dim][ssm_conv_k] */
    const float *ssm_a, *ssm_dt;    /* [ssm_vh] */
    const float *ssm_norm;          /* [ssm_d] */
    /* moe */
    Mat router;                     /* [n_expert][dim], F32 */
    const float *exp_bias;          /* [n_expert] or NULL */
    Mat gate_exps, up_exps, down_exps;
    /* shared expert (Qwen3.5), added with the weight sigmoid(sh_inp . h); no data: none */
    Mat sh_gate, sh_up, sh_down;
    const float *sh_inp;            /* [dim] */
    /* Inkling 2: gate_exps holds the fused [gate | up] experts; r of the relative-position bias
     * [n_head * n_rel], the output gate [n_head * head_dim], the sink logits [n_head] and, on the
     * full-attention layers, the input-dependent K / V conv taps [n_kv_head * l_cache] (F32) */
    Mat ik_rel, ik_gate, ik_sink, ik_kdyn, ik_vdyn;
    const float *ik_rel_bias;                   /* [extent][n_rel] */
    const float *ik_q_clip, *ik_rel_clip;       /* [n_head][head_dim], [n_head][n_rel] */
    const float *ik_k_conv, *ik_v_conv, *ik_o_conv, *ik_f_conv;    /* [channels][l_cache] */
    const float *ik_q_norm, *ik_k_norm, *ik_v_norm;                /* full-attention layers; SWA: attn_norm */
    const float *ik_attn_query, *ik_ffn_query;  /* depth-attention queries [1 or 3][dim] (NULL on layer 0), [dim] */
    const float *ik_gu_scale, *ik_down_scale;   /* per-expert output scales [n_expert], or NULL */
    /* Qwen4 hyper-connections, before the token mixer (attn) and before the MoE (ffn): the norm
     * gammas [hc][dim], [down | inject] [hc_lr + hc][hc * dim] and up [hc * dim][hc_lr] */
    const float *hc_attn_norm, *hc_ffn_norm;
    Mat hc_attn_di, hc_attn_up, hc_ffn_di, hc_ffn_up;
    /* Qwen4 PLE (its one n-gram embedding layer): key [hc * dim][ple_dim], value [dim][ple_dim],
     * the grouped norm gammas [hc][dim] and the depthwise conv taps [hc * dim][ple_conv_k] */
    Mat ple_key, ple_value;
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv;
    /* Qwen4 sparse attention's indexer (F32): q [idx_heads * idx_dim][dim], k [idx_dim][dim], norms [idx_dim] */
    Mat idx_q, idx_k;
    const float *idx_q_norm, *idx_k_norm;
} Layer;

/* Inkling 2: what a core layer gets from the previous pass (controllers of its q, k, v and FFN inputs) */
typedef struct {
    const float *msg_query;         /* [4][dim] */
    Mat down[4], gain[4], forget[4];    /* [gate_rank][2 * dim], [dim][gate_rank] x 2, F32 */
} IkLoop;

typedef struct {
    GGUF gguf;
    char arch[32];
    int n_layer, dim, n_head, n_kv_head, head_dim, n_vocab;
    int ff_dense, ff_exp, n_expert, n_expert_used, l_cache, n_ctx_train;
    int gating;                     /* 1 softmax, 2 sigmoid */
    int norm_topk;
    float eps, rope_base, rope_base_swa;
    const float *rope_freqs;        /* per-frequency divisors of the full-attention layers, or NULL */
    int swa_window;                 /* sliding-window size of is_swa layers (tokens, current one included) */
    int add_bos;                    /* tokenizer.ggml.add_bos_token (default 1) */
    int bidir;                      /* attention over the whole chunk, not causal (the LFM3-Audio depth decoder) */
    int embedding;                  /* an embedding model (attention.causal false, CLS pooling): bidir, the short
                                     * conv centred on its token, one vector per text (ctx_embed) */
    int n_rot;                      /* RoPE on the first n_rot dims of each head (head_dim: all) */
    int q_gate;                     /* attn_q gives per head [q | gate]: output * sigmoid(gate) (Qwen3.5);
                                     * 2: the gate from its own matrix, attn_gate (MiniCPM5) */
    int decision;                   /* lfm3.decision.type: a d1 decision model (decide.c), 1 lfm3-d1, 2 lfm3-d1-omni (hears audio) */
    float dtemp[3];                 /* its calibration temperatures: noul, choice, score */
    int ssm_conv_k, ssm_kh, ssm_vh, ssm_d;  /* DeltaNet: conv taps, K and V heads, head size */
    int ff_shexp;                   /* shared expert size, 0: none */
    /* Inkling 2 (inkling2_loop): the layers [loop_start, loop_end) run n_pass times; every run of a
     * layer is a cache slot of its own (the layers, then the core again per extra pass) */
    int ik, n_slot, loop_start, loop_end, n_pass, gate_rank, res_block, n_rel, rel_extent, log_floor;
    int ik_ch;                      /* conv state channels per slot: K, V, attention out, FFN out */
    float qk_clip, rel_clip, log_alpha, situ_beta, situ_lb, exp_scale, softcap;
    const float *embd_norm, *out_query;     /* [dim]: norm of the token embeddings, depth query of the output */
    IkLoop *ik_loop;                /* [loop_end - loop_start] */
    /* Qwen4 (qwen4exp): hc residual streams of dim each instead of one, mixed by low-rank
     * hyper-connections (rank hc_lr) around every block and at the output (hc_head_*); the
     * DeltaNet output gate is a sigmoid (gdn_sigmoid); n-gram hash embeddings on layer ple_layer:
     * ple_n_heads rows of ple_dim from ple_table, the rows of head h at ple_off[h] + hash % ple_voc[h] */
    int hc, hc_lr, gdn_sigmoid;
    const float *hc_head_norm;
    Mat hc_head_down, hc_head_up;
    int ple_layer, ple_ngram, ple_per_gram, ple_n_heads, ple_dim, ple_conv_k, ple_eos, ple_img;
    uint64_t ple_mult[4];
    uint32_t ple_off[16], ple_voc[16];
    Mat ple_table;
    /* Qwen4 sparse attention: a token attends to the qsa_topk / qsa_kpool blocks of qsa_kpool
     * positions its indexer scores best, plus its incomplete block; 0: dense */
    int qsa_kpool, qsa_topk, idx_heads, idx_dim;
    void **owned; int n_owned;      /* tensors converted at load (BF16 -> F32) */
    Mat embed, output;
    const float *final_norm;
    Layer *layers;
    int n_attn, n_conv, n_delta;
    uint64_t bytes_per_token;       /* estimate of weight bytes touched per decoded token */
    struct XCache *xc;              /* routed experts read on demand (model_stream_experts), or NULL */
} Model;

typedef struct Context Context;

enum { CAT_ATTN, CAT_CONV, CAT_DENSE, CAT_ROUTER, CAT_EXP_GU, CAT_EXP_DOWN, CAT_LOGITS, N_CAT };

typedef struct {
    double t_matmul, t_attn, t_moe_route;
    double t_cat[N_CAT], bytes_cat[N_CAT];
    uint64_t calls_cat[N_CAT];
    double t_forward;
    uint64_t pred_hits, pred_total;     /* next-layer expert prediction accuracy */
    uint64_t gpu_experts;               /* expert evaluations served by the GPU */
    double t_gpu_wait;                  /* time spent waiting for GPU results */
    uint64_t xc_hits, xc_misses;        /* experts read on demand: found in memory / read from the file */
    double xc_bytes, t_xc_read;         /* the bytes read for them, and the time it took */
    uint64_t expert_hits[64 * 64];  /* [layer][expert] usage counters (first 64 layers) */
} Stats;

int  model_load(Model *m, const char *path, char *err, int errlen);
/* the speech encoder of an LFM3-Audio mmproj file, as a Model without vocabulary */
int  model_load_audio_encoder(Model *m, const char *path, char *err, int errlen);
/* the vision encoder of an LFM3-VL / d1 mmproj file: its tensors only (vision.c) */
int  model_load_vision_encoder(Model *m, const char *path, char *err, int errlen);
/* A stack of LFM2 / LFM3 blocks of an mmproj file, as a Model without vocabulary: the tensors
 * <prefix><layer>.{ln1,ln2,attn_*,conv_*,ffn_*,attn_post_norm,ffn_post_norm}, sizes read from them,
 * NEOX RoPE base 1e6 on every head dimension. window > 0: every attention layer sees the last
 * window positions; bidir: attention over the whole chunk instead (positions restart per chunk). */
int  model_load_lfm_part(Model *m, const char *path, const char *prefix, const char *final_norm, int window, int bidir,
                         char *err, int errlen);
/* a tensor of m's file as a matrix / as F32[n]; 0 / NULL with err if missing or of another type */
int  model_mat(Model *m, const char *name, Mat *mat, char *err, int errlen);
const float *model_f32(Model *m, const char *name, int n, char *err, int errlen);
void model_free(Model *m);
/* A model opened as a sparse image (map_set_sparse) reads its routed experts from the file when a
 * token needs them, keeping at most cap_bytes of them (the least recently used leave first).
 * Returns 0 if the model is not sparse or has no routed experts. */
int  model_stream_experts(Model *m, size_t cap_bytes);

/* n_ctx: KV capacity in tokens; n_batch: max tokens per forward call chunk. */
Context *ctx_create(Model *m, ThreadPool *pool, int n_ctx, int n_batch);
void     ctx_free(Context *c);
int      ctx_pos(const Context *c);
int      ctx_n_ctx(const Context *c);
void     ctx_reset(Context *c);
void     ctx_set_prefetch(Context *c, int on);
struct Gpu;
void     ctx_set_gpu(Context *c, struct Gpu *g);
struct Dx;
/* info: whether single tokens run entirely on the GPU (returns 1), or why not */
int      ctx_set_dx(Context *c, struct Dx *d, char *info, int infolen);
/* with --stream-experts: the weights the Direct3D 12 GPU holds leave the memory (read back if the
 * CPU needs them after all), room for more experts; returns their bytes */
size_t   ctx_drop_gpu_copies(Context *c);
/* with --stream-experts: the expert cache in Direct3D 12 GPU slots (the GPU computes the experts,
 * their RAM copies go); returns the number of slots, 0 if the experts stay on the CPU */
int      ctx_experts_on_gpu(Context *c);
struct Vulkan;
/* matmuls on the Vulkan GPU; info: whether single tokens run entirely there (returns 1), or why not */
int      ctx_set_vk(Context *c, struct Vulkan *v, char *info, int infolen);

/* Snapshot / restore the recurrent state + position (KV entries beyond pos are ignored). Inkling's
 * snapshot also holds the sliding-window slots' last positions (their KV is a ring): its size,
 * bytes, grows with pos up to the window; for the other models it is ctx_conv_bytes. */
typedef struct { int pos; float *conv; size_t bytes; } CtxSnapshot;
void ctx_snapshot(const Context *c, CtxSnapshot *s);
void ctx_restore(Context *c, const CtxSnapshot *s);
void ctx_snapshot_free(CtxSnapshot *s);
size_t ctx_conv_bytes(const Context *c);

/* Serialize the KV cache rows [0, n) (prompt reuse across processes); for Inkling those of the
 * full-attention slots (the window ones are in the snapshots). The recurrent state
 * travels separately as a CtxSnapshot; ctx_kv_read does not change the position.
 * ctx_kv_read loads the first n rows of a block written with n_file rows. */
size_t ctx_kv_bytes(const Context *c, int n);
int    ctx_kv_write(const Context *c, int n, FILE *f);
int    ctx_kv_read(Context *c, int n, int n_file, FILE *f);

/* Feed tokens; returns logits (n_vocab floats, owned by ctx) for the last token,
 * or NULL if the context is full or was lost with a failing GPU (then reset, see ctx_lost). */
float *ctx_forward(Context *c, const int *tokens, int n);
/* Like ctx_forward but writes logits for every token into out[n][n_vocab]. */
int ctx_forward_all(Context *c, const int *tokens, int n, float *out);
/* Token ids -1, -2... in ctx_forward stand for rows 0, 1... of rows[n][dim] (audio embeddings);
 * the caller keeps them alive while they are fed. NULL clears them. */
void ctx_set_embeds(Context *c, const float *rows, int n);
/* The layers over input rows x[n][dim] instead of tokens (CPU); hidden[n][dim] receives the output
 * after the final norm. Returns 0 if the context is full. */
int ctx_forward_embd(Context *c, const float *x, int n, float *hidden);
/* An embedding model's vector of a text (CPU) from an empty context, n tokens in one chunk (n <= n_batch):
 * the first token's hidden state after the final norm, scaled to length 1, in out[dim]. 0 if n does not fit. */
int ctx_embed(Context *c, const int *tokens, int n, float *out);
/* A d1 decision pass (CPU) from an empty context over n tokens in one chunk (n <= n_batch):
 * grp[t] is -1 on the state, else the token's question (its tokens contiguous). On full-attention
 * layers a state token sees every token, a question token the state and its own question; the
 * other layers stay causal. logits[nr][n_vocab] receives the rows' logits; hidden[nh][dim] the
 * hidden states of the positions hrows after the final norm, and keys those of positions
 * [0, n_keys) ([n_keys][dim], a pointer read's keys). 0 if n does not fit. */
int ctx_decide(Context *c, const int *tokens, int n, const int *grp, const int *rows, int nr, float *logits,
               const int *hrows, int nh, float *hidden, int n_keys, float *keys);
/* The last token's hidden state after the final norm ([dim]), as the logits of the last
 * ctx_forward were computed from it; NULL if that pass ran on OpenCL's decode path, which keeps
 * it on the device. */
const float *ctx_hidden(const Context *c);
/* on: single tokens leave OpenCL's decode path for the CPU one, so that ctx_hidden has them */
void ctx_need_hidden(Context *c, int on);
/* Whether a single token runs entirely on a GPU (Direct3D 12 or Vulkan, dense models), without
 * the thread pool: then the pool is free for other work while it runs on another thread. */
int ctx_token_on_gpu(const Context *c);
/* out[n][w->rows] = x[n][w->cols] times w, on the context's threads (w->cols a multiple of 256 if quantized) */
void ctx_matmul(Context *c, const Mat *w, const float *x, int n, float *out);
/* How many times the context was lost with a failing GPU (it then goes on on the CPU). */
int ctx_lost(const Context *c);

Stats *ctx_stats(Context *c);

#endif
