/* gpu_dx.h - optional Direct3D 12 GPU (Windows; Xbox One in Game mode).
 *
 * The quantized weights of the dense layers (Q4_K, Q6_K) are copied once into GPU memory.
 * When the model allows it (dx_dense_*), tokens and prompt chunks go through the GPU from
 * embedding to logits; otherwise only their matmuls run there. d3d12.dll is
 * loaded at runtime: without a usable device the engine runs CPU-only. */
#ifndef PITHOS_GPU_DX_H
#define PITHOS_GPU_DX_H

#include "model.h"

typedef struct Dx Dx;

/* One matmul as the CPU path describes it: out[t * ostride + r] = row r of w . row t of xq. */
typedef struct {
    const uint8_t *w;               /* host address of the weight matrix (Mat.data) */
    const block_q8_K *xq; int xstride;  /* activation rows, xstride blocks apart */
    int nt;
    float *out; int ostride;
} DxJob;

/* Print the Direct3D 12 adapters (index, name, dedicated memory). */
void dx_list_devices(void);

/* device: an index from dx_list_devices, or -1 for the adapter with the most dedicated memory.
 * info receives a one-line description, or why the GPU is not used. */
Dx  *dx_create(const Model *m, int device, char *info, int infolen);
void dx_destroy(Dx *d);

/* Is this weight matrix in GPU memory? */
int dx_has(const Dx *d, const uint8_t *w);

/* Run the jobs (all matrices must satisfy dx_has) and wait for the results.
 * Returns 0 if the GPU failed: nothing was written and the caller computes them on the CPU. */
int dx_matmul(Dx *d, const DxJob *jobs, int n);

/* ---- routed experts in GPU memory (--stream-experts): slots of one expert each, which the model's
 * expert cache fills and empties; dx_has / dx_matmul then also take the gate, up and down slices of
 * an expert in a slot. Returns the number of slots in at most `bytes`, 0 if the experts' types do
 * not suit the GPU kernels (Q4_K, Q6_K) or no memory is left. */
int  dx_experts_init(Dx *d, const Model *m, size_t bytes);
/* the slots layer l's experts can go to: count of them from *first (layers whose experts have the
 * same size share them) */
int  dx_expert_slots(const Dx *d, int l, int *first);
/* expert e of layer l into slot s, from its slices in host memory (they must be there); 0 if the GPU failed */
int  dx_expert_put(Dx *d, int l, int e, int s);
/* slot s holds no expert any more */
void dx_expert_clear(Dx *d, int s);

/* ---- whole forward pass (routed experts: see dx_dense_set_moe): every step of a token or of a prompt chunk
 * on the GPU, which keeps its own KV cache ([n_attn][n_ctx][kvd] f16, like the CPU) and
 * convolution state. */
/* 0 if the model or the GPU memory does not allow it; info says why, or what was set up */
int  dx_dense_init(Dx *d, const Model *m, int n_ctx, int n_batch, char *info, int infolen);
/* n (<= n_batch) tokens at positions pos0.. : x their embeddings [n][dim]; rope_cs / rope_swa
 * cos[hd/2] | sin[hd/2] per position [n][hd] (rope_swa NULL: none). logits (NULL: not needed)
 * receives the n_vocab floats of the last token, x_last (if not NULL) its residual row; without
 * logits, x_last receives the residual rows of all n tokens [n][dim] (a bidirectional model, which
 * has no output: its attention sees the whole chunk). Returns 0 if the GPU failed. */
int  dx_dense_forward(Dx *d, const float *x, int n, const float *rope_cs, const float *rope_swa, int pos0, float *logits,
                      float *x_last);   /* as vk_dense_forward */
/* MoE models (single tokens only: prompt chunks take the matmuls-only path): at each MoE layer the
 * pass stops after the FFN norm and fn gets the token's residual row x [dim]. fn picks the
 * experts, writes those in GPU slots (dx_expert_put) to ids and their weights to w, at most
 * DX_MOE_MAX, and returns their count; the weighted sum of the others goes to y [dim]. The GPU
 * computes the first and adds both. Set it before dx_dense_forward. */
#define DX_MOE_MAX 8
typedef int (*DxMoeFn)(void *arg, int layer, const float *x, int *ids, float *w, float *y);
void dx_dense_set_moe(Dx *d, DxMoeFn fn, void *arg);
/* copy KV rows [r0, r1) / the convolution state between the host arrays and the GPU copy */
void dx_dense_kv(Dx *d, uint16_t *kc, uint16_t *vc, int r0, int r1, int to_gpu);
void dx_dense_conv(Dx *d, float *conv, int to_gpu);

#endif
