/* vision.c - the LFM3-VL vision encoder and projector (see vision.h), ported from Liquid's
 * modeling_lfm3_vl.py and image_processing_lfm3_vl.py (d1-2B):
 *
 * A picture is capped at the checkpoint's pixel budget (PIL bicubic), resized to multiples of 32
 * (torchvision's bicubic), scaled to [-1, 1] and cut into 16 x 16 patches, listed by 2 x 2 merge
 * block (the block's four patches together, blocks in rows). The encoder: a linear patch embedding
 * (its two temporal halves summed: a picture is one frame seen twice; a video's frame pair gives each
 * half its own frame, video_processing_lfm3_vl.py), RMSNorm, then 14 layers of
 * RMSNorm -> operator -> residual, RMSNorm -> SwiGLU -> residual; the operator a gated depthwise 3 x 3
 * convolution over the patch grid (in_proj to B, C, x; C * conv(B * x); out_proj), or bidirectional
 * attention with 16 query and 8 key-value heads of 64, RMSNorm on q and k, axial 2D RoPE (the first
 * quarter of a head's rotation pairs turned by the patch's row, the second by its column, theta
 * 1e6). The projector: LayerNorm, each block's four patches side by side (4096), Linear -> GELU ->
 * Linear to the language model's size. */
#include "vision.h"
#include "gpu_vk.h"
#include "model.h"
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_VLAYER 32

typedef struct {
    int attn;
    const float *ln1, *ln2;
    Mat in_proj, out_proj, q, k, v, o, gate, up, down;
    const float *conv_w, *qn, *kn;
} VLayer;

struct Vision {
    Model m;
    Context *c;
    ThreadPool *pool;
    int D, nh, nkv, hd, ff, lm_dim, n_layer, patch;
    double min_px, max_px;      /* the processor's pixel range (clip.vision.image_min / max_pixels) */
    Mat patch_w;                /* [D][3 * patch * patch], F32: the two temporal halves summed */
    Mat patch_t;                /* [D][2][3 * patch * patch], F32: the halves side by side, for frame pairs */
    const float *emb_norm, *pn_w, *pn_b, *mm0_b, *mm2_b;
    VLayer L[MAX_VLAYER];
    Mat mm0, mm2;               /* F32 (see vision_load) */
    Mat mm0h, mm2h;             /* the same as the file holds them, for the GPU */
    Vulkan *vk;                 /* the GPU its F16 matrices are on (vision_set_vk), or NULL */
    float *owned[4];
};

static int fp(Vision *v, const char *name, int n, const float **out, char *err, int errlen) {
    return (*out = model_f32(&v->m, name, n, err, errlen)) != NULL;
}

/* a matrix of the file in F32, for float inputs */
static int as_f32(Vision *v, Mat *w, int slot) {
    float *f = (float *)malloc(sizeof(float) * (size_t)w->rows * w->cols);
    if (!f) return 0;
    for (int r = 0; r < w->rows; r++) dequant_row(w->type, w->data + (size_t)r * w->row_bytes, f + (size_t)r * w->cols, w->cols);
    v->owned[slot] = f;
    w->type = GGML_F32;
    w->data = (const uint8_t *)f;
    w->row_bytes = sizeof(float) * (size_t)w->cols;
    return 1;
}

Vision *vision_load(const char *mmproj, ThreadPool *pool, int lm_dim, char *err, int errlen) {
    Vision *v = (Vision *)calloc(1, sizeof(Vision));
    if (!model_load_vision_encoder(&v->m, mmproj, err, errlen)) { free(v); return NULL; }
    const GGUF *g = &v->m.gguf;
    v->pool = pool;
    v->D = v->m.dim;
    v->nh = (int)gguf_get_int(g, "clip.vision.attention.head_count", 16);
    v->nkv = (int)gguf_get_int(g, "clip.vision.attention.head_count_kv", v->nh);
    v->hd = v->D / v->nh;
    v->ff = (int)gguf_get_int(g, "clip.vision.feed_forward_length", 0);
    v->patch = (int)gguf_get_int(g, "clip.vision.patch_size", 16);
    v->n_layer = (int)gguf_get_int(g, "clip.vision.block_count", 0);
    v->lm_dim = lm_dim;
    v->min_px = (double)gguf_get_int(g, "clip.vision.image_min_pixels", 65536);
    v->max_px = (double)gguf_get_int(g, "clip.vision.image_max_pixels", 16777216);
    int ok = v->n_layer > 0 && v->n_layer <= MAX_VLAYER && v->patch == 16 && v->hd == 64 && v->nh % v->nkv == 0;
    if (!ok) snprintf(err, errlen, "%s: a vision encoder of an unexpected shape", mmproj);
    char nm[96];
#define NM(s) (snprintf(nm, sizeof(nm), "v.blk.%d." s, l), nm)
    for (int l = 0; l < v->n_layer && ok; l++) {
        VLayer *L = &v->L[l];
        L->attn = gguf_tensor(g, NM("attn_q.weight")) != NULL;
        ok = fp(v, NM("ln1.weight"), v->D, &L->ln1, err, errlen) && fp(v, NM("ln2.weight"), v->D, &L->ln2, err, errlen) &&
             model_mat(&v->m, NM("ffn_gate.weight"), &L->gate, err, errlen) && model_mat(&v->m, NM("ffn_up.weight"), &L->up, err, errlen) &&
             model_mat(&v->m, NM("ffn_down.weight"), &L->down, err, errlen);
        if (ok && L->attn)
            ok = model_mat(&v->m, NM("attn_q.weight"), &L->q, err, errlen) && model_mat(&v->m, NM("attn_k.weight"), &L->k, err, errlen) &&
                 model_mat(&v->m, NM("attn_v.weight"), &L->v, err, errlen) && model_mat(&v->m, NM("attn_out.weight"), &L->o, err, errlen) &&
                 fp(v, NM("attn_q_norm.weight"), v->hd, &L->qn, err, errlen) && fp(v, NM("attn_k_norm.weight"), v->hd, &L->kn, err, errlen);
        else if (ok)
            ok = model_mat(&v->m, NM("conv2d_in_proj.weight"), &L->in_proj, err, errlen) &&
                 model_mat(&v->m, NM("conv2d_out_proj.weight"), &L->out_proj, err, errlen) &&
                 fp(v, NM("conv2d_spatial.weight"), 9 * v->D, &L->conv_w, err, errlen);
    }
#undef NM
    /* the layers' matrices: F16 as Liquid publishes them, or Q8_0 (its activations rounded to int8:
     * a few percent off in the embeddings); BF16 has no kernel here */
    if (ok && v->L[0].gate.type == GGML_BF16) {
        snprintf(err, errlen, "%s: a BF16 vision projector, which Pithos does not read: use the F16 one (mmproj-d1-2B-F16.gguf)", mmproj);
        ok = 0;
    }
    if (ok && v->L[0].gate.type != GGML_F16 && v->L[0].gate.type != GGML_F32)
        fprintf(stderr, "note: a quantized vision projector reads pictures less precisely than the F16 one\n");
    ok = ok && fp(v, "v.embedding_norm.weight", v->D, &v->emb_norm, err, errlen) &&
         fp(v, "mm.input_norm.weight", v->D, &v->pn_w, err, errlen) && fp(v, "mm.input_norm.bias", v->D, &v->pn_b, err, errlen) &&
         model_mat(&v->m, "mm.0.weight", &v->mm0, err, errlen) && model_mat(&v->m, "mm.2.weight", &v->mm2, err, errlen) &&
         fp(v, "mm.0.bias", v->mm0.rows, &v->mm0_b, err, errlen) && fp(v, "mm.2.bias", lm_dim, &v->mm2_b, err, errlen);
    if (ok && (v->mm0.cols != 4 * v->D || v->mm2.rows != lm_dim)) {
        snprintf(err, errlen, "the vision projector does not fit this model (embedding size %d)", lm_dim);
        ok = 0;
    }
    /* the patch embedding: [patch][patch][3][D] twice (the temporal halves), summed */
    const GGUFTensor *p0 = ok ? gguf_tensor(g, "v.patch_embd.weight") : NULL, *p1 = ok ? gguf_tensor(g, "v.patch_embd.weight.1") : NULL;
    const int pk = 3 * v->patch * v->patch;
    if (ok && (!p0 || !p1 || p0->ne[0] * p0->ne[1] * p0->ne[2] != pk || p0->ne[3] != v->D || p0->type != p1->type ||
               (p0->type != GGML_F16 && p0->type != GGML_F32))) {
        snprintf(err, errlen, "%s: no patch embedding of the expected shape", mmproj);
        ok = 0;
    }
    if (ok) {
        float *w = (float *)malloc(sizeof(float) * (size_t)pk * v->D), *b = (float *)malloc(sizeof(float) * (size_t)pk * v->D);
        float *t = (float *)malloc(sizeof(float) * (size_t)2 * pk * v->D);
        dequant_row(p0->type, p0->data, w, pk * v->D);
        dequant_row(p1->type, p1->data, b, pk * v->D);
        for (int d = 0; d < v->D; d++) {
            memcpy(t + (size_t)d * 2 * pk, w + (size_t)d * pk, sizeof(float) * (size_t)pk);
            memcpy(t + (size_t)d * 2 * pk + pk, b + (size_t)d * pk, sizeof(float) * (size_t)pk);
        }
        for (size_t i = 0; i < (size_t)pk * v->D; i++) w[i] += b[i];
        free(b);
        v->owned[2] = w;
        v->owned[3] = t;
        v->patch_w = (Mat){ GGML_F32, (const uint8_t *)w, v->D, pk, sizeof(float) * (size_t)pk, 0 };
        v->patch_t = (Mat){ GGML_F32, (const uint8_t *)t, v->D, 2 * pk, sizeof(float) * (size_t)2 * pk, 0 };
    }
    /* The projector's input (a LayerNorm output) has outliers: rounded to int8 like other
     * activations it would lose precision (audio.c). Its two matrices in F32 multiply float inputs. */
    v->mm0h = v->mm0;
    v->mm2h = v->mm2;
    ok = ok && as_f32(v, &v->mm0, 0) && as_f32(v, &v->mm2, 1);
    if (ok && !(v->c = ctx_create(&v->m, pool, 1, 512))) { snprintf(err, errlen, "not enough memory for the vision encoder"); ok = 0; }
    if (!ok) { vision_free(v); return NULL; }
    return v;
}

int vision_set_vk(Vision *v, Vulkan *vk) {
    if (!vk || v->L[0].gate.type != GGML_F16) return 0;
    const Mat *ms[MAX_VLAYER * 9 + 2];
    int n = 0;
    for (int l = 0; l < v->n_layer; l++) {
        VLayer *L = &v->L[l];
        const Mat *each[9] = { &L->in_proj, &L->out_proj, &L->q, &L->k, &L->v, &L->o, &L->gate, &L->up, &L->down };
        for (int i = 0; i < 9; i++) if (each[i]->data) ms[n++] = each[i];
    }
    ms[n++] = &v->mm0h;
    ms[n++] = &v->mm2h;
    const int on = vk_add_f16(vk, ms, n);
    v->vk = on ? vk : NULL;
    return on;
}

void vision_free(Vision *v) {
    if (!v) return;
    if (v->c) ctx_free(v->c);
    for (int i = 0; i < 4; i++) free(v->owned[i]);
    model_free(&v->m);
    free(v);
}

/* ------------------------------------------------------------------ the processor */

int vision_size(const Vision *v, int w, int h, int max_pixels, int *rw, int *rh) {
    if (max_pixels > 0 && (int64_t)w * h > max_pixels) {   /* media.cap_pixels */
        const double scale = sqrt((double)max_pixels / ((double)w * h));
        w = (int)(w * scale) > 1 ? (int)(w * scale) : 1;
        h = (int)(h * scale) > 1 ? (int)(h * scale) : 1;
    }
    const int f = 32;
    const double mn = v->min_px, mx = v->max_px;
    if ((w > h ? (double)w / h : (double)h / w) > 200) return 0;
    int hb = (int)nearbyint((double)h / f) * f, wb = (int)nearbyint((double)w / f) * f;   /* round half to even */
    if ((double)hb * wb > mx) {
        const double beta = sqrt((double)h * w / mx);
        hb = (int)fmax(f, floor(h / beta / f) * f);
        wb = (int)fmax(f, floor(w / beta / f) * f);
    } else if ((double)hb * wb < mn) {
        const double beta = sqrt(mn / ((double)h * w));
        hb = (int)ceil(h * beta / f) * f;
        wb = (int)ceil(w * beta / f) * f;
    }
    *rw = wb;
    *rh = hb;
    return 1;
}

int vision_tokens(const Vision *v, int w, int h, int max_pixels) {
    int rw, rh;
    return vision_size(v, w, h, max_pixels, &rw, &rh) ? rw / 32 * (rh / 32) : 0;
}

int vision_video_pick(int total, double fps, int max_frames, int *idx) {
    int num = (int)(total / fps * 2.0);
    if (num < 4) num = 4;
    if (num > max_frames) num = max_frames;
    if (num > total) num = total;
    for (int i = 0; i < num; i++)   /* np.linspace(0, total - 1, num).round() */
        idx[i] = i == num - 1 ? total - 1 : (int)nearbyint(i * ((double)(total - 1) / (num > 1 ? num - 1 : 1)));
    if (num & 1) idx[num] = idx[num - 1];
    return num;
}

void vision_pair_time(const int *idx, int pair, double fps, int averaged, char *s, int n) {
    const int a = idx[2 * pair], b = idx[2 * pair + 1];
    const double t = averaged ? (a / fps + b / fps) / 2 : (a + b) / (2 * fps);
    /* Python's format(t, ".1f"): the nearest tenth, a tie (exact in binary) to even */
    const double p = 10 * t, e = fma(10, t, -p);   /* 10 t exactly: p + e */
    long long k = (long long)floor(p);
    double d = p - ((double)k + 0.5);
    if (d == 0) d = e;
    if (d > 0 || (d == 0 && (k & 1))) k++;
    snprintf(s, (size_t)n, "<%lld.%d seconds>", k / 10, (int)(k % 10));
}

int vision_video_size(int frames, int w, int h, int *rw, int *rh) {
    const int f = 32;
    const double mn = 4096, mx = 25165824;   /* the video processor's pixel range, over every frame */
    if (h < f || w < f) {
        const double scale = fmax((double)f / h, (double)f / w);
        h = (int)(h * scale);
        w = (int)(w * scale);
    }
    if ((w > h ? (double)w / h : (double)h / w) > 200) return 0;
    int hb = (int)nearbyint((double)h / f) * f, wb = (int)nearbyint((double)w / f) * f;
    const double tb = nearbyint(frames / 2.0) * 2;
    if (tb * hb * wb > mx) {
        const double beta = sqrt((double)frames * h * w / mx);
        hb = (int)fmax(f, floor(h / beta / f) * f);
        wb = (int)fmax(f, floor(w / beta / f) * f);
    } else if (tb * hb * wb < mn) {
        const double beta = sqrt(mn / ((double)frames * h * w));
        hb = (int)ceil(h * beta / f) * f;
        wb = (int)ceil(w * beta / f) * f;
    }
    *rw = wb;
    *rh = hb;
    return 1;
}

/* ------------------------------------------------------------------ the encoder */

/* out = x times w, 32 rows of x at a time: they stay in cache while every row of w passes */
static double t_mm, t_att;   /* PITHOS_VISION_PROF: seconds in the matmuls and the attention */

static void mm(Vision *v, const Mat *w, const float *x, int n, float *out) {
    const double t0 = time_sec();
    if (v->vk && w->type == GGML_F16 && vk_matmul_f16(v->vk, w->data, x, n, out)) { t_mm += time_sec() - t0; return; }
    for (int i = 0; i < n; i += 32) {
        const int k = n - i < 32 ? n - i : 32;
        ctx_matmul(v->c, w, x + (size_t)i * w->cols, k, out + (size_t)i * w->rows);
    }
    t_mm += time_sec() - t0;
}

static void rms(float *o, const float *x, const float *w, int n, float eps) {
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)x[i] * x[i];
    const float r = 1.0f / sqrtf((float)(s / n) + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * r * w[i];
}

typedef struct {
    Vision *v;
    int N, gh, gw, l;
    const int *py, *px;        /* each patch's row and column */
    const int *at;             /* [gh][gw]: the patch at a grid position */
    float *t, *y, *q, *k, *vv, *att, *cs;
} Work;

/* the gated depthwise convolution of one channel block: y[n][c] = C * conv(B * x) */
static void conv_task(void *arg, int task, int tid) {
    (void)tid;
    Work *w = (Work *)arg;
    const int D = w->v->D, c0 = task * 64, c1 = c0 + 64 < D ? c0 + 64 : D;
    const float *cw = w->v->L[w->l].conv_w;
    for (int n = 0; n < w->N; n++)
        for (int c = c0; c < c1; c++) {
            float s = 0;
            for (int dy = -1; dy <= 1; dy++) {
                const int yy = w->py[n] + dy;
                if (yy < 0 || yy >= w->gh) continue;
                for (int dx = -1; dx <= 1; dx++) {
                    const int xx = w->px[n] + dx;
                    if (xx < 0 || xx >= w->gw) continue;
                    const float *t = w->t + (size_t)w->at[yy * w->gw + xx] * 3 * D;
                    s += cw[(c * 3 + dy + 1) * 3 + dx + 1] * t[c] * t[2 * D + c];
                }
            }
            w->y[(size_t)n * D + c] = w->t[(size_t)n * 3 * D + D + c] * s;
        }
}

/* q and k of one patch: RMSNorm per head, then the axial rotation */
static void qk_task(void *arg, int n, int tid) {
    (void)tid;
    Work *w = (Work *)arg;
    const Vision *v = w->v;
    const VLayer *L = &v->L[w->l];
    const int hd = v->hd, half = hd / 2;
    const float *cs = w->cs + (size_t)n * 2 * hd, *sn = cs + hd;
    for (int which = 0; which < 2; which++) {
        const int nh = which ? v->nkv : v->nh;
        float *x = (which ? w->k : w->q) + (size_t)n * nh * hd;
        for (int h = 0; h < nh; h++) {
            float *e = x + h * hd, tmp[128];
            rms(tmp, e, which ? L->kn : L->qn, hd, v->m.eps);
            for (int i = 0; i < hd; i++) {
                const float rot = i < half ? -tmp[i + half] : tmp[i - half];
                e[i] = tmp[i] * cs[i] + rot * sn[i];
            }
        }
    }
}

/* attention of one head over every patch, for 32 query patches */
static void attn_task(void *arg, int task, int tid) {
    (void)tid;
    Work *w = (Work *)arg;
    const Vision *v = w->v;
    const int hd = v->hd, N = w->N, blocks = (N + 31) / 32, h = task / blocks, n0 = task % blocks * 32;
    const int kh = h / (v->nh / v->nkv), qs = v->nh * hd, ks = v->nkv * hd;
    float *s = (float *)malloc(sizeof(float) * (size_t)N);
    const float scale = 1.0f / sqrtf((float)hd);
    for (int n = n0; n < n0 + 32 && n < N; n++) {
        const float *q = w->q + (size_t)n * qs + h * hd;
        float mx = -1e30f;
        for (int j = 0; j < N; j++) {
            s[j] = KS.dot_f32(q, w->k + (size_t)j * ks + kh * hd, hd) * scale;
            if (s[j] > mx) mx = s[j];
        }
        double sum = 0;
        for (int j = 0; j < N; j++) sum += s[j] = expf(s[j] - mx);
        float acc[128] = { 0 };
        for (int j = 0; j < N; j++) {
            const float *vv = w->vv + (size_t)j * ks + kh * hd, p = s[j];
            for (int i = 0; i < hd; i++) acc[i] += p * vv[i];
        }
        float *o = w->att + (size_t)n * qs + h * hd;
        const float inv = (float)(1.0 / sum);
        for (int i = 0; i < hd; i++) o[i] = acc[i] * inv;
    }
    free(s);
}

/* row-wise work on the threads: RMSNorm of x into h (w set), x += y, or the SwiGLU (gu = silu(gu) * up) */
typedef struct { Work *w; int op; const float *norm; float *x, *h, *y, *gu, *up; int cols; } RowJob;

static void row_task(void *arg, int task, int tid) {
    (void)tid;
    const RowJob *r = (const RowJob *)arg;
    const int D = r->w->v->D, N = r->w->N, n0 = task * 64, n1 = n0 + 64 < N ? n0 + 64 : N;
    for (int n = n0; n < n1; n++) {
        if (r->op == 0) rms(r->h + (size_t)n * D, r->x + (size_t)n * D, r->norm, D, r->w->v->m.eps);
        else if (r->op == 1)
            for (int i = 0; i < D; i++) r->x[(size_t)n * D + i] += r->y[(size_t)n * D + i];
        else
            for (int i = 0; i < r->cols; i++) {
                float *g = r->gu + (size_t)n * r->cols + i;
                *g = *g / (1.0f + expf(-*g)) * r->up[(size_t)n * r->cols + i];
            }
    }
}

static void rows(Work *w, int op, const float *norm, float *x, float *h, float *y, float *gu, float *up, int cols) {
    RowJob r = { w, op, norm, x, h, y, gu, up, cols };
    pool_run(w->v->pool, row_task, &r, (w->N + 63) / 64);
}

static void dump(const char *what, const float *x, size_t n) {
    const char *pre = getenv("PITHOS_VISION_DUMP");
    if (!pre) return;
    char path[1024];
    snprintf(path, sizeof(path), "%s.%s", pre, what);
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(x, sizeof(float), n, f); fclose(f); }
}

/* the patches of a picture at the grid's size by merge block, each [3][P][P] in [-1, 1], stride floats
 * apart in pix; each patch's row and column, and the patch at a grid position */
static void patches(const Vision *v, const Image *sized, float *pix, int stride, int *py, int *px, int *at) {
    const int P = v->patch, rw = sized->w, gh = sized->h / P, gw = rw / P;
    int n = 0;
    for (int by = 0; by < gh / 2; by++)
        for (int bx = 0; bx < gw / 2; bx++)
            for (int my = 0; my < 2; my++)
                for (int mx = 0; mx < 2; mx++, n++) {
                    const int yy = 2 * by + my, xx = 2 * bx + mx;
                    py[n] = yy;
                    px[n] = xx;
                    at[yy * gw + xx] = n;
                    float *o = pix + (size_t)n * stride;
                    for (int c = 0; c < 3; c++)
                        for (int y = 0; y < P; y++)
                            for (int x = 0; x < P; x++)
                                o[(c * P + y) * P + x] = ((float)sized->rgb[((size_t)(yy * P + y) * rw + xx * P + x) * 3 + c] - 127.5f) / 127.5f;
                }
}

static float *encode(Vision *v, const Mat *pw, float *pix, int gh, int gw, int *py, int *px, int *at, int *n_tokens, double t_start);

float *vision_embed(Vision *v, const Image *im, int max_pixels, int *n_tokens, char *err, int errlen) {
    const double t_start = time_sec();
    t_mm = t_att = 0;
    int rw, rh;
    if (!vision_size(v, im->w, im->h, max_pixels, &rw, &rh)) { snprintf(err, errlen, "a picture longer than 200 times its width"); return NULL; }
    /* the processor: capped (PIL), resized to the grid (torchvision) */
    Image capped = *im, sized = *im;
    int own_capped = 0, own_sized = 0;
    if (max_pixels > 0 && (int64_t)im->w * im->h > max_pixels) {
        const double scale = sqrt((double)max_pixels / ((double)im->w * im->h));
        const int cw = (int)(im->w * scale) > 1 ? (int)(im->w * scale) : 1, ch = (int)(im->h * scale) > 1 ? (int)(im->h * scale) : 1;
        image_resize_bicubic(im, cw, ch, &capped);
        own_capped = 1;
        sized = capped;
    }
    if (rw != capped.w || rh != capped.h) {
        image_resize_bicubic_torch(&capped, rw, rh, &sized);
        own_sized = 1;
    }
    const int P = v->patch, gh = rh / P, gw = rw / P, N = gh * gw, pk = 3 * P * P;
    float *pix = (float *)malloc(sizeof(float) * (size_t)N * pk);
    int *py = (int *)malloc(sizeof(int) * (size_t)N), *px = (int *)malloc(sizeof(int) * (size_t)N), *at = (int *)malloc(sizeof(int) * (size_t)N);
    patches(v, &sized, pix, pk, py, px, at);
    if (own_capped) image_free(&capped);
    if (own_sized) image_free(&sized);
    dump("pixels", pix, (size_t)N * pk);
    return encode(v, &v->patch_w, pix, gh, gw, py, px, at, n_tokens, t_start);
}

float *vision_embed_pair(Vision *v, const Image *a, const Image *b, int rw, int rh, int *n_tokens) {
    const double t_start = time_sec();
    t_mm = t_att = 0;
    const int P = v->patch, gh = rh / P, gw = rw / P, N = gh * gw, pk = 3 * P * P;
    float *pix = (float *)malloc(sizeof(float) * (size_t)N * 2 * pk);
    int *py = (int *)malloc(sizeof(int) * (size_t)N), *px = (int *)malloc(sizeof(int) * (size_t)N), *at = (int *)malloc(sizeof(int) * (size_t)N);
    for (int f = 0; f < 2; f++) {   /* the frames resized to the grid (torchvision), one temporal half each */
        const Image *im = f ? b : a;
        Image sized = *im;
        const int own = im->w != rw || im->h != rh;
        if (own) image_resize_bicubic_torch(im, rw, rh, &sized);
        patches(v, &sized, pix + f * pk, 2 * pk, py, px, at);
        if (own) image_free(&sized);
    }
    dump("pixels", pix, (size_t)N * 2 * pk);
    return encode(v, &v->patch_t, pix, gh, gw, py, px, at, n_tokens, t_start);
}

/* the encoder and the projector over one frame's patches pix [gh * gw][pw->cols] (frees pix, py, px, at) */
static float *encode(Vision *v, const Mat *pw, float *pix, int gh, int gw, int *py, int *px, int *at, int *n_tokens, double t_start) {
    const int N = gh * gw, D = v->D;
    int n;

    /* the axial rotation of each patch: [cos hd][sin hd] */
    const int hd = v->hd, q4 = hd / 4;
    float *cs = (float *)malloc(sizeof(float) * (size_t)N * 2 * hd);
    for (n = 0; n < N; n++)
        for (int i = 0; i < hd; i++) {
            const int f = i % (hd / 2), axis = f >= q4, j = f % q4;
            const float inv = 1.0f / powf(1e6f, (float)(2 * j) / (float)(hd / 2));
            const float a = (float)(axis ? px[n] : py[n]) * inv;
            cs[(size_t)n * 2 * hd + i] = cosf(a);
            cs[(size_t)n * 2 * hd + hd + i] = sinf(a);
        }

    float *x = (float *)malloc(sizeof(float) * (size_t)N * D), *h = (float *)malloc(sizeof(float) * (size_t)N * D);
    float *t = (float *)malloc(sizeof(float) * (size_t)N * (3 * D > 2 * v->ff ? 3 * D : 2 * v->ff));
    float *y = (float *)malloc(sizeof(float) * (size_t)N * (D > v->ff ? D : v->ff));
    float *q = (float *)malloc(sizeof(float) * (size_t)N * v->nh * hd), *k = (float *)malloc(sizeof(float) * (size_t)N * v->nkv * hd);
    float *vv = (float *)malloc(sizeof(float) * (size_t)N * v->nkv * hd), *att = (float *)malloc(sizeof(float) * (size_t)N * v->nh * hd);
    mm(v, pw, pix, N, h);
    free(pix);
    for (n = 0; n < N; n++) rms(x + (size_t)n * D, h + (size_t)n * D, v->emb_norm, D, v->m.eps);
    Work w = { v, N, gh, gw, 0, py, px, at, t, y, q, k, vv, att, cs };
    for (int l = 0; l < v->n_layer; l++) {
        const VLayer *L = &v->L[l];
        w.l = l;
        rows(&w, 0, L->ln1, x, h, NULL, NULL, NULL, 0);
        if (L->attn) {
            mm(v, &L->q, h, N, q);
            mm(v, &L->k, h, N, k);
            mm(v, &L->v, h, N, vv);
            const double ta = time_sec();
            pool_run(v->pool, qk_task, &w, N);
            if (!(v->vk && v->hd == 64 && vk_attention_f32(v->vk, q, k, vv, N, v->nh, v->nkv, att)))
                pool_run(v->pool, attn_task, &w, v->nh * ((N + 31) / 32));
            t_att += time_sec() - ta;
            mm(v, &L->o, att, N, y);
        } else {
            mm(v, &L->in_proj, h, N, t);
            float *g = (float *)malloc(sizeof(float) * (size_t)N * D);
            w.y = g;
            pool_run(v->pool, conv_task, &w, (D + 63) / 64);
            mm(v, &L->out_proj, g, N, y);
            free(g);
            w.y = y;
        }
        rows(&w, 1, NULL, x, NULL, y, NULL, NULL, 0);
        rows(&w, 0, L->ln2, x, h, NULL, NULL, NULL, 0);
        const int F = v->ff;
        float *gu = t, *up = t + (size_t)N * F;
        mm(v, &L->gate, h, N, gu);
        mm(v, &L->up, h, N, up);
        rows(&w, 2, NULL, NULL, NULL, NULL, gu, up, F);
        mm(v, &L->down, gu, N, y);
        rows(&w, 1, NULL, x, NULL, y, NULL, NULL, 0);
    }
    dump("tower", x, (size_t)N * D);

    /* the projector: LayerNorm, each block's four patches side by side, Linear, GELU, Linear */
    for (n = 0; n < N; n++) {
        const float *a = x + (size_t)n * D;
        double s = 0, s2 = 0;
        for (int i = 0; i < D; i++) s += a[i];
        const double mean = s / D;
        for (int i = 0; i < D; i++) s2 += (a[i] - mean) * (a[i] - mean);
        const float r = 1.0f / sqrtf((float)(s2 / D) + 1e-6f);
        for (int i = 0; i < D; i++) h[(size_t)n * D + i] = (float)(a[i] - mean) * r * v->pn_w[i] + v->pn_b[i];
    }
    const int T = N / 4, H1 = v->mm0.rows;
    float *p1 = (float *)malloc(sizeof(float) * (size_t)T * H1), *out = (float *)malloc(sizeof(float) * (size_t)T * v->lm_dim);
    if (!(v->vk && vk_matmul_f16(v->vk, v->mm0h.data, h, T, p1))) mm(v, &v->mm0, h, T, p1);
    for (int i = 0; i < T; i++)
        for (int j = 0; j < H1; j++) {
            float *e = p1 + (size_t)i * H1 + j;
            const float z = *e + v->mm0_b[j];
            *e = 0.5f * z * (1.0f + erff(z * 0.70710678118654752f));
        }
    if (!(v->vk && vk_matmul_f16(v->vk, v->mm2h.data, p1, T, out))) mm(v, &v->mm2, p1, T, out);
    for (int i = 0; i < T; i++)
        for (int j = 0; j < v->lm_dim; j++) out[(size_t)i * v->lm_dim + j] += v->mm2_b[j];
    dump("features", out, (size_t)T * v->lm_dim);
    free(p1);
    free(x); free(h); free(t); free(y); free(q); free(k); free(vv); free(att); free(cs);
    free(py); free(px); free(at);
    if (getenv("PITHOS_VISION_PROF"))
        fprintf(stderr, "vision: %d patches in %.3f s (matmuls %.3f%s, attention %.3f)%c", N, time_sec() - t_start, t_mm,
                v->vk ? " on the GPU" : "", t_att, 10);
    *n_tokens = T;
    return out;
}
