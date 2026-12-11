/* gguf.c - see gguf.h */
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int ggml_block_size(uint32_t t) {
    switch (t) {
    case GGML_F32: case GGML_F16: case GGML_BF16: return 1;
    case GGML_Q4_0: case GGML_Q4_1: case GGML_Q5_0: case GGML_Q5_1: case GGML_Q8_0: case GGML_Q8_1: case GGML_IQ4_NL: return 32;
    case GGML_NVFP4: case GGML_Q2_0: return 64;
    default: return 256;
    }
}

int ggml_type_size(uint32_t t) {
    switch (t) {
    case GGML_F32: return 4;
    case GGML_F16: case GGML_BF16: return 2;
    case GGML_Q4_0: return 18;
    case GGML_Q4_1: return 20;
    case GGML_Q5_0: return 22;
    case GGML_Q5_1: return 24;
    case GGML_Q8_0: return 34;
    case GGML_Q8_1: return 36;
    case GGML_Q2_K: return 84;
    case GGML_Q3_K: return 110;
    case GGML_Q4_K: return 144;
    case GGML_Q5_K: return 176;
    case GGML_Q6_K: return 210;
    case GGML_Q8_K: return 292;
    case GGML_IQ2_XXS: return 66;
    case GGML_IQ2_XS: return 74;
    case GGML_IQ2_S: return 82;
    case GGML_IQ3_XXS: return 98;
    case GGML_IQ3_S: return 110;
    case GGML_IQ4_NL: return 18;
    case GGML_IQ4_XS: return 136;
    case GGML_NVFP4: return 36;
    case GGML_IQ1_S: return 50;
    case GGML_Q2_0: return 18;
    default: return 0;
    }
}

const char *ggml_type_name(uint32_t t) {
    switch (t) {
    case GGML_F32: return "F32"; case GGML_F16: return "F16"; case GGML_BF16: return "BF16";
    case GGML_Q4_0: return "Q4_0"; case GGML_Q4_1: return "Q4_1"; case GGML_Q5_0: return "Q5_0";
    case GGML_Q5_1: return "Q5_1"; case GGML_Q8_0: return "Q8_0"; case GGML_Q2_K: return "Q2_K";
    case GGML_Q3_K: return "Q3_K"; case GGML_Q4_K: return "Q4_K"; case GGML_Q5_K: return "Q5_K";
    case GGML_Q6_K: return "Q6_K"; case GGML_Q8_K: return "Q8_K"; case GGML_NVFP4: return "NVFP4";
    case GGML_IQ2_XXS: return "IQ2_XXS"; case GGML_IQ2_XS: return "IQ2_XS"; case GGML_IQ2_S: return "IQ2_S";
    case GGML_IQ3_XXS: return "IQ3_XXS"; case GGML_IQ3_S: return "IQ3_S"; case GGML_IQ4_NL: return "IQ4_NL";
    case GGML_IQ4_XS: return "IQ4_XS"; case GGML_IQ1_S: return "IQ1_S"; case GGML_Q2_0: return "Q2_0";
    default: return "?";
    }
}

typedef struct { const uint8_t *p, *end; int ok; } Rd;

static uint64_t rd_u64(Rd *r) {
    if (r->p + 8 > r->end) { r->ok = 0; return 0; }
    uint64_t v; memcpy(&v, r->p, 8); r->p += 8; return v;
}
static uint32_t rd_u32(Rd *r) {
    if (r->p + 4 > r->end) { r->ok = 0; return 0; }
    uint32_t v; memcpy(&v, r->p, 4); r->p += 4; return v;
}

static int scalar_size(uint32_t t) {
    switch (t) {
    case GGUF_T_U8: case GGUF_T_I8: case GGUF_T_BOOL: return 1;
    case GGUF_T_U16: case GGUF_T_I16: return 2;
    case GGUF_T_U32: case GGUF_T_I32: case GGUF_T_F32: return 4;
    case GGUF_T_U64: case GGUF_T_I64: case GGUF_T_F64: return 8;
    default: return 0;
    }
}

static void skip_value(Rd *r, uint32_t type) {
    if (type == GGUF_T_STRING) {
        uint64_t n = rd_u64(r);
        if (r->p + n > r->end) { r->ok = 0; return; }
        r->p += n;
    } else if (type == GGUF_T_ARRAY) {
        uint32_t at = rd_u32(r);
        uint64_t n = rd_u64(r);
        if (at == GGUF_T_STRING || at == GGUF_T_ARRAY) {
            for (uint64_t i = 0; i < n && r->ok; i++) skip_value(r, at);
        } else {
            uint64_t sz = n * (uint64_t)scalar_size(at);
            if (!scalar_size(at) || r->p + sz > r->end) { r->ok = 0; return; }
            r->p += sz;
        }
    } else {
        int s = scalar_size(type);
        if (!s || r->p + s > r->end) { r->ok = 0; return; }
        r->p += s;
    }
}

/* the n tensor infos at r (after the metadata), their data in mf after the alignment padding */
static int read_tensors(const MappedFile *mf, Rd *r, uint64_t alignment, GGUFTensor *ts, uint64_t n_t,
                        char *err, int errlen) {
    for (uint64_t i = 0; i < n_t && r->ok; i++) {
        GGUFTensor *t = &ts[i];
        uint64_t nl = rd_u64(r);
        if (r->p + nl > r->end) { r->ok = 0; break; }
        size_t cp = nl < sizeof(t->name) - 1 ? (size_t)nl : sizeof(t->name) - 1;
        memcpy(t->name, r->p, cp);
        t->name[cp] = 0;
        r->p += nl;
        t->n_dims = rd_u32(r);
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->n_dims && d < 4; d++) t->ne[d] = (int64_t)rd_u64(r);
        t->type = rd_u32(r);
        t->offset = rd_u64(r);
    }
    if (!r->ok) { snprintf(err, errlen, "corrupt GGUF tensor info"); return 0; }
    uint64_t pos = (uint64_t)(r->p - mf->data);
    pos = (pos + alignment - 1) / alignment * alignment;
    const uint8_t *data_start = mf->data + pos;
    for (uint64_t i = 0; i < n_t; i++) {
        GGUFTensor *t = &ts[i];
        int bs = ggml_block_size(t->type), tsz = ggml_type_size(t->type);
        if (!tsz) { snprintf(err, errlen, "tensor %s has unsupported type %u", t->name, t->type); return 0; }
        uint64_t n = 1;
        for (int d = 0; d < 4; d++) n *= (uint64_t)t->ne[d];
        t->nbytes = n / bs * tsz;
        t->data = data_start + t->offset;
        if (t->data + t->nbytes > mf->data + mf->size) {
            snprintf(err, errlen, "tensor %s out of file bounds (truncated download?)", t->name);
            return 0;
        }
    }
    return 1;
}

/* A sparse image (map_set_sparse) holds only what was read: the header first, read in growing
 * steps until it parses whole, then every tensor but those the model reads on demand
 * (gguf_on_demand). */
static int load_header(const MappedFile *mf) {
    for (uint64_t have = 1u << 20;; have *= 4) {
        if (have > mf->size) have = mf->size;
        if (!map_load(mf->data, (size_t)have)) return 0;
        Rd r = { mf->data + 4, mf->data + have, have >= 24 };
        rd_u32(&r);
        const uint64_t n_t = rd_u64(&r), n_kv = rd_u64(&r);
        for (uint64_t i = 0; i < n_kv && r.ok; i++) {
            const uint64_t kl = rd_u64(&r);
            if (r.p + kl > r.end) r.ok = 0;
            else r.p += kl;
            skip_value(&r, rd_u32(&r));
        }
        for (uint64_t i = 0; i < n_t && r.ok; i++) {
            const uint64_t nl = rd_u64(&r);
            if (r.p + nl > r.end) { r.ok = 0; break; }
            r.p += nl;
            const uint32_t nd = rd_u32(&r);
            for (uint32_t d = 0; d < nd && r.ok; d++) rd_u64(&r);
            rd_u32(&r);
            rd_u64(&r);
        }
        if (r.ok || have == mf->size) return 1;
    }
}

int gguf_is_expert(const GGUFTensor *t) {
    return t->n_dims == 3 && strstr(t->name, "_exps") != NULL;
}

int gguf_on_demand(const GGUFTensor *t) {
    return gguf_is_expert(t) || !strcmp(t->name, "per_layer_token_embd.weight");
}

static int load_tensors(const GGUFTensor *ts, uint64_t n_t, char *err, int errlen) {
    for (uint64_t i = 0; i < n_t; i++)
        if (!gguf_on_demand(&ts[i]) && !map_load(ts[i].data, (size_t)ts[i].nbytes)) {
            snprintf(err, errlen, "cannot read tensor %s from the file", ts[i].name);
            return 0;
        }
    return 1;
}

/* the files 2..n of a split model, named like the first one ("...-00001-of-00003.gguf") */
static int open_splits(GGUF *g, const char *path, int n_split, char *err, int errlen) {
    const size_t pl = strlen(path);
    const char *tail = "-00001-of-00000.gguf";
    const size_t tl = strlen(tail);
    if (n_split > GGUF_MAX_SPLIT + 1 || pl < tl || memcmp(path + pl - tl, "-00001-of-", 10)) {
        snprintf(err, errlen, "split model: open its first file (-00001-of-%05d.gguf)", n_split);
        return 0;
    }
    for (int k = 2; k <= n_split; k++) {
        char p[1024];
        if (pl >= sizeof(p)) { snprintf(err, errlen, "path too long"); return 0; }
        memcpy(p, path, pl + 1);
        snprintf(p + pl - tl, sizeof(p) - (pl - tl), "-%05d-of-%05d.gguf", k, n_split);
        MappedFile *mf = &g->split[g->n_split];
        if (!map_file(mf, p)) { snprintf(err, errlen, "split model: cannot open/map '%s' (%s)", p, map_file_error()); return 0; }
        g->n_split++;
        if (mf->sparse && !load_header(mf)) { snprintf(err, errlen, "'%s': cannot read its header", p); return 0; }
        Rd r = { mf->data, mf->data + mf->size, 1 };
        if (mf->size < 24 || memcmp(r.p, "GGUF", 4) != 0) { snprintf(err, errlen, "'%s' is not a GGUF file", p); return 0; }
        r.p += 4;
        rd_u32(&r);
        const uint64_t n_t = rd_u64(&r), n_kv = rd_u64(&r);
        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv && r.ok; i++) {
            const uint64_t kl = rd_u64(&r);
            const uint8_t *key = r.p;
            r.p += kl;
            const uint32_t type = rd_u32(&r);
            if (kl == 17 && !memcmp(key, "general.alignment", 17) && type == GGUF_T_U32 && r.p + 4 <= r.end) {
                uint32_t a; memcpy(&a, r.p, 4); alignment = a;
            }
            skip_value(&r, type);
        }
        if (!r.ok) { snprintf(err, errlen, "'%s': corrupt GGUF metadata", p); return 0; }
        GGUFTensor *ts = (GGUFTensor *)realloc(g->tensors, sizeof(GGUFTensor) * (size_t)(g->n_tensors + n_t));
        if (!ts) { snprintf(err, errlen, "out of memory"); return 0; }
        g->tensors = ts;
        memset(ts + g->n_tensors, 0, sizeof(GGUFTensor) * (size_t)n_t);
        if (!read_tensors(mf, &r, alignment, ts + g->n_tensors, n_t, err, errlen)) return 0;
        if (mf->sparse && !load_tensors(ts + g->n_tensors, n_t, err, errlen)) return 0;
        g->n_tensors += n_t;
    }
    return 1;
}

int gguf_open(GGUF *g, const char *path, char *err, int errlen) {
    memset(g, 0, sizeof(*g));
    if (!map_file(&g->mf, path)) { snprintf(err, errlen, "cannot open/map '%s' (%s)", path, map_file_error()); return 0; }
    if (g->mf.sparse && !load_header(&g->mf)) { snprintf(err, errlen, "cannot read the header of '%s'", path); goto fail; }
    Rd r = { g->mf.data, g->mf.data + g->mf.size, 1 };
    if (g->mf.size < 24 || memcmp(r.p, "GGUF", 4) != 0) { snprintf(err, errlen, "not a GGUF file"); goto fail; }
    r.p += 4;
    g->version = rd_u32(&r);
    if (g->version < 2) { snprintf(err, errlen, "unsupported GGUF version %u", g->version); goto fail; }
    g->n_tensors = rd_u64(&r);
    g->n_kv = rd_u64(&r);
    g->kv = (GGUFKV *)calloc(g->n_kv, sizeof(GGUFKV));
    g->tensors = (GGUFTensor *)calloc(g->n_tensors, sizeof(GGUFTensor));
    g->alignment = 32;
    for (uint64_t i = 0; i < g->n_kv && r.ok; i++) {
        GGUFKV *kv = &g->kv[i];
        kv->key_len = rd_u64(&r);
        kv->key = (const char *)r.p;
        r.p += kv->key_len;
        kv->type = rd_u32(&r);
        if (kv->type == GGUF_T_ARRAY) {
            const uint8_t *save = r.p;
            kv->arr_type = rd_u32(&r);
            kv->arr_len = rd_u64(&r);
            kv->val = r.p;
            r.p = save;
        } else {
            kv->val = r.p;
        }
        skip_value(&r, kv->type);
    }
    if (!r.ok) { snprintf(err, errlen, "corrupt GGUF metadata"); goto fail; }
    g->alignment = (uint64_t)gguf_get_int(g, "general.alignment", 32);
    if (!read_tensors(&g->mf, &r, g->alignment, g->tensors, g->n_tensors, err, errlen)) goto fail;
    if (g->mf.sparse && !load_tensors(g->tensors, g->n_tensors, err, errlen)) goto fail;

    const int n_split = (int)gguf_get_int(g, "split.count", 1);
    if (n_split > 1 && !open_splits(g, path, n_split, err, errlen)) goto fail;
    return 1;
fail:
    gguf_close(g);
    return 0;
}

void gguf_close(GGUF *g) {
    free(g->kv);
    free(g->tensors);
    unmap_file(&g->mf);
    for (int i = 0; i < g->n_split; i++) unmap_file(&g->split[i]);
    memset(g, 0, sizeof(*g));
}

const GGUFKV *gguf_find(const GGUF *g, const char *key) {
    size_t kl = strlen(key);
    for (uint64_t i = 0; i < g->n_kv; i++)
        if (g->kv[i].key_len == kl && memcmp(g->kv[i].key, key, kl) == 0) return &g->kv[i];
    return NULL;
}

static int64_t read_int(uint32_t type, const uint8_t *p) {
    switch (type) {
    case GGUF_T_U8: return *p;
    case GGUF_T_I8: return *(const int8_t *)p;
    case GGUF_T_BOOL: return *p != 0;
    case GGUF_T_U16: { uint16_t v; memcpy(&v, p, 2); return v; }
    case GGUF_T_I16: { int16_t v; memcpy(&v, p, 2); return v; }
    case GGUF_T_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
    case GGUF_T_I32: { int32_t v; memcpy(&v, p, 4); return v; }
    case GGUF_T_U64: { uint64_t v; memcpy(&v, p, 8); return (int64_t)v; }
    case GGUF_T_I64: { int64_t v; memcpy(&v, p, 8); return v; }
    case GGUF_T_F32: { float v; memcpy(&v, p, 4); return (int64_t)v; }
    case GGUF_T_F64: { double v; memcpy(&v, p, 8); return (int64_t)v; }
    default: return 0;
    }
}

int64_t gguf_get_int(const GGUF *g, const char *key, int64_t def) {
    const GGUFKV *kv = gguf_find(g, key);
    if (!kv || kv->type == GGUF_T_STRING || kv->type == GGUF_T_ARRAY) return def;
    return read_int(kv->type, kv->val);
}

double gguf_get_float(const GGUF *g, const char *key, double def) {
    const GGUFKV *kv = gguf_find(g, key);
    if (!kv) return def;
    if (kv->type == GGUF_T_F32) { float v; memcpy(&v, kv->val, 4); return v; }
    if (kv->type == GGUF_T_F64) { double v; memcpy(&v, kv->val, 8); return v; }
    if (kv->type == GGUF_T_STRING || kv->type == GGUF_T_ARRAY) return def;
    return (double)read_int(kv->type, kv->val);
}

const char *gguf_get_str(const GGUF *g, const char *key, uint64_t *len) {
    const GGUFKV *kv = gguf_find(g, key);
    if (!kv || kv->type != GGUF_T_STRING) return NULL;
    uint64_t n; memcpy(&n, kv->val, 8);
    if (len) *len = n;
    return (const char *)kv->val + 8;
}

int64_t gguf_arr_int(const GGUFKV *kv, uint64_t i) {
    if (kv->type != GGUF_T_ARRAY || i >= kv->arr_len) return 0;
    int s = scalar_size(kv->arr_type);
    return read_int(kv->arr_type, kv->val + i * (uint64_t)s);
}

const char *gguf_next_str(const uint8_t **cursor, uint64_t *len) {
    uint64_t n; memcpy(&n, *cursor, 8);
    const char *s = (const char *)*cursor + 8;
    *cursor += 8 + n;
    *len = n;
    return s;
}

const GGUFTensor *gguf_tensor(const GGUF *g, const char *name) {
    for (uint64_t i = 0; i < g->n_tensors; i++)
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}
