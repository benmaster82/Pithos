/* decide.c - System One decisions of a d1 model (see decide.h), ported from Liquid's prompt.py,
 * attention.py, pointer.py and api.py (d1-2B):
 *
 * The prompt is ChatML: <|startoftext|><|im_start|>user\n, the state (a string as it is, any other
 * JSON value as json.dumps(indent=2)), "\n\n\nQUESTION:\n", the question's text, its options and the
 * reply rule, then <|im_end|>\n<|im_start|>assistant\n<think></think>. A noul, choice or score answer
 * is read at that last token: a softmax over its options' tokens (yes / no, the digits of a score, a
 * choice's option codes A, B...), each option scoring its best form, through the checkpoint's
 * temperature. The typed answers have answer slots of their own after it, "name:" markers read at
 * their colon tokens:
 *   - a multiple choice, one yes / no a option ("billing":, "shipping":), through the "multiple" table;
 *   - an estimate (a number with a range), one slot over the grid's values, as the tokenizer's own
 *     numbers when each is one token, else as option codes; its quantiles read at the "estimate"
 *     table's levels;
 *   - a read (text, number or date written in the state), "start:" and "end:", each slot's hidden state
 *     scored against the state tokens' (a pointer, position 0 standing for nothing): the likeliest span
 *     of at most 512 (text) or 32 tokens, found when P(found) >= 0.5, through the "found:" tables, then
 *     mapped back to the caller's characters, and a number or date parsed from it (values.c).
 *
 * "set" attention: up to set_size questions are packed after one state, [state][q1]..[qN], each
 * further question opening on "QUESTION:\n" again; on the full-attention layers the state reads all
 * of it and each question the state and itself (ctx_decide). The state text is the caller's: a
 * special token written in it gets a zero-width space after its first character (prompt.py plain). */
#include "decide.h"
#include "decide_calib.h"
#include "values.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { Q_NOUL, Q_CHOICE, Q_SCORE, Q_READ, Q_EST, Q_MULTI, Q_BOX, Q_BOXES };

#define EDGE_VALUES 1000     /* a box edge: the thousandths 0..999, one token each (box.py THOUSANDTHS) */
#define INSTANCES 16         /* a boxes question's blocks without "max" (prompt 1) */

#define LEAD "<|im_end|>\n<|im_start|>assistant\n<think></think>"
#define BOS_USER "<|startoftext|><|im_start|>user\n"

typedef struct {
    const char *name;
    const Json *q;
    int kind, n_opt;
    int *ids, *nid;             /* [n_opt][4] readout tokens, [n_opt] how many (an estimate: its grid's) */
    char (*code)[8];            /* option codes */
    char *suffix;               /* the question up to its last answer slot */
    int n_slot, off[256];       /* the answer slots, as offsets from the suffix's last token */
    int at[256];                /* their positions in the sequence */
    double *p;                  /* [n_opt] the answer: probabilities, a multiple choice's P(yes) each */
    /* a read */
    const char *rtype;
    int cap, first, last, seq;
    double found;
    /* an estimate */
    double low, high, step;
    int size, numbers, high_int;
    /* a box (1 block) or boxes: each block's P(present) and its four edges' distributions */
    int blocks;
    double *bp, *be;            /* [blocks], [blocks][4][EDGE_VALUES] */
    const Json *voice;          /* spoken instructions (a clip), or NULL */
    float *vemb;                /* [vn][dim] its embeddings, for the <|audio|> tokens of the suffix */
    int vn;
} Question;

/* a spoken question's place in its text until its clip's markup replaces it (media.py SPOKEN, U+E000) */
#define SPOKEN "\xEE\x80\x80"

/* ------------------------------------------------------------------ tokens */

static int *enc(const Tokenizer *tk, const char *s, int n, int *len) {
    if (n < 0) n = (int)strlen(s);
    int cap = n + 16, *ids = (int *)malloc(sizeof(int) * (size_t)cap);
    *len = tok_encode(tk, s, n, 1, ids, cap);
    return ids;
}

/* the token of s when s is one token, else -1 */
static int one_token(const Tokenizer *tk, const char *s) {
    int n, *ids = enc(tk, s, -1, &n);
    const int id = n == 1 ? ids[0] : -1;
    free(ids);
    return id;
}

/* the single-token forms among texts, each once */
static int forms(const Tokenizer *tk, const char *const *texts, int n, int *out, int have) {
    for (int i = 0; i < n; i++) {
        const int id = one_token(tk, texts[i]);
        int seen = id < 0;
        for (int k = 0; k < have && !seen; k++) seen = out[k] == id;
        if (!seen) out[have++] = id;
    }
    return have;
}

/* each token's byte offset in the text the ids encode ([n + 1]); 0 when their pieces do not spell
 * text back (the pointer maps tokens to characters through them) */
static int *token_offsets(const Tokenizer *tk, const int *ids, int n, const char *text, int len) {
    int *o = (int *)malloc(sizeof(int) * (size_t)(n + 1));
    o[0] = 0;
    for (int t = 0; t < n; t++) {
        int l;
        const char *p = tok_piece(tk, ids[t], &l);
        if (o[t] + l > len || memcmp(text + o[t], p, (size_t)l)) { free(o); return NULL; }
        o[t + 1] = o[t] + l;
    }
    if (o[n] != len) { free(o); return NULL; }
    return o;
}

/* the special tokens of the vocabulary longer than one byte, longest first */
static struct { const Tokenizer *tk; int n; const char **s; int *len; } specials;

static void load_specials(const Tokenizer *tk) {
    if (specials.tk == tk) return;
    free(specials.s);
    free(specials.len);
    const int nv = tok_n_vocab(tk);
    specials.s = (const char **)malloc(sizeof(char *) * (size_t)nv);
    specials.len = (int *)malloc(sizeof(int) * (size_t)nv);
    specials.n = 0;
    for (int id = 0; id < nv; id++) {
        int l;
        const char *p = tok_piece(tk, id, &l);
        if (!tok_is_control(tk, id) || l < 2) continue;
        int k = specials.n++;
        while (k > 0 && specials.len[k - 1] < l) { specials.s[k] = specials.s[k - 1]; specials.len[k] = specials.len[k - 1]; k--; }
        specials.s[k] = p;
        specials.len[k] = l;
    }
    specials.tk = tk;
}

/* text as the caller's text: a zero-width space after the first character of every special token
 * in it, again until none is left (a match can overlap the one broken before it). With map, also
 * each byte boundary of the result as the boundary of s it stands for ([o->n - start + 1]). */
static void add_plain_map(Buf *o, const char *s, int n, int **map) {
    Buf a = { 0 };
    buf_add(&a, s, n);
    int *ma = NULL;
    if (map) {
        ma = (int *)malloc(sizeof(int) * (size_t)(n + 1));
        for (int i = 0; i <= n; i++) ma[i] = i;
    }
    for (int changed = 1; changed;) {
        changed = 0;
        Buf b = { 0 };
        int *mb = map ? (int *)malloc(sizeof(int) * (size_t)(a.n * 4 / 3 + 8)) : NULL, mcap = a.n * 4 / 3 + 8;
#define PUT(src, len, from)                                                                                   \
        do {                                                                                                  \
            if (mb && b.n + (len) + 1 > mcap) { mcap = (b.n + (len) + 1) * 2; mb = (int *)realloc(mb, sizeof(int) * (size_t)mcap); } \
            for (int q_ = 0; mb && q_ < (len); q_++) mb[b.n + q_] = (from) < 0 ? ma[-(from) - 1] : ma[(from) + q_]; \
            buf_add(&b, (src), (len));                                                                        \
        } while (0)
        for (int i = 0; i < a.n;) {
            int k = 0;
            while (k < specials.n && !(specials.len[k] <= a.n - i && !memcmp(a.s + i, specials.s[k], (size_t)specials.len[k])))
                k++;
            if (k == specials.n) { PUT(a.s + i, 1, i); i++; continue; }
            const unsigned char c0 = (unsigned char)a.s[i];
            const int first = c0 < 0x80 ? 1 : c0 < 0xE0 ? 2 : c0 < 0xF0 ? 3 : 4;
            PUT(a.s + i, first, i);
            PUT("\xE2\x80\x8B", 3, -(i + first) - 1);   /* the break reads as the boundary after the first character */
            PUT(a.s + i + first, specials.len[k] - first, i + first);
            i += specials.len[k];
            changed = 1;
        }
#undef PUT
        if (mb) { mb[b.n] = ma[a.n]; free(ma); ma = mb; }
        buf_free(&a);
        a = b;
    }
    if (a.n) buf_add(o, a.s, a.n);
    buf_free(&a);
    if (map) *map = ma;
}

static void add_plain(Buf *o, const char *s, int n) { add_plain_map(o, s, n, NULL); }

/* a value as the prompt writes it: a string as it is, anything else as JSON */
static void add_value(Buf *o, const Json *j) {
    if (j->t == J_STR) { buf_add(o, j->s, j->len); return; }
    Buf b = { 0 };
    json_write(&b, j);
    buf_add(o, b.s, b.n);
    buf_free(&b);
}

/* a question's instructions as its text writes them: their place (SPOKEN) when they are spoken */
static void add_said(Buf *o, const Question *q, const Json *said) {
    if (q->voice) buf_add(o, SPOKEN, -1);
    else add_value(o, said);
}

/* str.isspace over the UTF-8 character at s[i] (its length in *len) */
static int space_at(const char *s, int i, int n, int *len) {
    const unsigned char *p = (const unsigned char *)s + i;
    unsigned c = p[0];
    int l = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    if (i + l > n) l = n - i;
    if (l == 2) c = (c & 0x1F) << 6 | (p[1] & 0x3F);
    else if (l == 3) c = (c & 0x0F) << 12 | (p[1] & 0x3F) << 6 | (p[2] & 0x3F);
    else if (l == 4) c = (c & 0x07) << 18 | (p[1] & 0x3F) << 12 | (p[2] & 0x3F) << 6 | (p[3] & 0x3F);
    *len = l;
    return (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static int blank(const char *s, int a, int b) {   /* s[a, b) is white space only (or empty) */
    for (int i = a, l; i < b; i += l) if (!space_at(s, i, b, &l)) return 0;
    return 1;
}

static int chars(const char *s, int n) {   /* the characters of s[0, n) */
    int c = 0;
    for (int i = 0; i < n; i++) c += ((unsigned char)s[i] & 0xC0) != 0x80;
    return c;
}

static void put_num(Buf *o, double v) {   /* a float as Python writes it */
    char s[40];
    value_repr(v, s, sizeof(s));
    buf_add(o, s, -1);
}

/* ------------------------------------------------------------------ calibration (calibration.py) */

#define N_CALIB ((int)(sizeof(CALIB_TABLES) / sizeof(CALIB_TABLES[0])))

/* the model's tables: <arch>.decision.calibration.<name> of its GGUF, (raw, calibrated) pairs as F32
 * (d1-Omni-2B), else d1-2B's (decide_calib.h) */
static struct { const Model *m; CalibTable t[N_CALIB]; double (*own[N_CALIB])[2]; } calib;

static void load_calib(const Model *m) {
    if (calib.m == m) return;
    for (int t = 0; t < N_CALIB; t++) {
        free(calib.own[t]);
        calib.own[t] = NULL;
        calib.t[t] = CALIB_TABLES[t];
        char key[96];
        snprintf(key, sizeof(key), "%s.decision.calibration.%s", m->arch, CALIB_TABLES[t].name);
        const GGUFKV *kv = gguf_find(&m->gguf, key);
        if (!kv || kv->type != GGUF_T_ARRAY || kv->arr_type != GGUF_T_F32 || kv->arr_len < 2 || kv->arr_len % 2) continue;
        const int n = (int)(kv->arr_len / 2);
        calib.own[t] = (double (*)[2])malloc(sizeof(double[2]) * (size_t)n);
        for (int i = 0; i < 2 * n; i++) {
            float f;
            memcpy(&f, kv->val + 4 * (size_t)i, 4);
            calib.own[t][i / 2][i % 2] = f;
        }
        calib.t[t].n = n;
        calib.t[t].knots = (const double (*)[2])calib.own[t];
    }
    calib.m = m;
}

static double through(const char *name, double v) {
    for (int t = 0; t < N_CALIB; t++) {
        if (strcmp(calib.t[t].name, name)) continue;
        const double (*k)[2] = calib.t[t].knots;
        const int n = calib.t[t].n;
        int i = 0;
        while (i < n && k[i][0] < v) i++;   /* bisect_left */
        if (i == 0) return k[0][1];
        if (i == n) return k[n - 1][1];
        return k[i - 1][1] + (v - k[i - 1][0]) * (k[i][1] - k[i - 1][1]) / (k[i][0] - k[i - 1][0]);
    }
    return v;
}

/* the level whose observed share is share: the table read backwards (Calibration.level) */
static double level(const char *name, double share) {
    for (int t = 0; t < N_CALIB; t++) {
        if (strcmp(calib.t[t].name, name)) continue;
        const double (*k)[2] = calib.t[t].knots;
        const int n = calib.t[t].n;
        int i = 0;
        while (i < n && k[i][1] < share) i++;
        if (i == 0) return k[0][0];
        if (i == n) return k[n - 1][0];
        return k[i - 1][0] + (share - k[i - 1][1]) * (k[i][0] - k[i - 1][0]) / (k[i][1] - k[i - 1][1]);
    }
    return share;
}

/* ------------------------------------------------------------------ option codes (prompt.py aliases) */

/* the i-th entry of the fallback pool: A..Z, 00..99, a..z, #0..#199, AA..ZZ */
static int pool_code(int i, char *s) {
    if (i < 26) return sprintf(s, "%c", 'A' + i);
    if ((i -= 26) < 100) return sprintf(s, "%02d", i);
    if ((i -= 100) < 26) return sprintf(s, "%c", 'a' + i);
    if ((i -= 26) < 200) return sprintf(s, "#%d", i);
    if ((i -= 200) < 676) return sprintf(s, "%c%c", 'A' + i / 26, 'A' + i % 26);
    return 0;
}

/* the options' codes and readout: the labels' own letters when every label (cr's keys) is one,
 * else positional (A..Z, then AA, AB.. past 26: d1_codes 2); each code and " code" as forms */
static int choice_codes(const Tokenizer *tk, Question *q, const Json *cr, char *err, int errlen) {
    int letters = cr != NULL, i = 0;
    for (const Json *c = cr ? cr->child : NULL; c; c = c->next) {
        const char *k = c->key;
        while (*k == ' ' || *k == '\t' || *k == '\n') k++;
        int l = (int)strlen(k);
        while (l > 0 && (k[l - 1] == ' ' || k[l - 1] == '\t' || k[l - 1] == '\n')) l--;
        if (!(l == 1 && ((k[0] >= 'A' && k[0] <= 'Z') || (k[0] >= 'a' && k[0] <= 'z')))) letters = 0;
    }
    int *used = (int *)malloc(sizeof(int) * (size_t)q->n_opt);
    const Json *c = cr ? cr->child : NULL;
    for (i = 0; i < q->n_opt; i++, c = c ? c->next : NULL) {
        char want[8];
        if (letters) {
            const char *k = c->key;
            while (*k == ' ' || *k == '\t' || *k == '\n') k++;
            snprintf(want, sizeof(want), "%c", k[0]);
        } else if (q->n_opt <= 26 || i < 26) snprintf(want, sizeof(want), "%c", 'A' + i);
        else snprintf(want, sizeof(want), "%c%c", 'A' + (i - 26) / 26, 'A' + (i - 26) % 26);
        int id = one_token(tk, want), k;
        for (k = 0; k < i && id >= 0; k++) if (used[k] == id) id = -1;
        if (id < 0)
            for (int pi = 0; pool_code(pi, want); pi++) {
                id = one_token(tk, want);
                for (k = 0; k < i && id >= 0; k++) if (used[k] == id) id = -1;
                if (id >= 0) break;
            }
        if (id < 0) { snprintf(err, errlen, "no single-token code left for %d options", q->n_opt); free(used); return 0; }
        used[i] = id;
        snprintf(q->code[i], sizeof(q->code[i]), "%s", want);
        q->ids[i * 4] = id;
        char spaced[10];
        snprintf(spaced, sizeof(spaced), " %s", want);
        const char *sp = spaced;
        q->nid[i] = forms(tk, &sp, 1, q->ids + i * 4, 1);
    }
    free(used);
    return 1;
}

/* the yes / no forms */
static int yes_no(const Tokenizer *tk, int *ids, int *nid) {
    static const char *const yes[3] = { "yes", "Yes", "YES" }, *const no[3] = { "no", "No", "NO" };
    nid[0] = forms(tk, yes, 3, ids, 0);
    nid[1] = forms(tk, no, 3, ids + 4, 0);
    return nid[0] && nid[1];
}

/* a box edge's readout: each thousandth 0..999 as the tokenizer writes it, plain and after a space */
static struct { const Tokenizer *tk; int ids[EDGE_VALUES * 4], nid[EDGE_VALUES]; } edge;

static int edge_ids(const Tokenizer *tk) {
    if (edge.tk == tk) return 1;
    for (int i = 0; i < EDGE_VALUES; i++) {
        char d[8], sp[9];
        snprintf(d, sizeof(d), "%d", i);
        snprintf(sp, sizeof(sp), " %d", i);
        const char *f[2] = { d, sp };
        edge.nid[i] = forms(tk, f, 2, edge.ids + 4 * i, 0);
        if (!edge.nid[i] || one_token(tk, d) < 0) return 0;
    }
    edge.tk = tk;
    return 1;
}

/* ------------------------------------------------------------------ questions */

static int is_number(const Json *j) { return j && j->t == J_NUM; }

/* the answer markers after the assistant header: "name:" each on its line, read at their colon
 * tokens (prompt.py marked_suffix) */
static int marked(const Tokenizer *tk, Question *q, Buf *s, const char *const *names, int n, const char *after, char *err,
                  int errlen) {
    int ends[256];
    if (n > 256) { snprintf(err, errlen, "at most 256 answer slots a question"); return 0; }
    for (int i = 0; i < n; i++) {
        if (i) buf_add(s, "\n", 1);
        add_plain(s, names[i], (int)strlen(names[i]));
        buf_add(s, ":", 1);
        ends[i] = s->n;
    }
    if (after) {   /* white space the last colon takes where the tokenizer writes the two as one token */
        Buf t = { 0 };
        buf_add(&t, s->s, s->n);
        buf_add(&t, after, -1);
        int na, *ia = enc(tk, t.s, t.n, &na), l = 0;
        const char *p = na ? tok_piece(tk, ia[na - 1], &l) : "";
        while (l > 0 && (p[l - 1] == ' ' || p[l - 1] == '\n' || p[l - 1] == '\t' || p[l - 1] == '\r')) l--;
        if (l > 0 && p[l - 1] == ':') buf_add(s, after, -1);
        free(ia);
        buf_free(&t);
    }
    int nt, *ids = enc(tk, s->s, s->n, &nt);
    int *o = token_offsets(tk, ids, nt, s->s, s->n);
    free(ids);
    if (!o) { snprintf(err, errlen, "the question's tokens do not spell its text"); return 0; }
    for (int i = 0; i < n; i++) {
        int t = 0;
        while (t < nt && !(o[t] <= ends[i] - 1 && ends[i] - 1 < o[t + 1])) t++;
        if (t == nt || !blank(s->s, ends[i], o[t + 1])) {
            free(o);
            snprintf(err, errlen, "a slot marker must end its token with its colon");
            return 0;
        }
        q->off[i] = t - nt + 1;
    }
    free(o);
    q->n_slot = n;
    return 1;
}

static int read_question(const Tokenizer *tk, Question *q, char *err, int errlen) {
    const char *type = json_str(json_get(q->q, "type"), "");
    const Json *said = json_get(q->q, "instructions"), *cr = json_get(q->q, "criteria"), *range = json_get(q->q, "range");
    const Json *unit = json_get(q->q, "unit");
    if (q->q->t != J_OBJ) { snprintf(err, errlen, "a question is an object such as {\"type\": \"noul\", \"instructions\": \"Is it urgent?\"}"); return 0; }
    if (!strcmp(type, "noul")) q->kind = Q_NOUL;
    else if (!strcmp(type, "choice")) q->kind = json_bool(json_get(q->q, "multiple"), 0) ? Q_MULTI : Q_CHOICE;
    else if (!strcmp(type, "score")) q->kind = Q_SCORE;
    else if (!strcmp(type, "text") || !strcmp(type, "date")) q->kind = Q_READ;
    else if (!strcmp(type, "number")) q->kind = range ? Q_EST : Q_READ;
    else if (!strcmp(type, "box")) q->kind = Q_BOX;
    else if (!strcmp(type, "boxes")) q->kind = Q_BOXES;
    else { snprintf(err, errlen, "\"type\" is one of noul, choice, score, text, number, date, box, boxes"); return 0; }
    if (!said || said->t == J_NULL || (said->t == J_STR && (int)strspn(said->s, " \t\r\n") == said->len)) {
        snprintf(err, errlen, "\"instructions\" is the question as text");
        return 0;
    }
    if (said->t == J_OBJ) {   /* a media item (prompt.py is_media): spoken instructions */
        const char *k = json_str(json_get(said, "type"), "");
        if (!strcmp(k, "audio") || !strcmp(k, "input_audio")) q->voice = said;
        else if (!strcmp(k, "image") || !strcmp(k, "video")) {
            snprintf(err, errlen, "spoken instructions are a clip: {\"type\": \"input_audio\", \"input_audio\": {\"data\": \"...\", \"format\": \"wav\"}}");
            return 0;
        }
    }
    if ((q->kind == Q_CHOICE || q->kind == Q_MULTI) && !(cr && cr->t == J_OBJ && cr->n > 0)) {
        snprintf(err, errlen, "a choice's \"criteria\" names the options: {\"billing\": \"Charges and refunds\", \"shipping\": \"Delivery\"}%s",
                 cr && cr->t == J_ARR ? "; a list of levels is a score" : "");
        return 0;
    }
    if (q->kind == Q_SCORE) {
        int ok = cr && cr->t == J_ARR && cr->n >= 2 && cr->n <= 10;
        for (const Json *c = ok ? cr->child : NULL; c; c = c->next) ok = ok && c->t == J_STR;
        if (!ok) { snprintf(err, errlen, "a score's \"criteria\" lists 2 to 10 levels, lowest first: [\"Can wait\", \"Today\", \"Now\"]"); return 0; }
    }
    if (q->kind == Q_NOUL && cr && cr->t != J_NULL && cr->t != J_OBJ) {
        snprintf(err, errlen, "a noul's \"criteria\", when given, is {\"true\": \"what yes means\", \"false\": \"what no means\"}");
        return 0;
    }
    if (json_bool(json_get(q->q, "multiple"), 0) && strcmp(type, "choice")) {
        snprintf(err, errlen, "\"multiple\" belongs to a choice: {\"type\": \"choice\", \"multiple\": true, \"criteria\": {...}}");
        return 0;
    }
    const Json *mx = json_get(q->q, "max");
    if (mx && !(q->kind == Q_BOXES && mx->t == J_NUM && mx->num == floor(mx->num) && mx->num >= 1 && mx->num <= INSTANCES &&
                !strpbrk(mx->s, ".eE"))) {
        snprintf(err, errlen, "\"max\" belongs to boxes, a whole number from 1 to 16: {\"type\": \"boxes\", \"instructions\": \"Every cup.\", \"max\": 4}");
        return 0;
    }
    const Json *step = json_get(q->q, "step");
    if (step && !range) { snprintf(err, errlen, "\"step\" needs a \"range\": {\"type\": \"number\", \"range\": [0, 10], \"step\": 1}"); return 0; }
    if (range && !(q->kind == Q_EST && range->t == J_ARR && range->n == 2 && is_number(range->child) && is_number(range->child->next))) {
        snprintf(err, errlen, "an estimate is {\"type\": \"number\", \"range\": [low, high]}, with an optional \"step\"");
        return 0;
    }
    q->n_slot = 1;   /* one slot at the last token, the default */
    q->off[0] = 0;
    if (q->kind == Q_BOX || q->kind == Q_BOXES) {
        q->blocks = q->kind == Q_BOX ? 1 : mx ? (int)mx->num : INSTANCES;
        q->ids = (int *)calloc(8, sizeof(int));
        q->nid = (int *)calloc(2, sizeof(int));
        q->bp = (double *)calloc((size_t)q->blocks, sizeof(double));
        q->be = (double *)calloc((size_t)q->blocks * 4 * EDGE_VALUES, sizeof(double));
        if (!yes_no(tk, q->ids, q->nid)) { snprintf(err, errlen, "the tokenizer has no single-token yes / no"); return 0; }
        if (!edge_ids(tk)) { snprintf(err, errlen, "the tokenizer does not write the numbers 0 to 999 in one token"); return 0; }
        static const char *const legend = "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from "
                                          "its top edge, left and right from its left edge.";
        Buf b = { 0 };
        add_said(&b, q, said);
        if (q->kind == Q_BOX)
            buf_printf(&b, "\n\nPresence is yes or no. %s Reply with yes or no at present, then one number at top, bottom, left and right.", legend);
        else
            buf_printf(&b, "\n\nEvery one of them, %d at most, in reading order (left edge, then top). Present k is yes when there are at "
                           "least k. %s Reply with yes or no at each present, then its top, bottom, left and right.", INSTANCES, legend);
        Buf s = { 0 };
        add_plain(&s, b.s, b.n);
        buf_free(&b);
        buf_add(&s, LEAD, -1);
        static const char *const edges[5] = { "present", "top", "bottom", "left", "right" };
        char (*nm)[24] = (char (*)[24])malloc(24 * 5 * (size_t)q->blocks);
        const char **names = (const char **)malloc(sizeof(char *) * 5 * (size_t)q->blocks);
        for (int k = 0; k < q->blocks; k++)
            for (int e = 0; e < 5; e++) {
                if (q->kind == Q_BOX) snprintf(nm[5 * k + e], 24, "%s", edges[e]);
                else snprintf(nm[5 * k + e], 24, "%s %d", edges[e], k + 1);
                names[5 * k + e] = nm[5 * k + e];
            }
        /* the last block ends on the newline a next block would follow (prompt 1: when max reads fewer than 16) */
        const int ok = marked(tk, q, &s, names, 5 * q->blocks, q->kind == Q_BOXES && q->blocks < INSTANCES ? "\n" : NULL, err, errlen);
        free(nm);
        free(names);
        if (!ok) { buf_free(&s); return 0; }
        q->suffix = s.s;
        return 1;
    }

    Buf b = { 0 };   /* the question's text */
    add_said(&b, q, said);
    if (q->kind == Q_READ) {
        q->rtype = type;
        q->cap = !strcmp(type, "text") ? 512 : 32;
        buf_add(&b, "\n\nRead the ", -1);
        buf_add(&b, type, -1);
        if (!strcmp(type, "number") && unit && unit->t != J_NULL && !(unit->t == J_STR && !unit->len) && unit->t != J_FALSE) {
            buf_add(&b, " (unit: ", -1);
            add_value(&b, unit);
            buf_add(&b, ")", 1);
        }
        buf_add(&b, " from the state, or nothing if it is absent.", -1);
        Buf s = { 0 };
        add_plain(&s, b.s, b.n);
        buf_free(&b);
        buf_add(&s, LEAD, -1);
        static const char *const names[2] = { "start", "end" };
        if (!marked(tk, q, &s, names, 2, NULL, err, errlen)) { buf_free(&s); return 0; }
        q->suffix = s.s;
        return 1;
    }
    if (q->kind == Q_MULTI) {
        q->n_opt = cr->n;
        q->ids = (int *)calloc(8, sizeof(int));
        q->nid = (int *)calloc(2, sizeof(int));
        q->p = (double *)calloc((size_t)q->n_opt, sizeof(double));
        if (!yes_no(tk, q->ids, q->nid)) { buf_free(&b); snprintf(err, errlen, "the tokenizer has no single-token yes / no"); return 0; }
        const char **names = (const char **)malloc(sizeof(char *) * (size_t)cr->n);
        Buf nb[256];
        if (cr->n > 256) { free(names); buf_free(&b); snprintf(err, errlen, "a multiple choice has at most 256 options"); return 0; }
        buf_add(&b, "\n\nOptions:\n", -1);
        int i = 0;
        for (const Json *c = cr->child; c; c = c->next, i++) {
            nb[i] = (Buf){ 0 };
            buf_json_str(&nb[i], c->key, -1);
            buf_add(&nb[i], "", 0);
            names[i] = nb[i].s;
            if (i) buf_add(&b, "\n", 1);
            buf_add(&b, nb[i].s, nb[i].n);
            buf_add(&b, ": ", 2);
            if (c->t == J_NULL || c->t == J_FALSE || (c->t == J_STR && !c->len) || (c->t == J_NUM && c->num == 0) ||
                ((c->t == J_ARR || c->t == J_OBJ) && !c->n))
                buf_add(&b, c->key, -1);   /* no description: the name */
            else add_value(&b, c);
        }
        buf_add(&b, "\n\nReply with yes or no for each option.", -1);
        Buf s = { 0 };
        add_plain(&s, b.s, b.n);
        buf_free(&b);
        buf_add(&s, LEAD, -1);
        const int ok = marked(tk, q, &s, names, cr->n, NULL, err, errlen);
        for (int k = 0; k < cr->n; k++) buf_free(&nb[k]);
        free(names);
        if (!ok) { buf_free(&s); return 0; }
        q->suffix = s.s;
        return 1;
    }
    if (q->kind == Q_EST) {
        q->low = range->child->num;
        q->high = range->child->next->num;
        q->high_int = !strpbrk(range->child->next->s, ".eE");
        const double st = step && step->t != J_NULL ? json_num(step, 0) : 0;
        int ok = q->low < q->high && (!step || step->t == J_NULL || (is_number(step) && st > 0));
        if (ok && st > 0) {
            const double k = (q->high - q->low) / st;
            ok = fabs(k - nearbyint(k)) <= 1e-9 * fmax(fabs(k), fabs(nearbyint(k)));
        }
        if (!ok) {
            buf_free(&b);
            snprintf(err, errlen, "an estimate's range runs low to high and its step, above 0, divides it");
            return 0;
        }
        q->size = st > 0 ? (int)fmin(128, nearbyint((q->high - q->low) / st) + 1) : 128;
        q->step = (q->high - q->low) / (q->size - 1);
        q->n_opt = q->size;
        q->ids = (int *)calloc((size_t)q->n_opt * 4, sizeof(int));
        q->nid = (int *)calloc((size_t)q->n_opt, sizeof(int));
        q->code = (char (*)[8])calloc((size_t)q->n_opt, 8);
        q->p = (double *)calloc((size_t)q->n_opt, sizeof(double));
        /* the tokenizer's own numbers when every value is an integer of one token (d1_numbers) */
        q->numbers = 1;
        for (int i = 0; i < q->size && q->numbers; i++) {
            const double v = i < q->size - 1 ? q->low + i * q->step : q->high, r = nearbyint(v) + 0.0;
            char d[32];
            snprintf(d, sizeof(d), "%.0f", r);
            const char *dp[2] = { d, NULL };
            char sp[34];
            snprintf(sp, sizeof(sp), " %s", d);
            dp[1] = sp;
            q->numbers = fabs(r - v) <= 1e-6 && one_token(tk, d) >= 0;
            if (q->numbers) q->nid[i] = forms(tk, dp, 2, q->ids + i * 4, 0);
        }
        char lo[40], hi[40], stp[40];
        snprintf(lo, sizeof(lo), "%g", q->low);
        snprintf(hi, sizeof(hi), "%g", q->high);
        snprintf(stp, sizeof(stp), "%g", q->step);
        Buf u = { 0 };
        if (unit && unit->t != J_NULL) { buf_add(&u, " ", 1); add_value(&u, unit); }
        if (q->numbers)
            buf_printf(&b, "\n\nEstimate from %s to %s%.*s, in steps of %s. Reply with the number only.", lo, hi, u.n, u.s ? u.s : "", stp);
        else {
            memset(q->nid, 0, sizeof(int) * (size_t)q->n_opt);
            if (q->size <= 10)   /* the digits of a score */
                for (int i = 0; i < q->size; i++) {
                    char d[12];
                    snprintf(d, sizeof(d), "%d", i);
                    snprintf(q->code[i], 8, "%.7s", d);
                    const char *dp = d;
                    q->nid[i] = forms(tk, &dp, 1, q->ids + i * 4, 0);
                }
            else if (!choice_codes(tk, q, NULL, err, errlen)) { buf_free(&u); buf_free(&b); return 0; }
            buf_printf(&b, "\n\nEstimate from %s to %s%.*s on %d equally spaced values, step %s: %s is %s, %s is %s. Reply with the code only.",
                       lo, hi, u.n, u.s ? u.s : "", q->size, stp, q->code[0], lo, q->code[q->size - 1], hi);
        }
        buf_free(&u);
        for (int i = 0; i < q->size; i++)
            if (!q->nid[i]) { buf_free(&b); snprintf(err, errlen, "the tokenizer has no single-token code for every value"); return 0; }
        Buf s = { 0 };
        add_plain(&s, b.s, b.n);
        buf_free(&b);
        buf_add(&s, LEAD, -1);
        q->suffix = s.s;
        return 1;
    }

    q->n_opt = q->kind == Q_NOUL ? 2 : cr->n;
    q->ids = (int *)calloc((size_t)q->n_opt * 4, sizeof(int));
    q->nid = (int *)calloc((size_t)q->n_opt, sizeof(int));
    q->code = (char (*)[8])calloc((size_t)q->n_opt, 8);
    q->p = (double *)calloc((size_t)q->n_opt, sizeof(double));

    /* the readout */
    if (q->kind == Q_NOUL) {
        if (!yes_no(tk, q->ids, q->nid)) { buf_free(&b); snprintf(err, errlen, "the tokenizer has no single-token yes / no"); return 0; }
    } else if (q->kind == Q_SCORE) {
        for (int i = 0; i < q->n_opt; i++) {
            char d[12];
            snprintf(d, sizeof(d), "%d", i);
            const char *dp = d;
            q->nid[i] = forms(tk, &dp, 1, q->ids + i * 4, 0);
            if (!q->nid[i]) { buf_free(&b); snprintf(err, errlen, "the tokenizer has no single-token digits"); return 0; }
        }
    } else if (!choice_codes(tk, q, cr, err, errlen)) { buf_free(&b); return 0; }

    if (q->kind == Q_CHOICE) {
        buf_add(&b, "\n\nOptions:\n", -1);
        int i = 0;
        for (const Json *c = cr->child; c; c = c->next, i++) {
            if (i) buf_add(&b, "\n", 1);
            buf_printf(&b, "%s ", q->code[i]);
            if (c->t == J_NULL || c->t == J_FALSE || (c->t == J_STR && !c->len))   /* no description: the name */
                for (const char *k = c->key; *k; k++) buf_add(&b, *k == '_' ? " " : k, 1);
            else add_value(&b, c);
        }
        buf_add(&b, "\n\nReply with the option code only.", -1);
    } else if (q->kind == Q_NOUL) {
        if (cr && cr->t == J_OBJ && cr->n) {
            const Json *t = json_get(cr, "true"), *f = json_get(cr, "false");
            buf_add(&b, "\nYes: ", -1);
            if (t && t->t != J_NULL) add_value(&b, t); else buf_add(&b, "None", 4);
            buf_add(&b, "\nNo: ", -1);
            if (f && f->t != J_NULL) add_value(&b, f); else buf_add(&b, "None", 4);
        }
        buf_add(&b, "\n\nReply with yes or no only.", -1);
    } else {
        buf_add(&b, "\n\n", 2);
        int i = 0;
        for (const Json *c = cr->child; c; c = c->next, i++) {
            if (i) buf_add(&b, "\n", 1);
            buf_printf(&b, "%d ", i);
            buf_add(&b, c->s, c->len);
        }
        buf_printf(&b, "\n\nReply with a single digit 0-%d only.", q->n_opt - 1);
    }
    Buf s = { 0 };
    add_plain(&s, b.s, b.n);
    buf_free(&b);
    buf_add(&s, LEAD, -1);
    q->suffix = s.s;
    return 1;
}

static void free_question(Question *q) {
    free(q->bp);
    free(q->be);
    free(q->ids);
    free(q->nid);
    free(q->code);
    free(q->suffix);
    free(q->p);
    free(q->vemb);
}

/* option probabilities from the logits at an answer slot: each option's best form, over temp */
static void readout(const int *ids, const int *nid, int n_opt, const float *lg, float temp, double *p) {
    double mx = -1e300;
    for (int o = 0; o < n_opt; o++) {
        double best = -1e300;
        for (int k = 0; k < nid[o]; k++) if (lg[ids[o * 4 + k]] > best) best = lg[ids[o * 4 + k]];
        p[o] = best / temp;
        if (p[o] > mx) mx = p[o];
    }
    double sum = 0;
    for (int o = 0; o < n_opt; o++) sum += p[o] = exp(p[o] - mx);
    for (int o = 0; o < n_opt; o++) p[o] /= sum;
}

/* ------------------------------------------------------------------ the state's positions (pointer.py) */

typedef struct { int a, b; char *path; } Str;   /* a JSON string value's bytes in the state text, and its path */

typedef struct {
    const char *text; int len;    /* the state as rendered (state_text), the caller's characters */
    int width;                    /* the positions a read scores: 0 (nothing) to the last state token */
    int *left, *right;            /* [width] each position's bytes in text, left < 0 when it is none */
    Str *str; int n_str;          /* a JSON state's string values */
} Positions;

static void positions_free(Positions *ps) {
    free(ps->left);
    free(ps->right);
    for (int i = 0; i < ps->n_str; i++) free(ps->str[i].path);
    free(ps->str);
}

/* the end of the JSON string starting at t[i] (its opening quote), past the closing one */
static int str_end(const char *t, int n, int i) {
    for (i++; i < n; i++) {
        if (t[i] == '\\') i++;
        else if (t[i] == '"') return i + 1;
    }
    return n;
}

/* json_spans.string_paths: the string values of a rendered JSON text, without their quotes */
static int string_paths(const char *t, int n, int at, const char *path, Positions *ps) {
    while (at < n && (t[at] == ' ' || t[at] == '\n' || t[at] == '\t' || t[at] == '\r')) at++;
    if (at >= n) return n;
    if (t[at] == '{' || t[at] == '[') {
        const char close = t[at] == '{' ? '}' : ']';
        int index = 0;
        at++;
        for (;;) {
            while (at < n && (t[at] == ' ' || t[at] == '\n' || t[at] == '\t' || t[at] == '\r' || t[at] == ',')) at++;
            if (at >= n || t[at] == close) return at + 1;
            Buf p = { 0 };
            buf_add(&p, path, -1);
            buf_add(&p, "/", 1);
            if (close == '}') {
                const int e = str_end(t, n, at);
                char err[64];
                Json *k = json_parse(t + at, e - at, err, sizeof(err));
                for (int i = 0; k && i < k->len; i++)
                    buf_add(&p, k->s[i] == '~' ? "~0" : k->s[i] == '/' ? "~1" : k->s + i, k->s[i] == '~' || k->s[i] == '/' ? 2 : 1);
                json_free(k);
                at = e;
                while (at < n && t[at] != ':') at++;
                at++;
            } else buf_printf(&p, "%d", index++);
            buf_add(&p, "", 0);
            at = string_paths(t, n, at, p.s, ps);
            buf_free(&p);
        }
    }
    if (t[at] == '"') {
        const int e = str_end(t, n, at);
        if (ps->n_str % 64 == 0) ps->str = (Str *)realloc(ps->str, sizeof(Str) * (size_t)(ps->n_str + 64));
        const size_t pl = strlen(path) + 1;
        char *copy = (char *)malloc(pl);
        memcpy(copy, path, pl);
        ps->str[ps->n_str++] = (Str){ at + 1, e - 1, copy };
        return e;
    }
    while (at < n && t[at] != ',' && t[at] != '}' && t[at] != ']' && t[at] != '\n') at++;
    return at;
}

/* state_positions: each token of the first sequence (ids of full, n tokens) that stands for the
 * state's characters. start: the escaped state's byte offset in full; esc_n its length (with the
 * blank line after it), map its boundaries in the caller's text. 0 when the tokens do not spell full. */
static int state_positions(const Tokenizer *tk, const int *ids, int n, const char *full, int full_n, int start,
                           const int *map, int esc_n, Positions *ps) {
    int *o = token_offsets(tk, ids, n, full, full_n);
    if (!o) return 0;
    int stop_e = 0;   /* bisect_right(boundaries, len(text)) - 1 */
    for (int e = 0; e <= esc_n; e++) if (map[e] <= ps->len) stop_e = e;
    const int stop = start + stop_e;
    ps->left = (int *)malloc(sizeof(int) * (size_t)n);
    ps->right = (int *)malloc(sizeof(int) * (size_t)n);
    int last = 0;
    for (int t = 0; t < n; t++) {
        int a = o[t], b = o[t + 1];   /* as characters: a token holding part of one holds all of it */
        while (a > 0 && ((unsigned char)full[a] & 0xC0) == 0x80) a--;
        while (b < full_n && ((unsigned char)full[b] & 0xC0) == 0x80) b++;
        ps->left[t] = ps->right[t] = -1;
        const int lo = a > start ? a : start, hi = b < stop ? b : stop;
        if (t == 0 || lo >= hi || !blank(full, a, lo) || !blank(full, hi, b)) continue;
        const int l = map[lo - start], r = map[hi - start];
        if (l < r && r <= ps->len && !blank(ps->text, l, r)) {
            ps->left[t] = l;
            ps->right[t] = r;
            last = t;
        }
    }
    free(o);
    ps->width = last + 1;
    return 1;
}

/* a read's span: the start and end slots' hidden states against the state positions' keys (each
 * dot / sqrt(dim), position 0 standing for nothing); found when P(found) >= 0.5, then the likeliest
 * span within cap tokens (pointer.spans) */
static void pointer(const float *hs, const float *he, const float *keys, int dim, const Positions *ps, int cap,
                    double *found, int *first, int *last) {
    const int w = ps->width;
    double *ls = (double *)malloc(sizeof(double) * (size_t)w * 2), *le = ls + w;
    const double scale = 1.0 / sqrt((double)dim);
    for (int which = 0; which < 2; which++) {
        double *l = which ? le : ls, mx = -INFINITY;
        const float *q = which ? he : hs;
        for (int t = 0; t < w; t++) {
            if (t && ps->left[t] < 0) { l[t] = -INFINITY; continue; }
            double d = 0;
            const float *k = keys + (size_t)t * dim;
            for (int i = 0; i < dim; i++) d += (double)q[i] * k[i];
            l[t] = d * scale;
            if (l[t] > mx) mx = l[t];
        }
        double sum = 0;
        for (int t = 0; t < w; t++) sum += exp(l[t] - mx);
        const double lz = mx + log(sum);
        for (int t = 0; t < w; t++) l[t] -= lz;
    }
    *found = -expm1(ls[0]);
    *first = *last = 0;
    if (w > 1 && *found >= 0.5) {
        const int c = cap < w - 1 ? cap : w - 1;
        double best = -INFINITY;
        for (int i = 1; i < w; i++) {
            double wm = -INFINITY;
            int wi = i;
            for (int j = i; j < i + c && j < w; j++) if (le[j] > wm) { wm = le[j]; wi = j; }
            if (ls[i] + wm > best) { best = ls[i] + wm; *first = i; *last = wi; }
        }
        if (best == -INFINITY) *first = *last = 0;
    }
    free(ls);
}

/* ------------------------------------------------------------------ answers (api.py) */

static void write_read(Buf *o, const Question *q, const Positions *ps, const char *context, int cn) {
    const double found = through(!strcmp(q->rtype, "text") ? "found:text" : !strcmp(q->rtype, "number") ? "found:number" : "found:date",
                                 q->found);
    const int present = found >= 0.5;
    int has = present && (q->first || q->last), a = 0, b = 0;
    const char *path = NULL;
    Buf text = { 0 };
    if (has) {   /* the span in the caller's characters: trimmed, clipped to the one JSON string it is in */
        a = ps->left[q->first];
        b = ps->right[q->last];
        int l;
        while (a < b && space_at(ps->text, a, b, &l)) a += l;
        while (b > a) {
            int k = b - 1;
            while (k > a && ((unsigned char)ps->text[k] & 0xC0) == 0x80) k--;
            if (!space_at(ps->text, k, b, &l)) break;
            b = k;
        }
        int held = -1, nh = 0;
        for (int i = 0; i < ps->n_str; i++)
            if (ps->str[i].a < b && a < ps->str[i].b) { held = i; nh++; }
        if (nh == 1) {
            if (a < ps->str[held].a) a = ps->str[held].a;
            if (b > ps->str[held].b) b = ps->str[held].b;
            path = ps->str[held].path;
            Buf qs = { 0 };   /* json_text: the characters the escaped slice encodes, unless it cuts an escape */
            buf_add(&qs, "\"", 1);
            buf_add(&qs, ps->text + a, b - a);
            buf_add(&qs, "\"", 1);
            char err[64];
            Json *j = json_parse(qs.s, qs.n, err, sizeof(err));
            if (j && j->t == J_STR) buf_add(&text, j->s, j->len);
            else buf_add(&text, ps->text + a, b - a);
            json_free(j);
            buf_free(&qs);
        } else buf_add(&text, ps->text + a, b - a);
        buf_add(&text, "", 0);
    }
    buf_printf(o, "{\"type\": \"%s\", \"%s\": ", q->rtype, q->rtype);
    const Json *qunit = json_get(q->q, "unit");
    /* the unit: the question's, else the one the span writes (a percent sign, a currency) */
    const int named = qunit && !(qunit->t == J_NULL || qunit->t == J_FALSE || (qunit->t == J_STR && !qunit->len) ||
                                 (qunit->t == J_NUM && qunit->num == 0));
    char wu[64];
    const char *unit = NULL;
    if (!has) buf_add(o, "null", 4);
    else if (!strcmp(q->rtype, "text")) buf_json_str(o, text.s, text.n);
    else if (!strcmp(q->rtype, "number")) {
        char v[700];
        if (!named && value_unit(text.s, text.n, wu, sizeof(wu))) unit = wu;
        if (value_number(text.s, text.n, context, cn, qunit && qunit->t == J_STR ? qunit->s : NULL, v, sizeof(v))) buf_add(o, v, -1);
        else buf_add(o, "null", 4);
    } else {
        char v[64];
        int amb;
        if (value_date(text.s, text.n, context, cn, v, sizeof(v), &amb)) buf_json_str(o, v, -1);
        else buf_add(o, "null", 4);
    }
    if (has) buf_printf(o, ", \"span\": [%d, %d]", chars(ps->text, a), chars(ps->text, b));
    else buf_add(o, ", \"span\": null", -1);
    buf_add(o, ", \"found\": ", -1);
    put_num(o, found);
    if (strcmp(q->rtype, "text")) {
        buf_add(o, ", \"text\": ", -1);
        if (has) buf_json_str(o, text.s, text.n);
        else buf_add(o, "null", 4);
    }
    if (has && path) {
        buf_add(o, ", \"path\": ", -1);
        buf_json_str(o, path, -1);
    }
    if (!strcmp(q->rtype, "number")) {
        buf_add(o, ", \"unit\": ", -1);
        if (has && named) json_write(o, qunit);
        else if (has) { if (unit) buf_json_str(o, unit, -1); else buf_add(o, "null", 4); }
        else if (qunit) json_write(o, qunit);
        else buf_add(o, "null", 4);
    }
    buf_add(o, "}", 1);
    buf_free(&text);
}

static void write_estimate(Buf *o, const Question *q) {
    static const double quantile[3] = { 0.1, 0.5, 0.9 };
    double at[3], got[3];
    int have[3] = { 0, 0, 0 };
    for (int k = 0; k < 3; k++) at[k] = level("estimate", quantile[k]);
    double total = 0, mass = 0;
    for (int i = 0; i < q->size; i++) total += q->p[i];
    for (int i = 0; i < q->size; i++) {
        const double v = i < q->size - 1 ? q->low + i * q->step : q->high;
        mass += q->p[i] / total;
        for (int k = 0; k < 3; k++) if (!have[k] && mass >= at[k]) { got[k] = v; have[k] = i == q->size - 1 ? 2 : 1; }
    }
    for (int k = 0; k < 3; k++) if (!have[k]) { got[k] = q->high; have[k] = 2; }
    char s[3][48];
    for (int k = 0; k < 3; k++) {   /* the range's own high when the last value is read, as it was written */
        if (have[k] == 2 && q->high_int) snprintf(s[k], sizeof(s[k]), "%.0f", got[k]);
        else value_repr(got[k], s[k], sizeof(s[k]));
    }
    buf_printf(o, "{\"type\": \"number\", \"number\": %s, \"interval\": [%s, %s], \"unit\": ", s[1], s[0], s[2]);
    const Json *unit = json_get(q->q, "unit");
    if (unit) json_write(o, unit);
    else buf_add(o, "null", 4);
    buf_add(o, "}", 1);
}

/* box.py: an edge's values (THOUSANDTHS, Grid(0, 0.999, 1000)) */
static double edge_value(int i) { return i < EDGE_VALUES - 1 ? i * (0.999 / (EDGE_VALUES - 1)) : 0.999; }

static double edge_median(const double *p) {   /* Grid.read's median */
    long double total = 0, mass = 0;
    for (int i = 0; i < EDGE_VALUES; i++) total += p[i];
    for (int i = 0; i < EDGE_VALUES; i++) {
        mass += p[i] / total;
        if (mass >= 0.5) return edge_value(i);
    }
    return edge_value(EDGE_VALUES - 1);
}

typedef struct { double top, bottom, left, right; } Rect;

/* two edges of one axis, the second below or right of the first: crossed ones become one bin about their middle */
static void ordered(double a, double b, double *lo, double *hi) {
    if (a < b) { *lo = a; *hi = b; return; }
    const double half = (0.999 / (EDGE_VALUES - 1)) / 2, mid = fmin(1 - half, fmax(half, (a + b) / 2));
    *lo = mid - half;
    *hi = mid + half;
}

static Rect rectangle(const double e[4]) {
    Rect r;
    ordered(e[0], e[1], &r.top, &r.bottom);
    ordered(e[2], e[3], &r.left, &r.right);
    return r;
}

static double iou(Rect a, Rect b) {
    const double ov = fmax(0.0, fmin(a.bottom, b.bottom) - fmax(a.top, b.top)) * fmax(0.0, fmin(a.right, b.right) - fmax(a.left, b.left));
    return ov / ((a.bottom - a.top) * (a.right - a.left) + (b.bottom - b.top) * (b.right - b.left) - ov);
}

static double radical_inverse(int i, int base) {
    double v = 0, scale = 1;
    while (i) {
        const int digit = i % base;
        i /= base;
        scale /= base;
        v += digit * scale;
    }
    return v;
}

/* box.confidence: the share of 512 boxes drawn from the edges' distributions (a Halton sequence
 * through each one's CDF) that overlap box with IoU >= 0.5 */
static double confidence(const double *edges, Rect box) {
    static double cdf[4][EDGE_VALUES];
    for (int e = 0; e < 4; e++) {
        const double *p = edges + (size_t)e * EDGE_VALUES;
        long double total = 0;
        for (int i = 0; i < EDGE_VALUES; i++) total += p[i];
        double acc = 0;
        for (int i = 0; i < EDGE_VALUES; i++) cdf[e][i] = acc += (double)(p[i] / total);
    }
    static const int bases[4] = { 2, 3, 5, 7 };
    int hits = 0;
    for (int d = 1; d <= 512; d++) {
        double v[4];
        for (int e = 0; e < 4; e++) {
            const double u = radical_inverse(d, bases[e]);
            int lo = 0, hi = EDGE_VALUES;   /* bisect_left */
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (cdf[e][mid] < u) lo = mid + 1;
                else hi = mid;
            }
            v[e] = edge_value(lo < EDGE_VALUES - 1 ? lo : EDGE_VALUES - 1);
        }
        hits += iou(rectangle(v), box) >= 0.5;
    }
    return hits / 512.0;
}

static Rect medians(const double *edges) {
    double v[4];
    for (int e = 0; e < 4; e++) v[e] = edge_median(edges + (size_t)e * EDGE_VALUES);
    return rectangle(v);
}

static void put_rect(Buf *o, Rect r) {
    buf_add(o, "{\"top\": ", -1);
    put_num(o, r.top);
    buf_add(o, ", \"bottom\": ", -1);
    put_num(o, r.bottom);
    buf_add(o, ", \"left\": ", -1);
    put_num(o, r.left);
    buf_add(o, ", \"right\": ", -1);
    put_num(o, r.right);
    buf_add(o, "}", 1);
}

typedef struct { Rect box; double found, conf; } Found;

static void write_boxes(Buf *o, const Question *q) {
    if (q->kind == Q_BOX) {
        const double found = through("found:box", q->bp[0]);
        buf_add(o, "{\"type\": \"box\", \"box\": ", -1);
        if (found < 0.5) {
            buf_add(o, "null, \"found\": ", -1);
            put_num(o, found);
            buf_add(o, ", \"confidence\": 0.0}", -1);
            return;
        }
        const Rect r = medians(q->be);
        put_rect(o, r);
        buf_add(o, ", \"found\": ", -1);
        put_num(o, found);
        buf_add(o, ", \"confidence\": ", -1);
        put_num(o, through("box", confidence(q->be, r)));
        buf_add(o, "}", 1);
        return;
    }
    /* presence k is P(count >= k), calibrated and kept decreasing; the boxes are the blocks at >= 0.5 */
    double *presence = (double *)malloc(sizeof(double) * (size_t)q->blocks), below = 1.0;
    Found *f = (Found *)malloc(sizeof(Found) * (size_t)q->blocks);
    int n = 0;
    for (int k = 0; k < q->blocks; k++) presence[k] = below = fmin(below, through("found:boxes", q->bp[k]));
    for (int k = 0; k < q->blocks && presence[k] >= 0.5; k++, n++) {
        const double *e = q->be + (size_t)k * 4 * EDGE_VALUES;
        f[n].box = medians(e);
        f[n].found = presence[k];
        f[n].conf = through("boxes", confidence(e, f[n].box));
    }
    /* in reading order, left edge then top (a stable insertion sort, as Python's) */
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && (f[j].box.left < f[j - 1].box.left ||
                                  (f[j].box.left == f[j - 1].box.left && f[j].box.top < f[j - 1].box.top)); j--) {
            const Found t = f[j];
            f[j] = f[j - 1];
            f[j - 1] = t;
        }
    buf_add(o, "{\"type\": \"boxes\", \"boxes\": [", -1);
    for (int i = 0; i < n; i++) {
        buf_add(o, i ? ", {\"box\": " : "{\"box\": ", -1);
        put_rect(o, f[i].box);
        buf_add(o, ", \"found\": ", -1);
        put_num(o, f[i].found);
        buf_add(o, ", \"confidence\": ", -1);
        put_num(o, f[i].conf);
        buf_add(o, "}", 1);
    }
    buf_printf(o, "], \"count\": %d, \"at_least\": %s, \"presence\": [", n, n && n == q->blocks ? "true" : "false");
    for (int k = 0; k < q->blocks; k++) {
        if (k) buf_add(o, ", ", 2);
        put_num(o, presence[k]);
    }
    buf_add(o, "]}", 2);
    free(presence);
    free(f);
}

static void write_answer(Buf *o, const Question *q, const Positions *ps, const char *context, int cn) {
    if (q->kind == Q_READ) { write_read(o, q, ps, context, cn); return; }
    if (q->kind == Q_BOX || q->kind == Q_BOXES) { write_boxes(o, q); return; }
    if (q->kind == Q_EST) { write_estimate(o, q); return; }
    const Json *cr = json_get(q->q, "criteria");
    if (q->kind == Q_MULTI) {
        buf_add(o, "{\"type\": \"choice\", \"choices\": [", -1);
        int i = 0, n = 0;
        for (const Json *c = cr->child; c; c = c->next, i++)
            if (through("multiple", q->p[i]) >= 0.5) {
                if (n++) buf_add(o, ", ", 2);
                buf_json_str(o, c->key, -1);
            }
        buf_add(o, "], \"probabilities\": {", -1);
        i = 0;
        for (const Json *c = cr->child; c; c = c->next, i++) {
            if (i) buf_add(o, ", ", 2);
            buf_json_str(o, c->key, -1);
            buf_add(o, ": ", 2);
            put_num(o, through("multiple", q->p[i]));
        }
        buf_add(o, "}}", 2);
        return;
    }
    int best = 0;
    for (int i = 1; i < q->n_opt; i++) if (q->p[i] > q->p[best]) best = i;
    if (q->kind == Q_NOUL) {
        buf_printf(o, "{\"type\": \"noul\", \"noul\": %.10g}", q->p[0]);
        return;
    }
    if (q->kind == Q_CHOICE) {
        const Json *c = cr->child;
        for (int i = 0; i < best; i++) c = c->next;
        buf_add(o, "{\"type\": \"choice\", \"choice\": ", -1);
        buf_json_str(o, c->key, -1);
        buf_printf(o, ", \"confidence\": %.10g, \"probabilities\": {", q->p[best]);
        int i = 0;
        for (c = cr->child; c; c = c->next, i++) {
            if (i) buf_add(o, ", ", 2);
            buf_json_str(o, c->key, -1);
            buf_printf(o, ": %.10g", q->p[i]);
        }
        buf_add(o, "}}", 2);
        return;
    }
    int lvl = q->n_opt - 1;   /* the median level: the first whose cumulative probability reaches one half */
    double mass = 0;
    for (int i = 0; i < q->n_opt; i++) {
        mass += q->p[i];
        if (mass >= 0.5) { lvl = i; break; }
    }
    buf_printf(o, "{\"type\": \"score\", \"score\": %d.0, \"confidence\": %.10g, \"probabilities\": {", lvl, q->p[best]);
    for (int i = 0; i < q->n_opt; i++) buf_printf(o, "%s\"%d\": %.10g", i ? ", " : "", i, q->p[i]);
    buf_add(o, "}, \"legend\": {", -1);
    int i = 0;
    for (const Json *c = cr->child; c; c = c->next, i++) {
        buf_printf(o, "%s\"%d\": ", i ? ", " : "", i);
        buf_json_str(o, c->s, c->len);
    }
    buf_add(o, "}}", 2);
}

/* ------------------------------------------------------------------ the request */

/* base64 (standard or URL alphabet, padding and white space ignored); the caller frees */
static unsigned char *b64_decode(const char *s, int len, size_t *out_len) {
    unsigned char *o = (unsigned char *)malloc((size_t)len / 4 * 3 + 3);
    size_t n = 0;
    unsigned acc = 0;
    int bits = 0;
    for (int i = 0; i < len; i++) {
        const unsigned char ch = (unsigned char)s[i];
        const int v = ch >= 'A' && ch <= 'Z' ? ch - 'A' : ch >= 'a' && ch <= 'z' ? ch - 'a' + 26 : ch >= '0' && ch <= '9' ? ch - '0' + 52
                    : ch == '+' || ch == '-' ? 62 : ch == '/' || ch == '_' ? 63 : -1;
        if (v < 0) continue;
        acc = (acc << 6) | (unsigned)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            o[n++] = (unsigned char)(acc >> bits);
        }
    }
    *out_len = n;
    return o;
}

/* one picture of the request: a data URL, or (allow_paths) a file */
static int read_picture(const Json *j, int allow_paths, Image *im, char *err, int errlen) {
    if (!j || j->t != J_STR) { snprintf(err, errlen, "a picture is a data URL: \"data:image/jpeg;base64,...\""); return 0; }
    if (!strncmp(j->s, "data:", 5)) {
        const char *comma = strchr(j->s, ',');
        if (!comma || !strstr(j->s, ";base64")) { snprintf(err, errlen, "a picture's data URL is base64: \"data:image/png;base64,...\""); return 0; }
        size_t n;
        unsigned char *d = b64_decode(comma + 1, j->len - (int)(comma + 1 - j->s), &n);
        const int ok = image_decode(d, n, im, err, errlen);
        free(d);
        return ok;
    }
    if (!allow_paths) { snprintf(err, errlen, "a picture is a data URL: \"data:image/jpeg;base64,...\""); return 0; }
    return image_read(j->s, im, err, errlen);
}

#define CLIP_HELP "a clip is a WAV file as a data URL: \"data:audio/wav;base64,...\""

/* the embeddings of a clip's samples (NULL with err: no samples, or too short); frees pcm */
static float *clip_embed(Audio *au, float *pcm, int ns, int *nt, char *err, int errlen) {
    float *x = pcm ? audio_embed(au, pcm, ns, nt) : NULL;
    if (pcm && !x) snprintf(err, errlen, "the clip is too short");
    free(pcm);
    return x;
}

/* a WAV file's samples from base64 text (NULL with err) */
static float *wav_b64(const char *s, int len, int *ns, char *err, int errlen) {
    size_t n;
    unsigned char *d = b64_decode(s, len, &n);
    float *pcm = audio_decode_wav(d, n, ns, err, errlen);
    free(d);
    return pcm;
}

/* one clip of the request, as the embeddings [*nt][dim] of its <|audio|> tokens (caller frees): a data
 * URL, {"data": base64, "format": "wav"} (an input_audio part), {"type": "input_audio", "input_audio":
 * {...}} or {"type": "audio", "audio": data URL}, or (allow_paths) a WAV file, also as {"type":
 * "audio", "path": file} */
static float *read_clip(Audio *au, const Json *j, int allow_paths, int *nt, char *err, int errlen) {
    if (j && j->t == J_OBJ) {
        const char *type = json_str(json_get(j, "type"), "");
        if (!strcmp(type, "input_audio")) return read_clip(au, json_get(j, "input_audio"), allow_paths, nt, err, errlen);
        if (!strcmp(type, "audio")) {
            const Json *v = json_get(j, "audio"), *path = json_get(j, "path");
            if (path && path->t == J_STR && !v) {
                if (!allow_paths) { snprintf(err, errlen, CLIP_HELP); return NULL; }
                v = path;
            }
            return read_clip(au, v, allow_paths, nt, err, errlen);
        }
        const Json *data = json_get(j, "data");
        const char *fmt = json_str(json_get(j, "format"), "wav");
        if (!data || data->t != J_STR) { snprintf(err, errlen, CLIP_HELP); return NULL; }
        if (strcmp(fmt, "wav")) { snprintf(err, errlen, "a clip's format is \"wav\", not \"%s\"", fmt); return NULL; }
        int ns = 0;
        float *pcm = wav_b64(data->s, data->len, &ns, err, errlen);
        return clip_embed(au, pcm, ns, nt, err, errlen);
    }
    if (!j || j->t != J_STR) { snprintf(err, errlen, CLIP_HELP); return NULL; }
    int ns = 0;
    float *pcm = NULL;
    if (!strncmp(j->s, "data:", 5)) {
        const char *comma = strchr(j->s, ',');
        if (!strncmp(j->s, "data:video", 10)) { snprintf(err, errlen, "a video's file is not read: send its frames, {\"type\": \"video\", \"frames\": [pictures], \"fps\": their rate}"); return NULL; }
        if (strncmp(j->s, "data:audio", 10) || !comma || !strstr(j->s, ";base64")) { snprintf(err, errlen, CLIP_HELP); return NULL; }
        pcm = wav_b64(comma + 1, j->len - (int)(comma + 1 - j->s), &ns, err, errlen);
    } else if (allow_paths) pcm = audio_read_wav(j->s, &ns, err, errlen);
    else { snprintf(err, errlen, CLIP_HELP); return NULL; }
    return clip_embed(au, pcm, ns, nt, err, errlen);
}

/* a clip's markup: its <|audio|> tokens between the span pair (processing_lfm3_omni.py _wrap) */
static void add_clip_markup(Buf *o, int nt) {
    buf_add(o, "<|vision_start|>", -1);
    for (int k = 0; k < nt; k++) buf_add(o, "<|audio|>", -1);
    buf_add(o, "<|vision_end|>", -1);
}

/* a frame's time, as Python's format(t, ".1f") writes it: the nearest tenth, a tie (exact in binary) to even */
static void put_tenths(Buf *o, double t) {
    const double p = 10 * t, e = fma(10, t, -p);   /* 10 t exactly: p + e */
    long long k = (long long)floor(p);
    double d = p - ((double)k + 0.5);
    if (d == 0) d = e;
    if (d > 0 || (d == 0 && (k & 1))) k++;
    char s[48];
    snprintf(s, sizeof(s), "%lld.%d", k / 10, (int)(k % 10));
    buf_add(o, s, -1);
}

#define VIDEO_HELP "a video is {\"type\": \"video\", \"frames\": [its frames as pictures: \"data:image/jpeg;base64,...\"], \"fps\": their rate}"

/* one video of the request (video_processing_lfm3_vl.py, processing_lfm3_omni.py): its frames sampled at
 * 2 a second (at least 4, at most max_frames, evenly over the clip), in pairs, each pair <t seconds> then
 * a picture's markup of <|video|> tokens, all between the span pair; t is the middle of the pair's frames
 * (old: d1-2B's processor averages the two times, d1-Omni's divides their sum). The embeddings of its
 * <|video|> tokens (caller frees), its markup into o. */
static float *read_video(Vision *vis, int D, const Json *j, int allow_paths, int max_frames, int old, Buf *o, int *nt, char *err,
                         int errlen) {
    const Json *fr = json_get(j, "frames"), *fj = json_get(j, "fps");
    if (!fr || fr->t != J_ARR || !fr->n || !fj || fj->t != J_NUM || !(fj->num > 0) || !isfinite(fj->num)) {
        snprintf(err, errlen, VIDEO_HELP);
        return NULL;
    }
    const double fps = fj->num;
    const int total = fr->n;
    int num = (int)(total / fps * 2.0);
    if (num < 4) num = 4;
    if (num > max_frames) num = max_frames;
    if (num > total) num = total;
    const Json **all = (const Json **)malloc(sizeof(Json *) * (size_t)total);
    int i = 0;
    for (const Json *f = fr->child; f; f = f->next) all[i++] = f;
    int *idx = (int *)malloc(sizeof(int) * (size_t)(num + 1));
    for (i = 0; i < num; i++)   /* np.linspace(0, total - 1, num).round() */
        idx[i] = i == num - 1 ? total - 1 : (int)nearbyint(i * ((double)(total - 1) / (num > 1 ? num - 1 : 1)));
    if (num & 1) idx[num] = idx[num - 1];
    const int groups = (num + 1) / 2;
    float *emb = NULL;
    int n_emb = 0, rw = 0, rh = 0, w0 = 0, h0 = 0, ok = 1;
    Image a = { 0 }, b = { 0 };
    buf_add(o, "<|vision_start|>", -1);
    for (int g = 0; g < groups && ok; g++) {
        char e[200];
        for (int f = 0; f < 2 && ok; f++) {
            Image *im = f ? &b : &a;
            const int k = 2 * g + f;
            if (k >= num) {   /* an odd count: the last frame twice */
                b = a;
                b.rgb = (uint8_t *)malloc((size_t)a.w * a.h * 3);
                memcpy(b.rgb, a.rgb, (size_t)a.w * a.h * 3);
                break;
            }
            if (!(ok = read_picture(all[idx[k]], allow_paths, im, e, sizeof(e)))) { snprintf(err, errlen, "frame %d: %s", idx[k] + 1, e); break; }
            if (!w0) {
                w0 = im->w;
                h0 = im->h;
                if (!(ok = vision_video_size(num, w0, h0, &rw, &rh))) snprintf(err, errlen, "a video longer than 200 times its width");
            } else if (im->w != w0 || im->h != h0) {
                snprintf(err, errlen, "frame %d is %d x %d, frame %d %d x %d: a video's frames have one size", idx[k] + 1, im->w, im->h,
                         idx[0] + 1, w0, h0);
                ok = 0;
            }
        }
        if (!ok) break;
        int n = 0;
        float *x = vision_embed_pair(vis, &a, &b, rw, rh, &n);
        image_free(&a);
        image_free(&b);
        emb = (float *)realloc(emb, sizeof(float) * (size_t)(n_emb + n) * D);
        memcpy(emb + (size_t)n_emb * D, x, sizeof(float) * (size_t)n * D);
        n_emb += n;
        free(x);
        const double t = old ? (idx[2 * g] / fps + idx[2 * g + 1] / fps) / 2 : (idx[2 * g] + idx[2 * g + 1]) / (2 * fps);
        buf_add(o, "<", 1);
        put_tenths(o, t);
        buf_add(o, " seconds><|vision_start|>", -1);
        for (int k = 0; k < n; k++) buf_add(o, "<|video|>", -1);
        buf_add(o, "<|vision_end|>", -1);
    }
    buf_add(o, "<|vision_end|>", -1);
    image_free(&a);
    image_free(&b);
    free(all);
    free(idx);
    if (!ok) { free(emb); return NULL; }
    *nt = n_emb;
    return emb;
}

int decide_json(Context *c, const Model *m, const Tokenizer *tk, Vision *vis, Audio *au, const Json *req, int set_size,
                int allow_paths, Buf *out, int *bad, char *err, int errlen) {
    *bad = 1;
    if (!m->decision) { snprintf(err, errlen, "this model is not a decision model (d1)"); *bad = 0; return 0; }
    const Json *qs = req ? json_get(req, "questions") : NULL, *state = req ? json_get(req, "state") : NULL;
    if (!qs || qs->t != J_OBJ || !qs->n) {
        snprintf(err, errlen, "\"questions\" is an object of name to question: {\"refund\": {\"type\": \"noul\", "
                              "\"instructions\": \"Is it a refund request?\"}}");
        return 0;
    }
    if (set_size < 1) set_size = DECIDE_SET_SIZE;
    load_specials(tk);
    load_calib(m);
    const int nq = qs->n, D = m->dim;
    Question *q = (Question *)calloc((size_t)nq, sizeof(Question));
    int ok = 1, i = 0;
    for (const Json *j = qs->child; j && ok; j = j->next, i++) {
        q[i].name = j->key;
        q[i].q = j;
        char e[300];
        if (!(ok = read_question(tk, &q[i], e, sizeof(e)))) snprintf(err, errlen, "question \"%s\": %s", j->key, e);
    }
    /* spoken questions: the clip's markup where its text would be, its embeddings for the sequence that holds it */
    for (i = 0; ok && i < nq; i++) {
        if (!q[i].voice) continue;
        char e[200];
        if (!au) {
            snprintf(err, errlen, "question \"%s\": %s", q[i].name, m->decision == 2 ? "this model hears clips with its audio encoder: "
                     "an mmproj-*.gguf next to the model, or --mmproj" : "this model takes no audio: d1-Omni-2B hears spoken questions");
            ok = 0;
            break;
        }
        if (!(ok = (q[i].vemb = read_clip(au, q[i].voice, allow_paths, &q[i].vn, e, sizeof(e))) != NULL)) {
            snprintf(err, errlen, "question \"%s\": %s", q[i].name, e);
            break;
        }
        const char *at = strstr(q[i].suffix, SPOKEN);
        Buf s = { 0 };
        buf_add(&s, q[i].suffix, (int)(at - q[i].suffix));
        add_clip_markup(&s, q[i].vn);
        buf_add(&s, at + strlen(SPOKEN), -1);
        free(q[i].suffix);
        q[i].suffix = s.s;
    }

    /* the pictures, which head the state: <|vision_start|>, an <|image|> a 32 x 32 block, <|vision_end|>;
     * their embeddings stand for the <|image|> tokens (token ids -1, -2... of ctx_set_embeds) */
    const Json *imgs = req ? json_get(req, "images") : NULL;
    float *emb = NULL;
    int n_emb = 0, n_img = 0;
    Buf markup = { 0 };
    if (ok && imgs && imgs->t != J_NULL) {
        if (imgs->t != J_ARR) {
            snprintf(err, errlen, "\"images\" is a list of pictures as data URLs: [\"data:image/jpeg;base64,...\"]");
            ok = 0;
        } else if (imgs->n && !vis) {
            snprintf(err, errlen, "this model reads pictures with its vision projector: an mmproj-*.gguf next to the model, or --mmproj");
            ok = 0;
        }
        for (const Json *j = ok ? imgs->child : NULL; j && ok; j = j->next, n_img++) {
            Image im;
            char e[200];
            int nt = 0;
            float *x = NULL;
            if (!(ok = read_picture(j, allow_paths, &im, e, sizeof(e)))) { snprintf(err, errlen, "picture %d: %s", n_img + 1, e); break; }
            x = vision_embed(vis, &im, DECIDE_MAX_PIXELS, &nt, e, sizeof(e));
            image_free(&im);
            if (!(ok = x != NULL)) { snprintf(err, errlen, "picture %d: %s", n_img + 1, e); break; }
            emb = (float *)realloc(emb, sizeof(float) * (size_t)(n_emb + nt) * D);
            memcpy(emb + (size_t)n_emb * D, x, sizeof(float) * (size_t)nt * D);
            n_emb += nt;
            free(x);
            buf_add(&markup, "<|vision_start|>", -1);
            for (int k = 0; k < nt; k++) buf_add(&markup, "<|image|>", -1);
            buf_add(&markup, "<|vision_end|>", -1);
        }
    }
    /* the clips and videos, after the pictures, in order: <|audio|> tokens 80 ms each; a video's frame pairs */
    const Json *files = req ? json_get(req, "files") : NULL;
    if (ok && files && files->t != J_NULL) {
        if (files->t != J_ARR) {
            snprintf(err, errlen, "\"files\" is a list of clips as data URLs (\"data:audio/wav;base64,...\") and videos ({\"type\": "
                                  "\"video\", \"frames\": [...], \"fps\": 30})");
            ok = 0;
        }
        int n_clip = 0;
        for (const Json *j = ok ? files->child : NULL; j && ok; j = j->next) {
            char e[300];
            int nt = 0;
            float *x;
            n_clip++;
            if (j->t == J_OBJ && !strcmp(json_str(json_get(j, "type"), ""), "video")) {
                if (!vis) {
                    snprintf(err, errlen, "file %d: this model sees videos with its vision projector: an mmproj-*.gguf next to the model, or --mmproj",
                             n_clip);
                    ok = 0;
                    break;
                }
                x = read_video(vis, D, j, allow_paths, m->decision == 2 ? 384 : 768, m->decision == 1, &markup, &nt, e, sizeof(e));
                if (!(ok = x != NULL)) { snprintf(err, errlen, "file %d: %s", n_clip, e); break; }
            } else {
                x = au ? read_clip(au, j, allow_paths, &nt, e, sizeof(e)) : NULL;
                if (!au) snprintf(e, sizeof(e), m->decision == 2 ? "this model hears clips with its audio encoder: an mmproj-*.gguf next to the model, or --mmproj"
                                                                 : "this model takes no audio: d1-Omni-2B hears clips");
                if (!(ok = x != NULL)) { snprintf(err, errlen, "file %d: %s", n_clip, e); break; }
                add_clip_markup(&markup, nt);
            }
            emb = (float *)realloc(emb, sizeof(float) * (size_t)(n_emb + nt) * D);
            memcpy(emb + (size_t)n_emb * D, x, sizeof(float) * (size_t)nt * D);
            n_emb += nt;
            free(x);
        }
    }
    for (i = 0; ok && i < nq; i++)
        if ((q[i].kind == Q_BOX || q[i].kind == Q_BOXES) && n_img != 1) {
            snprintf(err, errlen, "question \"%s\": a box or boxes question reads exactly one picture in \"images\"; this request has %d",
                     q[i].name, n_img);
            ok = 0;
        }
    const int img_id = tok_find(tk, "<|image|>"), aud_id = tok_find(tk, "<|audio|>"), vid_id = tok_find(tk, "<|video|>");

    /* the prefix: everything before the first question; the state as rendered (a read's context) */
    Buf pre = { 0 }, text = { 0 };
    buf_add(&pre, BOS_USER, -1);
    if (markup.n) buf_add(&pre, markup.s, markup.n);
    const int state_at = pre.n;
    const int has_state = state && state->t != J_NULL;
    int *map = NULL, esc_n = 0;
    if (has_state) {
        if (state->t == J_STR) buf_add(&text, state->s, state->len);
        else json_write_indent(&text, state, 2);
        buf_add(&text, "\n\n", 2);
        const int at = pre.n;
        add_plain_map(&pre, text.s, text.n, &map);
        esc_n = pre.n - at;
        text.n -= 2;
        buf_add(&pre, "\nQUESTION:\n", -1);
    } else buf_add(&text, "null", 4);   /* state_text(None) */
    buf_add(&text, "", 0);
    const char *header = has_state ? "QUESTION:\n" : "";

    Positions ps = { text.s, has_state ? text.n : 0, 1, NULL, NULL, NULL, 0 };
    int have_ps = 0;
    if (has_state && state->t != J_STR) string_paths(text.s, text.n, 0, "", &ps);

    int total = 0;
    for (int g0 = 0; ok && g0 < nq; g0 += set_size) {
        const int ng = nq - g0 < set_size ? nq - g0 : set_size;
        Buf first = { 0 };
        buf_add(&first, pre.s, pre.n);
        buf_add(&first, q[g0].suffix, -1);
        int n, ns;
        int *ids = enc(tk, first.s, first.n, &n), *suf = enc(tk, q[g0].suffix, -1, &ns);
        free(suf);
        const int n_state = n - ns, n_first = n;
        int cap = n + 64;
        int *grp = (int *)malloc(sizeof(int) * (size_t)cap);
        for (int t = 0; t < n; t++) grp[t] = t < n_state ? -1 : 1;
        for (int s = 0; s < q[g0].n_slot; s++) q[g0].at[s] = n - 1 + q[g0].off[s];
        int group_reads = q[g0].kind == Q_READ;
        for (int k = 1; k < ng; k++) {
            Buf b = { 0 };
            buf_add(&b, header, -1);
            buf_add(&b, q[g0 + k].suffix, -1);
            int no, *own = enc(tk, b.s, b.n, &no);
            buf_free(&b);
            if (n + no > cap) {
                cap = (n + no) * 2;
                ids = (int *)realloc(ids, sizeof(int) * (size_t)cap);
                grp = (int *)realloc(grp, sizeof(int) * (size_t)cap);
            }
            for (int t = 0; t < no; t++) { ids[n + t] = own[t]; grp[n + t] = k + 1; }
            n += no;
            free(own);
            for (int s = 0; s < q[g0 + k].n_slot; s++) q[g0 + k].at[s] = n - 1 + q[g0 + k].off[s];
            group_reads += q[g0 + k].kind == Q_READ;
        }
        total += n;

        /* the state's positions, once: every sequence holds the same state tokens */
        if (group_reads && !have_ps) {
            if (has_state && !state_positions(tk, ids, n_first, first.s, first.n, state_at, map, esc_n, &ps)) {
                snprintf(err, errlen, "the state's tokens do not spell its text");
                ok = 0;
            }
            if (!has_state) ps.width = 1;
            have_ps = 1;
        }
        buf_free(&first);

        /* the code slots (read through the LM head) and the read slots (their hidden states) */
        int nr = 0, nh = 0;
        for (int k = 0; k < ng; k++) {
            if (q[g0 + k].kind == Q_READ) nh += 2;
            else nr += q[g0 + k].n_slot;
        }
        int *rows = (int *)malloc(sizeof(int) * (size_t)(nr + 1)), *hrows = (int *)malloc(sizeof(int) * (size_t)(nh + 1));
        nr = nh = 0;
        for (int k = 0; k < ng; k++)
            for (int s = 0; s < q[g0 + k].n_slot; s++) {
                if (q[g0 + k].kind == Q_READ) hrows[nh++] = q[g0 + k].at[s];
                else rows[nr++] = q[g0 + k].at[s];
            }
        float *lg = (float *)malloc(sizeof(float) * ((size_t)nr * m->n_vocab + 1));
        float *hid = (float *)malloc(sizeof(float) * ((size_t)nh * D + 1));
        float *keys = group_reads ? (float *)malloc(sizeof(float) * (size_t)ps.width * D) : NULL;
        if (getenv("PITHOS_DECIDE_DEBUG")) {
            fprintf(stderr, "sequence %d: %d tokens, state %d, code slots", g0 / set_size, n, n_state);
            for (int r = 0; r < nr; r++) fprintf(stderr, " %d", rows[r]);
            fprintf(stderr, ", read slots");
            for (int r = 0; r < nh; r++) fprintf(stderr, " %d", hrows[r]);
            if (group_reads) fprintf(stderr, ", %d state positions", ps.width);
            fprintf(stderr, "\n");
            for (int k = 0; k < ng; k++) {
                fprintf(stderr, "  %s:", q[g0 + k].name);
                for (int o = 0; q[g0 + k].code && o < q[g0 + k].n_opt; o++) fprintf(stderr, " %s", q[g0 + k].code[o]);
                fprintf(stderr, "\n%s\n", q[g0 + k].suffix);
            }
        }
        /* the media's tokens, in order: the state's pictures and clips, then the spoken questions' clips */
        int n_seq = n_emb;
        float *seq = emb;
        for (int k = 0; k < ng; k++) n_seq += q[g0 + k].vn;
        if (n_seq > n_emb) {
            seq = (float *)malloc(sizeof(float) * (size_t)n_seq * D);
            if (n_emb) memcpy(seq, emb, sizeof(float) * (size_t)n_emb * D);
            for (int k = 0, at = n_emb; k < ng; at += q[g0 + k].vn, k++)
                if (q[g0 + k].vn) memcpy(seq + (size_t)at * D, q[g0 + k].vemb, sizeof(float) * (size_t)q[g0 + k].vn * D);
        }
        for (int t = 0, k = 0; n_seq && t < n; t++)
            if ((ids[t] == img_id || ids[t] == aud_id || ids[t] == vid_id) && k < n_seq) ids[t] = -1 - k++;
        ctx_set_embeds(c, n_seq ? seq : NULL, n_seq);
        if (ok && !ctx_decide(c, ids, n, grp, rows, nr, lg, hrows, nh, hid, group_reads ? ps.width : 0, keys)) {
            snprintf(err, errlen, "the state and its questions take %d tokens, more than the batch holds (see --ctx)", n);
            *bad = 0;
            ok = 0;
        }
        for (int k = 0, r = 0, h = 0; ok && k < ng; k++) {
            Question *qq = &q[g0 + k];
            if (qq->kind == Q_READ) {
                pointer(hid + (size_t)h * D, hid + (size_t)(h + 1) * D, keys, D, &ps, qq->cap, &qq->found, &qq->first, &qq->last);
                h += 2;
            } else if (qq->kind == Q_BOX || qq->kind == Q_BOXES)
                for (int s = 0; s < qq->n_slot; s++, r++) {   /* each block: present, then top, bottom, left, right */
                    const float *row = lg + (size_t)r * m->n_vocab;
                    const int k = s / 5, e = s % 5;
                    if (!e) {
                        double yn[2];
                        readout(qq->ids, qq->nid, 2, row, 1.f, yn);
                        qq->bp[k] = yn[0];
                    } else readout(edge.ids, edge.nid, EDGE_VALUES, row, 1.f, qq->be + ((size_t)k * 4 + e - 1) * EDGE_VALUES);
                }
            else if (qq->kind == Q_MULTI)
                for (int s = 0; s < qq->n_slot; s++, r++) {
                    double yn[2];
                    readout(qq->ids, qq->nid, 2, lg + (size_t)r * m->n_vocab, 1.f, yn);
                    qq->p[s] = yn[0];
                }
            else {
                readout(qq->ids, qq->nid, qq->n_opt, lg + (size_t)r * m->n_vocab, qq->kind == Q_EST ? 1.f : m->dtemp[qq->kind], qq->p);
                if (getenv("PITHOS_DECIDE_DEBUG")) {
                    fprintf(stderr, "  %s p:", qq->name);
                    for (int o = 0; o < qq->n_opt; o++) fprintf(stderr, " %.5f", qq->p[o]);
                    fprintf(stderr, "\n");
                }
                r++;
            }
        }
        ctx_set_embeds(c, NULL, 0);
        if (seq != emb) free(seq);
        free(keys);
        free(hid);
        free(lg);
        free(ids);
        free(grp);
        free(rows);
        free(hrows);
    }
    buf_free(&pre);

    if (ok) {
        buf_add(out, "{\"answers\": {", -1);
        for (i = 0; i < nq; i++) {
            if (i) buf_add(out, ", ", 2);
            buf_json_str(out, q[i].name, -1);
            buf_add(out, ": ", 2);
            write_answer(out, &q[i], &ps, text.s, text.n);
        }
        buf_printf(out, "}, \"usage\": {\"input_tokens\": %d, \"output_tokens\": 0}}", total);
    }
    ctx_set_embeds(c, NULL, 0);
    free(emb);
    buf_free(&markup);
    positions_free(&ps);
    free(map);
    buf_free(&text);
    for (i = 0; i < nq; i++) free_question(&q[i]);
    free(q);
    return ok;
}
