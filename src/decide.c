/* decide.c - System One decisions of a d1 model (see decide.h), ported from Liquid's prompt.py and
 * attention.py (d1-2B):
 *
 * The prompt is ChatML: <|startoftext|><|im_start|>user\n, the state (a string as it is, any other
 * JSON value as json.dumps(indent=2)), "\n\n\nQUESTION:\n", the question's text, its options and the
 * reply rule, then <|im_end|>\n<|im_start|>assistant\n<think></think>. The answer is read at that last
 * token: a softmax over its options' tokens (yes / no, the digits of a score, a choice's option
 * codes A, B...), each option scoring its best form, through the checkpoint's temperature.
 *
 * "set" attention: up to set_size questions are packed after one state, [state][q1]..[qN], each
 * further question opening on "QUESTION:\n" again; on the full-attention layers the state reads all
 * of it and each question the state and itself (ctx_decide). The state text is the caller's: a
 * special token written in it gets a zero-width space after its first character (prompt.py plain). */
#include "decide.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { Q_NOUL, Q_CHOICE, Q_SCORE };

typedef struct {
    const char *name;
    const Json *q;
    int kind, n_opt;
    int *ids, *nid;             /* [n_opt][4] readout tokens, [n_opt] how many */
    char (*code)[8];            /* a choice's option codes */
    char *suffix;               /* the question up to its answer slot */
    double *p;                  /* [n_opt] the answer */
} Question;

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
 * in it, again until none is left (a match can overlap the one broken before it) */
static void add_plain(Buf *o, const char *s, int n) {
    Buf a = { 0 };
    buf_add(&a, s, n);
    for (int changed = 1; changed;) {
        changed = 0;
        Buf b = { 0 };
        for (int i = 0; i < a.n;) {
            int k = 0;
            while (k < specials.n && !(specials.len[k] <= a.n - i && !memcmp(a.s + i, specials.s[k], (size_t)specials.len[k])))
                k++;
            if (k == specials.n) { buf_add(&b, a.s + i, 1); i++; continue; }
            const unsigned char c0 = (unsigned char)a.s[i];
            const int first = c0 < 0x80 ? 1 : c0 < 0xE0 ? 2 : c0 < 0xF0 ? 3 : 4;
            buf_add(&b, a.s + i, first);
            buf_add(&b, "\xE2\x80\x8B", 3);
            buf_add(&b, a.s + i + first, specials.len[k] - first);
            i += specials.len[k];
            changed = 1;
        }
        buf_free(&a);
        a = b;
    }
    if (a.n) buf_add(o, a.s, a.n);
    buf_free(&a);
}

/* a value as the prompt writes it: a string as it is, anything else as JSON */
static void add_value(Buf *o, const Json *j) {
    if (j->t == J_STR) { buf_add(o, j->s, j->len); return; }
    Buf b = { 0 };
    json_write(&b, j);
    buf_add(o, b.s, b.n);
    buf_free(&b);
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

static int choice_codes(const Tokenizer *tk, Question *q, char *err, int errlen) {
    const Json *cr = json_get(q->q, "criteria");
    int letters = 1, i = 0;
    for (const Json *c = cr->child; c; c = c->next) {   /* labels that are single letters are their own codes */
        const char *k = c->key;
        while (*k == ' ' || *k == '\t' || *k == '\n') k++;
        int l = (int)strlen(k);
        while (l > 0 && (k[l - 1] == ' ' || k[l - 1] == '\t' || k[l - 1] == '\n')) l--;
        if (!(l == 1 && ((k[0] >= 'A' && k[0] <= 'Z') || (k[0] >= 'a' && k[0] <= 'z')))) letters = 0;
    }
    int *used = (int *)malloc(sizeof(int) * (size_t)q->n_opt);
    for (const Json *c = cr->child; c; c = c->next, i++) {
        char want[8];
        if (letters) {
            const char *k = c->key;
            while (*k == ' ' || *k == '\t' || *k == '\n') k++;
            snprintf(want, sizeof(want), "%c", k[0]);
        } else if (q->n_opt <= 26) snprintf(want, sizeof(want), "%c", 'A' + i);
        else if (i < 26) snprintf(want, sizeof(want), "%c", 'A' + i);   /* d1_codes 2: A..Z, then AA, AB.. */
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

/* ------------------------------------------------------------------ questions */

static int read_question(const Tokenizer *tk, Question *q, char *err, int errlen) {
    const char *type = json_str(json_get(q->q, "type"), "");
    const Json *said = json_get(q->q, "instructions"), *cr = json_get(q->q, "criteria");
    if (q->q->t != J_OBJ) { snprintf(err, errlen, "a question is an object such as {\"type\": \"noul\", \"instructions\": \"Is it urgent?\"}"); return 0; }
    if (!strcmp(type, "noul")) q->kind = Q_NOUL;
    else if (!strcmp(type, "choice")) q->kind = Q_CHOICE;
    else if (!strcmp(type, "score")) q->kind = Q_SCORE;
    else if (!strcmp(type, "text") || !strcmp(type, "number") || !strcmp(type, "date") || !strcmp(type, "box") ||
             !strcmp(type, "boxes")) {
        snprintf(err, errlen, "\"%s\" questions are not supported yet: Pithos answers noul, choice and score", type);
        return 0;
    } else { snprintf(err, errlen, "\"type\" is one of noul, choice, score"); return 0; }
    if (!said || said->t == J_NULL || (said->t == J_STR && (int)strspn(said->s, " \t\r\n") == said->len)) {
        snprintf(err, errlen, "\"instructions\" is the question as text");
        return 0;
    }
    if (json_bool(json_get(q->q, "multiple"), 0)) { snprintf(err, errlen, "multiple choice is not supported yet"); return 0; }
    if (json_get(q->q, "range") || json_get(q->q, "step")) { snprintf(err, errlen, "\"range\" belongs to a number estimate, not supported yet"); return 0; }
    if (q->kind == Q_CHOICE && !(cr && cr->t == J_OBJ && cr->n > 0)) {
        snprintf(err, errlen, "a choice's \"criteria\" names the options: {\"billing\": \"Charges and refunds\", \"shipping\": \"Delivery\"}");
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
    q->n_opt = q->kind == Q_NOUL ? 2 : cr->n;
    q->ids = (int *)calloc((size_t)q->n_opt * 4, sizeof(int));
    q->nid = (int *)calloc((size_t)q->n_opt, sizeof(int));
    q->code = (char (*)[8])calloc((size_t)q->n_opt, 8);
    q->p = (double *)calloc((size_t)q->n_opt, sizeof(double));

    /* the readout */
    if (q->kind == Q_NOUL) {
        static const char *const yes[3] = { "yes", "Yes", "YES" }, *const no[3] = { "no", "No", "NO" };
        q->nid[0] = forms(tk, yes, 3, q->ids, 0);
        q->nid[1] = forms(tk, no, 3, q->ids + 4, 0);
        if (!q->nid[0] || !q->nid[1]) { snprintf(err, errlen, "the tokenizer has no single-token yes / no"); return 0; }
    } else if (q->kind == Q_SCORE) {
        for (int i = 0; i < q->n_opt; i++) {
            char d[12];
            snprintf(d, sizeof(d), "%d", i);
            const char *dp = d;
            q->nid[i] = forms(tk, &dp, 1, q->ids + i * 4, 0);
            if (!q->nid[i]) { snprintf(err, errlen, "the tokenizer has no single-token digits"); return 0; }
        }
    } else if (!choice_codes(tk, q, err, errlen)) return 0;

    /* the text, up to the answer slot */
    Buf b = { 0 };
    add_value(&b, said);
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
    buf_add(&s, "<|im_end|>\n<|im_start|>assistant\n<think></think>", -1);
    q->suffix = s.s;
    return 1;
}

static void free_question(Question *q) {
    free(q->ids);
    free(q->nid);
    free(q->code);
    free(q->suffix);
    free(q->p);
}

/* option probabilities from the logits at the answer slot */
static void readout(Question *q, const float *lg, float temp) {
    double mx = -1e300;
    for (int o = 0; o < q->n_opt; o++) {
        double best = -1e300;
        for (int k = 0; k < q->nid[o]; k++) if (lg[q->ids[o * 4 + k]] > best) best = lg[q->ids[o * 4 + k]];
        q->p[o] = best / temp;
        if (q->p[o] > mx) mx = q->p[o];
    }
    double sum = 0;
    for (int o = 0; o < q->n_opt; o++) sum += q->p[o] = exp(q->p[o] - mx);
    for (int o = 0; o < q->n_opt; o++) q->p[o] /= sum;
}

static void write_answer(Buf *o, const Question *q) {
    int best = 0;
    for (int i = 1; i < q->n_opt; i++) if (q->p[i] > q->p[best]) best = i;
    const Json *cr = json_get(q->q, "criteria");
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
    int level = q->n_opt - 1;   /* the median level: the first whose cumulative probability reaches one half */
    double mass = 0;
    for (int i = 0; i < q->n_opt; i++) {
        mass += q->p[i];
        if (mass >= 0.5) { level = i; break; }
    }
    buf_printf(o, "{\"type\": \"score\", \"score\": %d.0, \"confidence\": %.10g, \"probabilities\": {", level, q->p[best]);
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

int decide_json(Context *c, const Model *m, const Tokenizer *tk, const Json *req, int set_size, Buf *out, int *bad,
                char *err, int errlen) {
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
    const int nq = qs->n;
    Question *q = (Question *)calloc((size_t)nq, sizeof(Question));
    int ok = 1, i = 0;
    for (const Json *j = qs->child; j && ok; j = j->next, i++) {
        q[i].name = j->key;
        q[i].q = j;
        char e[300];
        if (!(ok = read_question(tk, &q[i], e, sizeof(e)))) snprintf(err, errlen, "question \"%s\": %s", j->key, e);
    }

    /* the prefix: everything before the first question */
    Buf pre = { 0 };
    buf_add(&pre, "<|startoftext|><|im_start|>user\n", -1);
    const int has_state = state && state->t != J_NULL;
    if (has_state) {
        Buf sb = { 0 };
        if (state->t == J_STR) buf_add(&sb, state->s, state->len);
        else json_write_indent(&sb, state, 2);
        buf_add(&sb, "\n\n", 2);
        add_plain(&pre, sb.s, sb.n);
        buf_free(&sb);
        buf_add(&pre, "\nQUESTION:\n", -1);
    }
    const char *header = has_state ? "QUESTION:\n" : "";

    int total = 0;
    for (int g0 = 0; ok && g0 < nq; g0 += set_size) {
        const int ng = nq - g0 < set_size ? nq - g0 : set_size;
        Buf first = { 0 };
        buf_add(&first, pre.s, pre.n);
        buf_add(&first, q[g0].suffix, -1);
        int n, ns;
        int *ids = enc(tk, first.s, first.n, &n), *suf = enc(tk, q[g0].suffix, -1, &ns);
        buf_free(&first);
        free(suf);
        const int n_state = n - ns;
        int cap = n + 64, *rows = (int *)malloc(sizeof(int) * (size_t)ng), nr = 0;
        int *grp = (int *)malloc(sizeof(int) * (size_t)cap);
        for (int t = 0; t < n; t++) grp[t] = t < n_state ? -1 : 1;
        rows[nr++] = n - 1;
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
            rows[nr++] = n - 1;
        }
        total += n;
        float *lg = (float *)malloc(sizeof(float) * (size_t)nr * m->n_vocab);
        if (getenv("PITHOS_DECIDE_DEBUG")) {
            fprintf(stderr, "sequence %d: %d tokens, state %d, slots", g0 / set_size, n, n_state);
            for (int r = 0; r < nr; r++) fprintf(stderr, " %d", rows[r]);
            fprintf(stderr, "\n");
        }
        if (!ctx_decide(c, ids, n, grp, rows, nr, lg)) {
            snprintf(err, errlen, "the state and its questions take %d tokens, more than the batch holds (see --ctx)", n);
            *bad = 0;
            ok = 0;
        } else
            for (int r = 0; r < nr; r++) {
                Question *qq = &q[g0 + r];
                readout(qq, lg + (size_t)r * m->n_vocab, m->dtemp[qq->kind]);
            }
        free(lg);
        free(ids);
        free(grp);
        free(rows);
    }
    buf_free(&pre);

    if (ok) {
        buf_add(out, "{\"answers\": {", -1);
        for (i = 0; i < nq; i++) {
            if (i) buf_add(out, ", ", 2);
            buf_json_str(out, q[i].name, -1);
            buf_add(out, ": ", 2);
            write_answer(out, &q[i]);
        }
        buf_printf(out, "}, \"usage\": {\"input_tokens\": %d, \"output_tokens\": 0}}", total);
    }
    for (i = 0; i < nq; i++) free_question(&q[i]);
    free(q);
    return ok;
}
