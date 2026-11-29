/* values.c - strict readings of written values (see values.h), ported from Liquid's parsing.py.
 *
 * The text is read as code points, as Python reads a str, and each of parsing.py's regular
 * expressions is a small matcher here that takes the same path its backtracking would. Character
 * classes follow Python's: \s is str.isspace, \w a letter, digit or underscore, \b between them;
 * \d is an ASCII digit and case folding covers Latin, Cyrillic and full-width forms (the scripts
 * the month names and currencies are written in). */
#include "values.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t cp;
typedef struct { cp *c; int n; } U;

/* ------------------------------------------------------------------ code points */

static U u_new(int cap) {
    U u = { (cp *)malloc(sizeof(cp) * (size_t)(cap + 1)), 0 };
    return u;
}

static U u_utf8(const char *s, int n) {
    U u = u_new(n);
    const unsigned char *p = (const unsigned char *)s, *e = p + n;
    while (p < e) {
        cp c = *p++;
        int more = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
        if (more) c &= 0x3F >> more;
        while (more-- && p < e && (*p & 0xC0) == 0x80) c = c << 6 | (*p++ & 0x3F);
        u.c[u.n++] = c;
    }
    return u;
}

static U u_lit(const char *s) { return u_utf8(s, (int)strlen(s)); }

static U u_slice(const U *a, int i, int j) {
    U u = u_new(j - i);
    for (int k = i; k < j; k++) u.c[u.n++] = a->c[k];
    return u;
}

static void u_add(U *u, cp c, int *cap) {
    if (u->n >= *cap) { *cap = *cap * 2 + 8; u->c = (cp *)realloc(u->c, sizeof(cp) * (size_t)(*cap + 1)); }
    u->c[u->n++] = c;
}

/* a decimal digit's value (\d: ASCII and the other scripts' decimal digits), or -1 */
static int digit_val(cp c) {
    static const cp zeros[] = { '0', 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66,
                                0xDE6, 0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0xFF10 };
    for (int i = 0; i < (int)(sizeof(zeros) / sizeof(zeros[0])); i++)
        if (c >= zeros[i] && c <= zeros[i] + 9) return (int)(c - zeros[i]);
    return -1;
}

static int is_digit(cp c) { return digit_val(c) >= 0; }

static char ascii_digit(cp c) { return (char)('0' + digit_val(c)); }

static int is_space(cp c) {   /* str.isspace */
    return (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static int is_word(cp c) {   /* \w: letters, digits, underscore */
    if (c < 0x80) return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    if (c < 0xC0) return c == 0xAA || c == 0xB2 || c == 0xB3 || c == 0xB5 || c == 0xB9 || c == 0xBA || (c >= 0xBC && c <= 0xBE);
    if (c == 0xD7 || c == 0xF7) return 0;
    if (c >= 0x2000 && c <= 0x2BFF) return 0;   /* punctuation, currency signs, symbols */
    if (c >= 0x3000 && c <= 0x303F) return c >= 0x3005 && c <= 0x3007;
    if (c >= 0xFF00 && c <= 0xFF65)
        return (c >= 0xFF10 && c <= 0xFF19) || (c >= 0xFF21 && c <= 0xFF3A) || (c >= 0xFF41 && c <= 0xFF5A);
    if (c >= 0xFFE0 && c <= 0xFFEF) return 0;
    if (c >= 0x1F000) return 0;
    return 1;
}

static cp lower(cp c) {
    if (c >= 'A' && c <= 'Z') return c + 32;
    if (c < 0xC0) return c;
    if (c <= 0xDE) return c == 0xD7 ? c : c + 32;
    if (c >= 0x100 && c <= 0x17F) {
        if (c == 0x178) return 0xFF;
        if ((c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E)) return c & 1 ? c + 1 : c;
        if (c == 0x130 || c == 0x131 || c == 0x138 || c == 0x149 || c == 0x17F) return c;
        return c & 1 ? c : c + 1;
    }
    if (c >= 0x391 && c <= 0x3AB && c != 0x3A2) return c + 32;
    if (c >= 0x410 && c <= 0x42F) return c + 32;
    if (c >= 0x400 && c <= 0x40F) return c + 80;
    if (c >= 0xFF21 && c <= 0xFF3A) return c + 32;
    return c;
}

static int at_boundary(const U *u, int i) {   /* \b */
    const int a = i > 0 && is_word(u->c[i - 1]), b = i < u->n && is_word(u->c[i]);
    return a != b;
}

/* the literal w (lowercase) at u[i], case-insensitively */
static int lit_at(const U *u, int i, const U *w) {
    if (i + w->n > u->n) return 0;
    for (int k = 0; k < w->n; k++) if (lower(u->c[i + k]) != w->c[k]) return 0;
    return 1;
}

static int lit_at_s(const U *u, int i, const char *s) {   /* an ASCII literal */
    for (int k = 0; s[k]; k++) if (i + k >= u->n || lower(u->c[i + k]) != (cp)(unsigned char)s[k]) return 0;
    return 1;
}

static int has(const U *u, cp c) {
    for (int i = 0; i < u->n; i++) if (u->c[i] == c) return 1;
    return 0;
}

static void strip(const U *u, int *i, int *j) {
    while (*i < *j && is_space(u->c[*i])) (*i)++;
    while (*j > *i && is_space(u->c[*j - 1])) (*j)--;
}

/* ------------------------------------------------------------------ words */

typedef struct { U w; int v; } Word;   /* a lowercase word and its value */

static int sort_len(const void *a, const void *b) {   /* longest first, stable by value order */
    const Word *x = (const Word *)a, *y = (const Word *)b;
    return x->w.n != y->w.n ? y->w.n - x->w.n : x->v - y->v;
}

/* Currencies by their amounts' decimal mark: '.', ',', 0 for whole units, -1 for both in use */
static const struct { const char *name; int mark; } CURRENCIES[] = {
    { "$", '.' }, { "\xC2\xA3", '.' }, { "\xE2\x82\xB9", '.' }, { "USD", '.' }, { "GBP", '.' }, { "CAD", '.' },
    { "AUD", '.' }, { "NZD", '.' }, { "INR", '.' }, { "Rs.", '.' }, { "Rs", '.' }, { "MXN", '.' }, { "CNY", '.' },
    { "RMB", '.' }, { "\xE5\x85\x83", '.' }, { "HKD", '.' }, { "SGD", '.' },
    { "R$", ',' }, { "BRL", ',' }, { "\xE2\x82\xBD", ',' }, { "RUB", ',' }, { "z\xC5\x82", ',' }, { "PLN", ',' },
    { "kr", ',' }, { "SEK", ',' }, { "NOK", ',' }, { "DKK", ',' }, { "\xE2\x82\xBA", ',' }, { "TRY", ',' },
    { "\xC2\xA5", 0 }, { "\xEF\xBF\xA5", 0 }, { "\xE5\x86\x86", 0 }, { "\xE2\x82\xA9", 0 }, { "\xE2\x82\xAB", 0 },
    { "Rp.", 0 }, { "Rp", 0 }, { "IDR", 0 }, { "JPY", 0 }, { "KRW", 0 }, { "VND", 0 }, { "CLP", 0 },
    { "\xE2\x82\xAC", -1 }, { "EUR", -1 }, { "CHF", -1 },
};
#define N_CUR ((int)(sizeof(CURRENCIES) / sizeof(CURRENCIES[0])))

static const struct { const char *w; int zeros; } SCALE_WORDS[] = {
    { "thousand", 3 }, { "mil", 3 }, { "tausend", 3 }, { "\xD1\x82\xD1\x8B\xD1\x81", 3 }, { "\xE5\x8D\x83", 3 },
    { "\xE4\xB8\x87", 4 }, { "\xE8\x90\xAC", 4 }, { "lakh", 5 }, { "lakhs", 5 }, { "crore", 7 }, { "crores", 7 },
    { "million", 6 }, { "millions", 6 }, { "mio", 6 }, { "mln", 6 }, { "mill\xC3\xB3n", 6 }, { "millones", 6 },
    { "milh\xC3\xA3o", 6 }, { "milh\xC3\xB5" "es", 6 }, { "milione", 6 }, { "milioni", 6 },
    { "\xD0\xBC\xD0\xBB\xD0\xBD", 6 }, { "\xE4\xBA\xBF", 8 }, { "\xE5\x84\x84", 8 },
    { "billion", 9 }, { "billions", 9 }, { "milliard", 9 }, { "milliards", 9 }, { "milliarde", 9 },
    { "milliarden", 9 }, { "mrd", 9 }, { "miliardo", 9 }, { "miliardi", 9 }, { "\xD0\xBC\xD0\xBB\xD1\x80\xD0\xB4", 9 },
    { "trillion", 12 },
};
#define N_SCALE ((int)(sizeof(SCALE_WORDS) / sizeof(SCALE_WORDS[0])))

static const char *const MONTH_NAMES[12] = {
    "january janvier januar enero gennaio janeiro januari stycznia styczen \xD1\x8F\xD0\xBD\xD0\xB2\xD0\xB0\xD1\x80\xD1\x8F",
    "february fevrier februar febrero febbraio fevereiro februari lutego luty \xD1\x84\xD0\xB5\xD0\xB2\xD1\x80\xD0\xB0\xD0\xBB\xD1\x8F",
    "march mars marz marzo marco maart marca \xD0\xBC\xD0\xB0\xD1\x80\xD1\x82\xD0\xB0",
    "april avril abril aprile kwietnia kwiecien \xD0\xB0\xD0\xBF\xD1\x80\xD0\xB5\xD0\xBB\xD1\x8F",
    "may mai mayo maggio maio mei maj maja \xD0\xBC\xD0\xB0\xD1\x8F",
    "june juin juni junio giugno junho czerwca czerwiec \xD0\xB8\xD1\x8E\xD0\xBD\xD1\x8F",
    "july juillet juli julio luglio julho lipca lipiec \xD0\xB8\xD1\x8E\xD0\xBB\xD1\x8F",
    "august aout agosto augustus augusti sierpnia sierpien \xD0\xB0\xD0\xB2\xD0\xB3\xD1\x83\xD1\x81\xD1\x82\xD0\xB0",
    "september septembre septiembre settembre setembro wrzesnia wrzesien \xD1\x81\xD0\xB5\xD0\xBD\xD1\x82\xD1\x8F\xD0\xB1\xD1\x80\xD1\x8F",
    "october octobre oktober octubre ottobre outubro pazdziernika pazdziernik \xD0\xBE\xD0\xBA\xD1\x82\xD1\x8F\xD0\xB1\xD1\x80\xD1\x8F",
    "november novembre noviembre novembro listopada listopad \xD0\xBD\xD0\xBE\xD1\x8F\xD0\xB1\xD1\x80\xD1\x8F",
    "december decembre dezember diciembre dicembre dezembro grudnia grudzien \xD0\xB4\xD0\xB5\xD0\xBA\xD0\xB0\xD0\xB1\xD1\x80\xD1\x8F",
};

static const char *const WEEKDAY_NAMES =
    "monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun "
    "lundi mardi mercredi jeudi vendredi samedi dimanche montag dienstag mittwoch donnerstag freitag samstag sonntag lunes "
    "martes miercoles jueves viernes sabado domingo lunedi martedi mercoledi giovedi venerdi sabato domenica segunda terca "
    "quarta quinta sexta";

static struct {
    int ready;
    Word cur[N_CUR];     /* longest first; v: index into CURRENCIES */
    Word scale[N_SCALE]; /* longest first; v: index into SCALE_WORDS */
    Word *month; int n_month, cap_month;   /* names and unambiguous abbreviations, in insertion order */
    Word *month_re; int n_month_re;        /* the same, longest first (WORD_DATE's alternation) */
    Word *weekday; int n_weekday;
} W;

static void add_words(const char *list, int v, Word **arr, int *n, int *cap) {
    for (const char *p = list; *p;) {
        while (*p == ' ') p++;
        const char *e = p;
        while (*e && *e != ' ') e++;
        if (e > p) {
            if (*n >= *cap) { *cap = *cap * 2 + 16; *arr = (Word *)realloc(*arr, sizeof(Word) * (size_t)*cap); }
            (*arr)[(*n)++] = (Word){ u_utf8(p, (int)(e - p)), v };
        }
        p = e;
    }
}

static int u_eq(const U *a, const U *b) { return a->n == b->n && !memcmp(a->c, b->c, sizeof(cp) * (size_t)a->n); }

static int month_of(const U *w) {   /* MONTHS[w], or 0 */
    for (int i = 0; i < W.n_month; i++) if (u_eq(&W.month[i].w, w)) return W.month[i].v;
    return 0;
}

static void init(void) {
    if (W.ready) return;
    for (int i = 0; i < N_CUR; i++) {
        U w = u_lit(CURRENCIES[i].name);
        for (int k = 0; k < w.n; k++) w.c[k] = lower(w.c[k]);
        W.cur[i] = (Word){ w, i };
    }
    qsort(W.cur, N_CUR, sizeof(Word), sort_len);
    for (int i = 0; i < N_SCALE; i++) W.scale[i] = (Word){ u_lit(SCALE_WORDS[i].w), i };
    qsort(W.scale, N_SCALE, sizeof(Word), sort_len);
    for (int m = 0; m < 12; m++) add_words(MONTH_NAMES[m], m + 1, &W.month, &W.n_month, &W.cap_month);
    /* three-letter abbreviations that name one month only, then four French ones */
    const int names = W.n_month;
    for (int i = 0; i < names; i++) {
        U ab = u_slice(&W.month[i].w, 0, W.month[i].w.n < 3 ? W.month[i].w.n : 3);
        int month = W.month[i].v, one = 1, seen = 0;
        for (int k = 0; k < names; k++) {
            U o = u_slice(&W.month[k].w, 0, W.month[k].w.n < 3 ? W.month[k].w.n : 3);
            if (u_eq(&o, &ab) && W.month[k].v != month) one = 0;
            free(o.c);
        }
        for (int k = 0; k < W.n_month; k++) seen |= u_eq(&W.month[k].w, &ab);
        if (one && !seen) {
            if (W.n_month >= W.cap_month) { W.cap_month *= 2; W.month = (Word *)realloc(W.month, sizeof(Word) * (size_t)W.cap_month); }
            W.month[W.n_month++] = (Word){ ab, month };
        } else free(ab.c);
    }
    static const struct { const char *w; int m; } fr[] = { { "janv", 1 }, { "fevr", 2 }, { "juil", 7 }, { "sept", 9 } };
    for (int i = 0; i < 4; i++) {
        U w = u_lit(fr[i].w);
        int k = 0;
        while (k < W.n_month && !u_eq(&W.month[k].w, &w)) k++;
        if (k < W.n_month) { W.month[k].v = fr[i].m; free(w.c); continue; }
        if (W.n_month >= W.cap_month) { W.cap_month *= 2; W.month = (Word *)realloc(W.month, sizeof(Word) * (size_t)W.cap_month); }
        W.month[W.n_month++] = (Word){ w, fr[i].m };
    }
    W.month_re = (Word *)malloc(sizeof(Word) * (size_t)W.n_month);
    for (int i = 0; i < W.n_month; i++) W.month_re[i] = (Word){ W.month[i].w, i };
    qsort(W.month_re, (size_t)W.n_month, sizeof(Word), sort_len);
    int cap = 0;
    add_words(WEEKDAY_NAMES, 0, &W.weekday, &W.n_weekday, &cap);
    W.ready = 1;
}

/* ------------------------------------------------------------------ currencies */

/* whether _CURRENCY's k-th alternative (longest first) matches at u[i] */
static int currency_k(const U *u, int i, int k) {
    const Word *c = &W.cur[k];
    if (!lit_at(u, i, &c->w)) return 0;
    const cp first = (cp)(unsigned char)CURRENCIES[c->v].name[0];
    if (first < 0x80 && ((first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z'))) {
        if (!at_boundary(u, i)) return 0;   /* \bUSD(?![a-z]) */
        const int e = i + c->w.n;
        if (e < u->n && ((u->c[e] >= 'a' && u->c[e] <= 'z') || (u->c[e] >= 'A' && u->c[e] <= 'Z'))) return 0;
    }
    return 1;
}

/* the length of the currency marker at u[i] (_CURRENCY's first alternative that matches), or 0;
 * *which its CURRENCIES index */
static int currency_at(const U *u, int i, int *which) {
    for (int k = 0; k < N_CUR; k++)
        if (currency_k(u, i, k)) {
            if (which) *which = W.cur[k].v;
            return W.cur[k].w.n;
        }
    return 0;
}

/* whether a currency marker at u[i] ends u */
static int currency_to_end(const U *u, int i) {
    for (int k = 0; k < N_CUR; k++)
        if (i + W.cur[k].w.n == u->n && currency_k(u, i, k)) return 1;
    return 0;
}

/* u[i, j) stripped, as a new string (u freed) */
static U restrip(U *u, int i, int j) {
    strip(u, &i, &j);
    U o = u_slice(u, i, j);
    free(u->c);
    return o;
}

/* re.findall(_CURRENCY, u): the CURRENCIES index of each marker, at most max */
static int currencies(const U *u, int *out, int max) {
    int n = 0;
    for (int i = 0; i < u->n;) {
        int w, l = currency_at(u, i, &w);
        if (!l) { i++; continue; }
        if (n < max) out[n] = w;
        n++;
        i += l;
    }
    return n;
}

/* the decimal marks of the currencies u writes, as a bit set: 1 '.', 2 ',', 4 none */
static int currency_marks(const U *u) {
    int idx[256], n = currencies(u, idx, 256), set = 0;
    for (int i = 0; i < n && i < 256; i++) {
        const int m = CURRENCIES[idx[i]].mark;
        set |= m == '.' ? 1 : m == ',' ? 2 : m == 0 ? 4 : 0;
    }
    return set;
}

static int mark_bit(cp c) { return c == '.' ? 1 : 2; }

/* the one value of a set of marks, or -1 when it holds none or several: '.', ',' or 0 */
static int one_mark(int set) {
    return set == 1 ? '.' : set == 2 ? ',' : set == 4 ? 0 : -1;
}

int value_unit(const char *text, int n, char *out, int outlen) {
    init();
    U u = u_utf8(text, n);
    int i = 0, j = u.n, ok = 0;
    while (j > 0 && is_space(u.c[j - 1])) j--;
    (void)i;
    if (j > 0 && u.c[j - 1] == '%') { snprintf(out, (size_t)outlen, "%%"); ok = 1; }
    else {
        int idx[2], k = currencies(&u, idx, 2);
        if (k == 1) { snprintf(out, (size_t)outlen, "%s", CURRENCIES[idx[0]].name); ok = 1; }
    }
    free(u.c);
    return ok;
}

/* ------------------------------------------------------------------ the decimal mark */

static int nd(const U *u, int i) {   /* (?<![\d.,]) at i */
    return i == 0 || !(is_digit(u->c[i - 1]) || u->c[i - 1] == '.' || u->c[i - 1] == ',');
}

static int dotcomma_or_digit(const U *u, int i) { return i < u->n && (is_digit(u->c[i]) || u->c[i] == '.' || u->c[i] == ','); }

static int run(const U *u, int i) {   /* the digits from i */
    int k = i;
    while (k < u->n && is_digit(u->c[k])) k++;
    return k - i;
}

static int group_sep(cp c) { return c == ',' || c == '.' || c == ' ' || c == 0xA0 || c == 0x202F || c == '\'' || c == 0x2019; }

/* _GROUPED at i: \d{1,3}(?:([,. nbsp '’])\d{3})+(?!\1)([.,])\d+(?![\d.,]); its end, and its mark */
static int grouped_at(const U *u, int i, cp *mark) {
    if (!nd(u, i) || !is_digit(u->c[i])) return 0;
    const int r = run(u, i);
    if (r > 3) return 0;
    int pos[64], ng = 0;
    cp sep[64];
    for (int j = i + r; ng < 64 && j + 3 < u->n + 0 && group_sep(u->c[j]) && run(u, j + 1) >= 3; j += 4) {
        sep[ng] = u->c[j];
        pos[ng++] = j + 4;
    }
    for (int g = ng; g >= 1; g--) {
        const int j = pos[g - 1];
        if (j >= u->n || u->c[j] == sep[g - 1] || (u->c[j] != '.' && u->c[j] != ',')) continue;
        const int d = run(u, j + 1);
        if (!d || dotcomma_or_digit(u, j + 1 + d)) continue;
        *mark = u->c[j];
        return j + 1 + d;
    }
    return 0;
}

/* _SHORT at i: \d+([.,])\d{1,2}(?![\d.,]) */
static int short_at(const U *u, int i, cp *mark) {
    if (!nd(u, i) || !is_digit(u->c[i])) return 0;
    const int r = run(u, i), j = i + r;
    if (j >= u->n || (u->c[j] != '.' && u->c[j] != ',')) return 0;
    const int d = run(u, j + 1);
    if (d < 1 || d > 2 || dotcomma_or_digit(u, j + 1 + d)) return 0;
    *mark = u->c[j];
    return j + 1 + d;
}

/* _REPEATED at i: \d{1,3}(?:([.,])\d{3}){2,}(?![\d.,]) */
static int repeated_at(const U *u, int i, cp *mark) {
    if (!nd(u, i) || !is_digit(u->c[i])) return 0;
    const int r = run(u, i);
    if (r > 3) return 0;
    int j = i + r, g = 0;
    cp last = 0;
    while (j < u->n && (u->c[j] == '.' || u->c[j] == ',') && run(u, j + 1) >= 3) {
        if (run(u, j + 1) > 3) return 0;   /* the next group's lookahead fails, and fewer groups end on a mark */
        last = u->c[j];
        j += 4;
        g++;
    }
    if (g < 2 || dotcomma_or_digit(u, j)) return 0;
    *mark = last;
    return j;
}

/* the marks a matcher finds over u (finditer), as a bit set; flip: each match's other mark */
static int finds(const U *u, int (*at)(const U *, int, cp *), int flip) {
    int set = 0;
    for (int i = 0; i < u->n;) {
        cp m;
        const int e = at(u, i, &m);
        if (!e) { i++; continue; }
        set |= mark_bit(flip ? (m == '.' ? ',' : '.') : m);
        i = e;
    }
    return set;
}

/* _LOCALE over the folded context: each declared language's mark */
static int locale_marks(const U *u) {
    static const char *const keys[] = { "locale", "language", "lang" };
    static const char *const langs[] = { "en", "fr", "de", "es", "it", "pt", "nl", "pl", "ru", "sv", "ja", "zh", "ko" };
    int set = 0;
    for (int i = 0; i < u->n;) {
        int end = 0, code = -1;
        if (at_boundary(u, i) && i < u->n && is_word(u->c[i]))
            for (int k = 0; k < 3 && !end; k++) {
                if (!lit_at_s(u, i, keys[k])) continue;
                const int j0 = i + (int)strlen(keys[k]);
                for (int q1 = 1; q1 >= 0 && !end; q1--) {   /* ["']? greedy, then without */
                    int j = j0;
                    if (q1) { if (j < u->n && (u->c[j] == '"' || u->c[j] == '\'')) j++; else continue; }
                    while (j < u->n && is_space(u->c[j])) j++;
                    if (j >= u->n || (u->c[j] != '=' && u->c[j] != ':')) continue;
                    j++;
                    while (j < u->n && is_space(u->c[j])) j++;
                    for (int q2 = 1; q2 >= 0 && !end; q2--) {
                        int s = j;
                        if (q2) { if (s < u->n && (u->c[s] == '"' || u->c[s] == '\'')) s++; else continue; }
                        for (int l = 0; l < 13 && !end; l++) {
                            if (!lit_at_s(u, s, langs[l])) continue;
                            const int e = s + 2;
                            if (e + 2 < u->n && (u->c[e] == '-' || u->c[e] == '_') && u->c[e + 1] >= 'a' && u->c[e + 1] <= 'z' &&
                                u->c[e + 2] >= 'a' && u->c[e + 2] <= 'z' && at_boundary(u, e + 3)) { end = e + 3; code = l; }
                            else if (at_boundary(u, e)) { end = e; code = l; }
                        }
                    }
                }
            }
        if (!end) { i++; continue; }
        set |= code == 0 || code == 10 || code == 11 || code == 12 ? 1 : 2;
        i = end;
    }
    return set;
}

/* u without the markup declarations <?...?> */
static U no_declarations(const U *u) {
    U o = u_new(u->n);
    for (int i = 0; i < u->n;) {
        if (u->c[i] == '<' && i + 1 < u->n && u->c[i + 1] == '?') {
            int j = i + 2;
            while (j < u->n && u->c[j] != '>') j++;
            if (j < u->n && j - 1 >= i + 2 && u->c[j - 1] == '?') { i = j + 1; continue; }
        }
        o.c[o.n++] = u->c[i++];
    }
    return o;
}

/* _decimal_mark: '.', ',', 0 (amounts without one) or -1 (unsettled) */
static int decimal_mark(const U *written, const U *context) {
    int set = currency_marks(written);
    if (set) return one_mark(set);
    U c = no_declarations(context);
    set = finds(&c, grouped_at, 0) | finds(&c, short_at, 0) | finds(&c, repeated_at, 1);
    if (!set) set = currency_marks(context);
    if (!set) {
        U f = u_new(c.n);
        for (int i = 0; i < c.n; i++) f.c[f.n++] = lower(c.c[i]);
        set = locale_marks(&f);
        free(f.c);
    }
    free(c.c);
    return one_mark(set);
}

/* ------------------------------------------------------------------ numbers */

static int digits_only(const U *u, int i, int j) {
    for (int k = i; k < j; k++) if (!is_digit(u->c[k])) return 0;
    return j > i;
}

/* _digits: the number of t as plain digits and at most one point into out, 0 when unsettled */
static int plain_digits(const U *t, const U *written, const U *context, char *out) {
    if (!t->n || !is_digit(t->c[0])) return 0;
    for (int i = 0; i < t->n; i++) {
        const cp c = t->c[i];
        if (!(is_digit(c) || c == '.' || c == ',' || c == ' ' || c == '\'' || c == 0x2019)) return 0;
    }
    const int n = t->n;
    if (has(t, ' ') || has(t, '\'') || has(t, 0x2019)) {   /* a space or an apostrophe only groups */
        int i = run(t, 0);
        if (i < 1 || i > 3) return 0;
        int g = 0;
        while (i < n && (t->c[i] == ' ' || t->c[i] == '\'' || t->c[i] == 0x2019) && run(t, i + 1) == 3) { i += 4; g++; }
        if (!g) return 0;
        const int head = i;
        if (i < n) {
            if ((t->c[i] != '.' && t->c[i] != ',') || !digits_only(t, i + 1, n)) return 0;
        }
        U s = u_new(n);
        for (int k = 0; k < n; k++)
            if (!(k < head && (t->c[k] == ' ' || t->c[k] == '\'' || t->c[k] == 0x2019))) s.c[s.n++] = t->c[k];
        const int r = plain_digits(&s, written, context, out);
        free(s.c);
        return r;
    }
    const int dot = has(t, '.'), comma = has(t, ',');
    if (comma) {   /* India's lakh grouping, beside a rupee */
        int i = run(t, 0), ok = i >= 1 && i <= 2, pairs = 0;
        while (ok && i < n && t->c[i] == ',' && run(t, i + 1) == 2 && i + 3 < n && t->c[i + 3] == ',') { i += 3; pairs++; }
        ok = ok && pairs >= 1 && i < n && t->c[i] == ',' && run(t, i + 1) == 3;
        if (ok) {
            i += 4;
            ok = i == n || (t->c[i] == '.' && digits_only(t, i + 1, n));
        }
        if (ok) {
            U ctx = u_new(written->n + 1 + context->n);
            for (int k = 0; k < written->n; k++) ctx.c[ctx.n++] = lower(written->c[k]);
            ctx.c[ctx.n++] = '\n';
            for (int k = 0; k < context->n; k++) ctx.c[ctx.n++] = lower(context->c[k]);
            int rupee = 0;
            for (int k = 0; k < ctx.n && !rupee; k++)
                rupee = ctx.c[k] == 0x20B9 || lit_at_s(&ctx, k, "lakh") || lit_at_s(&ctx, k, "crore") ||
                        (at_boundary(&ctx, k) && lit_at_s(&ctx, k, "inr") && at_boundary(&ctx, k + 3)) ||
                        (at_boundary(&ctx, k) && lit_at_s(&ctx, k, "rs") && at_boundary(&ctx, k + 2));
            free(ctx.c);
            if (rupee) {
                int o = 0;
                for (int k = 0; k < n; k++) if (t->c[k] != ',') out[o++] = t->c[k] == '.' ? '.' : ascii_digit(t->c[k]);
                out[o] = 0;
                return 1;
            }
        }
    }
    if (dot && comma) {
        int last_dot = -1, last_comma = -1;
        for (int k = 0; k < n; k++) { if (t->c[k] == '.') last_dot = k; if (t->c[k] == ',') last_comma = k; }
        const cp point = last_dot > last_comma ? '.' : ',', group = point == '.' ? ',' : '.';
        int i = run(t, 0), g = 0;   /* \d{1,3}(?:G\d{3})+P\d+ */
        if (i < 1 || i > 3) return 0;
        while (i < n && t->c[i] == group && run(t, i + 1) == 3) { i += 4; g++; }
        if (!g || i >= n || t->c[i] != point || !digits_only(t, i + 1, n)) return 0;
        int o = 0;
        for (int k = 0; k < n; k++)
            if (t->c[k] != group) out[o++] = t->c[k] == point ? '.' : ascii_digit(t->c[k]);
        out[o] = 0;
        return 1;
    }
    if (!dot && !comma) {
        for (int k = 0; k < n; k++) out[k] = ascii_digit(t->c[k]);
        out[n] = 0;
        return 1;
    }
    const cp mark = dot ? '.' : ',';
    int parts = 1, len0 = -1, len1 = -1, all3 = 1, at = 0;
    for (int k = 0; k <= n; k++) {
        if (k < n && t->c[k] != mark) continue;
        const int l = k - at;
        if (!l) return 0;   /* an empty part */
        if (len0 < 0) len0 = l;
        else { if (len1 < 0) len1 = l; if (l != 3) all3 = 0; }
        if (k < n) parts++;
        at = k + 1;
    }
    const int point = decimal_mark(written, context);
    if (parts > 2 || (point != -1 && (cp)point != mark)) {   /* the mark groups: complete threes */
        if (len0 < 1 || len0 > 3 || !all3) return 0;
        int o = 0;
        for (int k = 0; k < n; k++) if (t->c[k] != mark) out[o++] = ascii_digit(t->c[k]);
        out[o] = 0;
        return 1;
    }
    if (point == -1 && len1 == 3 && len0 <= 3) return 0;   /* 1,250: a group or a decimal, unsettled */
    for (int k = 0; k < n; k++) out[k] = t->c[k] == mark ? '.' : ascii_digit(t->c[k]);
    out[n] = 0;
    return 1;
}

/* Python's repr of a float */
static void py_repr(double v, char *out, int outlen) {
    if (v == 0) { snprintf(out, (size_t)outlen, "%s", signbit(v) ? "-0.0" : "0.0"); return; }
    char e[40];
    int prec = 1;
    for (; prec <= 17; prec++) {
        snprintf(e, sizeof(e), "%.*e", prec - 1, v);
        if (strtod(e, NULL) == v) break;
    }
    char *ep = strchr(e, 'e');
    const int exp = atoi(ep + 1);
    *ep = 0;
    char dig[24];   /* the significant digits */
    int nd_ = 0;
    const int neg = e[0] == '-';
    for (const char *p = e + neg; *p; p++) if (*p >= '0' && *p <= '9') dig[nd_++] = *p;
    while (nd_ > 1 && dig[nd_ - 1] == '0') nd_--;
    dig[nd_] = 0;
    int o = 0;
    char s[64];
    if (neg) s[o++] = '-';
    if (exp >= -4 && exp < 16) {
        if (exp < 0) {
            s[o++] = '0';
            s[o++] = '.';
            for (int k = 0; k < -exp - 1; k++) s[o++] = '0';
            for (int k = 0; k < nd_; k++) s[o++] = dig[k];
        } else {
            for (int k = 0; k <= exp; k++) s[o++] = k < nd_ ? dig[k] : '0';
            s[o++] = '.';
            if (nd_ > exp + 1) for (int k = exp + 1; k < nd_; k++) s[o++] = dig[k];
            else s[o++] = '0';
        }
        s[o] = 0;
    } else {
        s[o++] = dig[0];
        if (nd_ > 1) { s[o++] = '.'; for (int k = 1; k < nd_; k++) s[o++] = dig[k]; }
        o += snprintf(s + o, sizeof(s) - (size_t)o, "e%c%02d", exp < 0 ? '-' : '+', exp < 0 ? -exp : exp);
    }
    snprintf(out, (size_t)outlen, "%s", s);
}

void value_repr(double v, char *out, int outlen) { py_repr(v, out, outlen); }

static int counted_at(const U *u) {   /* _COUNTED.search */
    static const char *const words[] = { "money", "price", "invoice", "revenue", "cost", "count", "quantity", "population",
                                         "people", "items", "units", "users", "downloads" };
    for (int i = 0; i < u->n; i++) {
        if (!at_boundary(u, i)) continue;
        for (int k = 0; k < 13; k++)
            if (lit_at_s(u, i, words[k]) && at_boundary(u, i + (int)strlen(words[k]))) return 1;
    }
    return 0;
}

int value_number(const char *text, int n, const char *context, int cn, const char *unit, char *out, int outlen) {
    init();
    U written = u_utf8(text, n), ctx = u_utf8(context ? context : "", context ? cn : 0);
    if (unit) {   /* a currency the question names settles the mark too */
        U un = u_lit(unit);
        int i = 0, j = un.n;
        strip(&un, &i, &j);
        U us = u_slice(&un, i, j);
        int w, l = currency_at(&us, 0, &w);
        if (l && l == us.n) {
            int cap = ctx.n;
            u_add(&ctx, '\n', &cap);
            for (int k = 0; k < un.n; k++) u_add(&ctx, un.c[k], &cap);
        }
        free(us.c);
        free(un.c);
    }
    /* the text: stripped, minus signs and narrow spaces plain, a percent sign off */
    U t = u_new(written.n);
    {
        int i = 0, j = written.n;
        strip(&written, &i, &j);
        for (int k = i; k < j; k++) {
            cp c = written.c[k];
            t.c[t.n++] = c == 0x2212 ? '-' : (c == 0xA0 || c == 0x202F) ? ' ' : c;
        }
        if (t.n && t.c[t.n - 1] == '%') t.n--;
        while (t.n && is_space(t.c[t.n - 1])) t.n--;
    }
    int ok = 0;
    const int negative = t.n >= 1 && t.c[0] == '(' && t.c[t.n - 1] == ')';
    if (negative) t = restrip(&t, 1, t.n - 1 < 1 ? 1 : t.n - 1);
    int currency = 0;
    cp sign = 0;
    for (int round = 0; round < 2; round++) {   /* one currency and one sign, in either order */
        if (!currency) {
            /* (CUR)\s*(.*) */
            for (int k = 0; k < N_CUR && !currency; k++) {
                if (!currency_k(&t, 0, k)) continue;
                int j = W.cur[k].w.n, nl = 0;
                while (j < t.n && is_space(t.c[j])) j++;
                for (int q = j; q < t.n; q++) nl |= t.c[q] == '\n';
                if (!nl) { t = restrip(&t, j, t.n); currency = 1; }
            }
            /* (.*?)\s*(CUR), the marker ending the text */
            for (int p = 0; !currency && p <= t.n; p++) {
                if (p > 0 && t.c[p - 1] == '\n') break;
                int j = p;
                while (j < t.n && is_space(t.c[j])) j++;
                if (currency_to_end(&t, j)) { t = restrip(&t, 0, p); currency = 1; }
            }
        }
        if (!sign && t.n && (t.c[0] == '-' || t.c[0] == '+')) {
            sign = t.c[0];
            t = restrip(&t, 1, t.n);
        }
    }
    int lo = 0, hi = t.n;
    if (negative && sign) goto done;
    int zeros = 0;
    {
        /* a scale word at the end: \s*(WORD)\.?$, the leftmost match */
        int found = -1;
        for (int s = lo; s < hi && found < 0; s++) {
            int j = s;
            while (j < hi && is_space(t.c[j])) j++;
            U sub = { t.c, hi };
            for (int k = 0; k < N_SCALE; k++) {
                const Word *w = &W.scale[k];
                if (!lit_at(&sub, j, &w->w)) continue;
                const int e = j + w->w.n;
                if (e == hi || (e == hi - 1 && t.c[hi - 1] == '.')) {
                    zeros = SCALE_WORDS[w->v].zeros;
                    /* German "Billion" is 10^12: left out */
                    if (w->v == 24 && t.c[j] == 'B' && t.c[j + 1] == 'i' && t.c[j + 2] == 'l') {
                        int exact = 1;
                        const char *b = "Billion";
                        for (int q = 0; q < 7; q++) exact &= t.c[j + q] == (cp)b[q];
                        if (exact) zeros = -1;
                    }
                    found = s;
                    break;
                }
            }
        }
        if (found >= 0) hi = found;
        else if (hi - lo >= 2) {   /* an attached k, M, B: a magnitude only beside money or a count */
            int sl = 0;
            if (hi - lo >= 3 && lower(t.c[hi - 2]) == 'b' && lower(t.c[hi - 1]) == 'n' && is_digit(t.c[hi - 3])) sl = 2;
            else if (is_digit(t.c[hi - 2])) {
                const cp c = lower(t.c[hi - 1]);
                if (c == 'k' || c == 'm' || c == 'b') sl = 1;
            }
            if (sl) {
                U both = u_new(written.n + 1 + ctx.n);
                for (int k = 0; k < written.n; k++) both.c[both.n++] = written.c[k];
                both.c[both.n++] = '\n';
                for (int k = 0; k < ctx.n; k++) both.c[both.n++] = ctx.c[k];
                int idx[1];
                const int money = currencies(&both, idx, 1) > 0;
                free(both.c);
                if (!money && !counted_at(&ctx)) goto done;
                const cp c = lower(t.c[hi - sl]);
                zeros = c == 'k' ? 3 : c == 'm' ? 6 : 9;
                hi -= sl;
            }
        }
    }
    if (zeros < 0) goto done;
    {
        U body = u_slice(&t, lo, hi);
        char dg[512];
        if (body.n >= 500 || !plain_digits(&body, &written, &ctx, dg)) { free(body.c); goto done; }
        free(body.c);
        /* sign and digits times 10^zeros, exactly */
        char ip[600], fp[600];
        const char *dot = strchr(dg, '.');
        int il = dot ? (int)(dot - dg) : (int)strlen(dg);
        memcpy(ip, dg, (size_t)il);
        ip[il] = 0;
        snprintf(fp, sizeof(fp), "%s", dot ? dot + 1 : "");
        int fl = (int)strlen(fp);
        for (int z = 0; z < zeros; z++) { ip[il++] = z < fl ? fp[z] : '0'; }
        ip[il] = 0;
        if (zeros) { if (zeros < fl) memmove(fp, fp + zeros, (size_t)(fl - zeros + 1)); else fp[0] = 0; }
        fl = (int)strlen(fp);
        {   /* Decimal's context: 28 significant digits, rounded half to even */
            char d[1300];
            const char *ipz = ip;
            while (*ipz == '0' && ipz[1]) ipz++;
            int point = strcmp(ipz, "0") ? (int)strlen(ipz) : 0;
            snprintf(d, sizeof(d), "%s%s", point ? ipz : "", fp);
            int dn = (int)strlen(d), lead = 0;
            while (lead < dn && d[lead] == '0') lead++;
            memmove(d, d + lead, (size_t)(dn - lead + 1));
            dn -= lead;
            point -= point ? 0 : lead;
            if (dn > 28) {
                int up = d[28] > '5' || (d[28] == '5' && (strspn(d + 29, "0") != strlen(d + 29) || (d[27] - '0') % 2));
                d[28] = 0;
                dn = 28;
                for (int k = 27; up && k >= 0; k--) {
                    if (d[k] == '9') d[k] = '0';
                    else { d[k]++; up = 0; }
                }
                if (up) { memmove(d + 1, d, 29); d[0] = '1'; point++; }
                if (point >= dn) {
                    for (int k = 0; k < point; k++) ip[k] = k < dn ? d[k] : '0';
                    ip[point] = 0;
                    fp[0] = 0;
                } else if (point <= 0) {
                    snprintf(ip, sizeof(ip), "0");
                    int o = 0;
                    for (int k = 0; k < -point; k++) fp[o++] = '0';
                    memcpy(fp + o, d, (size_t)dn + 1);
                } else {
                    memcpy(ip, d, (size_t)point);
                    ip[point] = 0;
                    memcpy(fp, d + point, (size_t)(dn - point) + 1);
                }
                fl = (int)strlen(fp);
            }
        }
        int integral = 1;
        for (int k = 0; k < fl; k++) integral &= fp[k] == '0';
        const char *ipn = ip;
        while (*ipn == '0' && ipn[1]) ipn++;
        const int neg = negative || sign == '-';
        if (integral) {
            const int zero = !strcmp(ipn, "0");
            snprintf(out, (size_t)outlen, "%s%s", neg && !zero ? "-" : "", ipn);
        } else {
            char num[1300];
            snprintf(num, sizeof(num), "%s%s.%s", neg ? "-" : "", ipn, fp);
            const double v = strtod(num, NULL);
            if (!isfinite(v)) goto done;
            py_repr(v, out, outlen);
        }
        ok = 1;
    }
done:
    free(written.c);
    free(ctx.c);
    free(t.c);
    return ok;
}

/* ------------------------------------------------------------------ dates */

/* _fold: case folded, compatibility-decomposed, accents dropped */
static U fold(const U *u) {
    int cap = u->n + 8;
    U o = u_new(cap);
    for (int i = 0; i < u->n; i++) {
        cp c = u->c[i];
        if (c >= 0x300 && c <= 0x36F) continue;   /* combining marks */
        if (c == 0xDF) { u_add(&o, 's', &cap); u_add(&o, 's', &cap); continue; }
        if (c == 0x130) { u_add(&o, 'i', &cap); continue; }
        if (c >= 0xFF01 && c <= 0xFF5E) c -= 0xFEE0;   /* full-width forms */
        if (c == 0xA0 || c == 0x202F || (c >= 0x2000 && c <= 0x200A) || c == 0x3000) c = ' ';
        c = lower(c);
        if (c == 0xAA) c = 'a';
        else if (c == 0xBA) c = 'o';
        else if (c == 0xB2) c = '2';
        else if (c == 0xB3) c = '3';
        else if (c == 0xB9) c = '1';
        else if (c >= 0xE0 && c <= 0xFF) {   /* the letters of Latin-1 and Latin Extended-A that decompose; _ none */
            static const char lat1[] = "aaaaaa_ceeeeiiii_nooooo__uuuuy_y";
            const char b = lat1[c - 0xE0];
            if (b != '_') c = (cp)b;
        } else if (c >= 0x100 && c <= 0x17F) {
            static const char extA[] =
                "aaaaaa" "cccccccc" "dd" "__" "eeeeeeeeee" "gggggggg" "hh" "__" "iiiiiiiii" "_" "__" "jj" "kk" "_"
                "llllll" "__" "__" "nnnnnn" "_" "__" "oooooo" "__" "rrrrrr" "ssssssss" "tttt" "__" "uuuuuuuuuuuu" "ww"
                "yyy" "zzzzzz" "s";
            const char b = extA[c - 0x100];
            if (b != '_') c = (cp)b;
        } else if (c == 0x451) c = 0x435;   /* ё */
        else if (c == 0x439) c = 0x438;     /* й */
        u_add(&o, c, &cap);
    }
    return o;
}

static int valid_date(int y, int m, int d) {
    static const int days[12] = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
    if (y < 1 || y > 9999 || m < 1 || m > 12 || d < 1) return 0;
    const int leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    return d <= days[m - 1] + (m == 2 && leap);
}

static int num(const U *u, int i, int j) {
    int v = 0;
    for (int k = i; k < j; k++) v = v * 10 + digit_val(u->c[k]);
    return v;
}

/* NUMERIC_DATE at i: (\d{1,4})([/.-])(\d{1,2})\2(\d{2,4})(?!\d); g[0..5] the groups' bounds */
static int numeric_at(const U *u, int i, int g[6]) {
    if (i > 0 && is_digit(u->c[i - 1])) return 0;
    const int a = run(u, i);
    if (a < 1 || a > 4) return 0;
    int j = i + a;
    if (j >= u->n || (u->c[j] != '/' && u->c[j] != '.' && u->c[j] != '-')) return 0;
    const cp sep = u->c[j];
    const int b = run(u, j + 1);
    if (b < 1 || b > 2) return 0;
    const int k = j + 1 + b;
    if (k >= u->n || u->c[k] != sep) return 0;
    const int c = run(u, k + 1);
    if (c < 2 || c > 4) return 0;
    g[0] = i; g[1] = i + a; g[2] = j + 1; g[3] = k; g[4] = k + 1; g[5] = k + 1 + c;
    return g[5];
}

typedef struct {
    const U *ctx;
    U folded; int have_folded;
    int order; int have_order;   /* 'd' (dmy), 'm' (mdy), 0 unsettled */
} DateCtx;

static const U *dc_folded(DateCtx *d) {
    if (!d->have_folded) { d->folded = fold(d->ctx); d->have_folded = 1; }
    return &d->folded;
}

/* one of the words (space-separated, ASCII) at u[i]: the length of each that matches, longest
 * options tried as listed; calls next for each until it succeeds */
static int alt_at(const U *u, int i, const char *list, int (*next)(const U *, int, void *), void *arg) {
    for (const char *p = list; *p;) {
        const char *e = strchr(p, ' ');
        const int l = e ? (int)(e - p) : (int)strlen(p);
        char w[16];
        memcpy(w, p, (size_t)l);
        w[l] = 0;
        if (lit_at_s(u, i, w)) {
            const int r = next(u, i + l, arg);
            if (r) return r;
        }
        p += l;
        while (*p == ' ') p++;
    }
    return 0;
}

static int sep_then(const U *u, int i, const char *list, int (*next)(const U *, int, void *), void *arg) {
    while (i < u->n && is_space(u->c[i])) i++;
    if (i >= u->n || (u->c[i] != '/' && u->c[i] != '.' && u->c[i] != '-')) return 0;
    i++;
    while (i < u->n && is_space(u->c[i])) i++;
    return alt_at(u, i, list, next, arg);
}

static const char *const F_DAY = "dd d jj j tt t gg g day jour tag dia giorno";
static const char *const F_MONTH = "mm m month mois monat mes mese";
static const char *const F_YEAR = "yyyy yy aaaa aa jjjj jj year annee jahr ano anno";

static int f_end(const U *u, int i, void *arg) { (void)arg; return at_boundary(u, i) ? i : 0; }
static int f_year(const U *u, int i, void *arg) { return sep_then(u, i, F_YEAR, f_end, arg); }
static int f_month(const U *u, int i, void *arg) { return sep_then(u, i, F_MONTH, f_year, arg); }
static int f_day2(const U *u, int i, void *arg) { return sep_then(u, i, F_DAY, f_year, arg); }

/* date_order: 'd', 'm' or 0 */
static int date_order(DateCtx *d) {
    if (d->have_order) return d->order;
    d->have_order = 1;
    const U *f = dc_folded(d);
    int explicit_ = 0;   /* bits: 1 dmy, 2 mdy */
    for (int i = 0; i < f->n; i++) {
        if (!at_boundary(f, i) || !is_word(f->c[i])) continue;
        if (alt_at(f, i, F_DAY, f_month, NULL)) explicit_ |= 1;
        if (alt_at(f, i, F_MONTH, f_day2, NULL)) explicit_ |= 2;
    }
    if (explicit_) return d->order = explicit_ == 1 ? 'd' : explicit_ == 2 ? 'm' : 0;
    /* a declared locale */
    static const char *const keys[] = { "locale", "language", "lang", "langue", "sprache", "idioma", "lingua" };
    int locales = 0;
    for (int i = 0; i < f->n;) {
        int end = 0, mdy = 0;
        if (at_boundary(f, i) && is_word(f->c[i]))
            for (int k = 0; k < 7 && !end; k++) {
                if (!lit_at_s(f, i, keys[k])) continue;
                const int j0 = i + (int)strlen(keys[k]);
                for (int q1 = 1; q1 >= 0 && !end; q1--) {
                    int j = j0;
                    if (q1) { if (j < f->n && (f->c[j] == '"' || f->c[j] == '\'')) j++; else continue; }
                    while (j < f->n && is_space(f->c[j])) j++;
                    if (j >= f->n || (f->c[j] != '=' && f->c[j] != ':')) continue;
                    j++;
                    while (j < f->n && is_space(f->c[j])) j++;
                    for (int q2 = 1; q2 >= 0 && !end; q2--) {
                        int s = j;
                        if (q2) { if (s < f->n && (f->c[s] == '"' || f->c[s] == '\'')) s++; else continue; }
                        static const char *const langs[] = { "en", "fr", "de", "es", "it" };
                        static const char *const regions[5][4] = { { "us", "gb", "au", "ca" }, { "fr" }, { "de" }, { "es" }, { "it" } };
                        for (int l = 0; l < 5 && !end; l++) {
                            if (!lit_at_s(f, s, langs[l])) continue;
                            const int e = s + 2;
                            if (e + 2 < f->n && (f->c[e] == '-' || f->c[e] == '_'))
                                for (int r = 0; r < 4 && regions[l][r] && !end; r++)
                                    if (lit_at_s(f, e + 1, regions[l][r]) && at_boundary(f, e + 3)) {
                                        end = e + 3;
                                        mdy = l == 0 && r == 0;
                                    }
                            if (!end && at_boundary(f, e)) { end = e; mdy = l == 0; }
                        }
                    }
                }
            }
        if (!end) { i++; continue; }
        locales |= mdy ? 2 : 1;
        i = end;
    }
    if (locales) return d->order = locales == 1 ? 'd' : locales == 2 ? 'm' : 0;
    /* the state's other numeric dates that only one order reads */
    int orders = 0;
    const U *c = d->ctx;
    for (int i = 0; i < c->n;) {
        int g[6];
        const int e = numeric_at(c, i, g);
        if (!e) { i++; continue; }
        i = e;
        const int a = num(c, g[0], g[1]), b = num(c, g[2], g[3]), year = num(c, g[4], g[5]);
        if (g[5] - g[4] != 4 || a > 31 || b > 31 || a < 1 || b < 1) continue;
        if (valid_date(year, b, a) && (a > 12) != (b > 12)) orders |= 1;
        if (valid_date(year, a, b) && (a > 12) != (b > 12)) orders |= 2;
    }
    return d->order = orders == 1 ? 'd' : orders == 2 ? 'm' : 0;
}

static int parse_date(const U *t, DateCtx *d, char *out, int outlen, int *ambiguous);

/* WORD_DATE at i over the folded context: its end, or 0 */
static int month_word_at(const U *u, int i, int *ends, int max) {   /* each month alternative that matches, longest first */
    int n = 0;
    for (int k = 0; k < W.n_month && n < max; k++) if (lit_at(u, i, &W.month_re[k].w)) ends[n++] = i + W.month_re[k].w.n;
    return n;
}

static int de_space(const U *u, int i) {   /* (?:de\s+)? taken: its end, else -1 */
    if (i + 2 < u->n && u->c[i] == 'd' && u->c[i + 1] == 'e' && is_space(u->c[i + 2])) {
        int j = i + 2;
        while (j < u->n && is_space(u->c[j])) j++;
        return j;
    }
    return -1;
}

static int year4_end(const U *u, int i) {   /* \d{4}\b */
    if (run(u, i) < 4) return 0;
    return at_boundary(u, i + 4) ? i + 4 : 0;
}

static int word_date_at(const U *u, int i) {
    if (!at_boundary(u, i)) return 0;
    /* \d{1,2}\w*[ .]+(?:de\s+)?MONTH[ ,.]+(?:de\s+)?\d{4} */
    if (is_digit(u->c[i])) {
        int j = i;
        while (j < u->n && is_word(u->c[j])) j++;
        const int sp = j;
        while (j < u->n && (u->c[j] == ' ' || u->c[j] == '.')) j++;
        if (j > sp) {
            int starts[2] = { de_space(u, j), j };
            for (int s = 0; s < 2; s++) {
                if (starts[s] < 0) continue;
                int ends[64], ne = month_word_at(u, starts[s], ends, 64);
                for (int k = 0; k < ne; k++) {
                    int m = ends[k];
                    const int m0 = m;
                    while (m < u->n && (u->c[m] == ' ' || u->c[m] == ',' || u->c[m] == '.')) m++;
                    if (m == m0) continue;
                    const int ds = de_space(u, m);
                    int e;
                    if (ds >= 0 && (e = year4_end(u, ds))) return e;
                    if ((e = year4_end(u, m))) return e;
                }
            }
        }
    }
    /* MONTH[ .]+\d{1,2}\w*[ ,.]+\d{4} */
    int ends[64], ne = month_word_at(u, i, ends, 64);
    for (int k = 0; k < ne; k++) {
        int j = ends[k];
        const int j0 = j;
        while (j < u->n && (u->c[j] == ' ' || u->c[j] == '.')) j++;
        if (j == j0 || !is_digit(u->c[j])) continue;
        while (j < u->n && is_word(u->c[j])) j++;
        const int s0 = j;
        while (j < u->n && (u->c[j] == ' ' || u->c[j] == ',' || u->c[j] == '.')) j++;
        if (j == s0) continue;
        const int e = year4_end(u, j);
        if (e) return e;
    }
    return 0;
}

static int iso_date(int y, int m, int dd, char *out, int outlen) {
    if (!valid_date(y, m, dd)) return 0;
    /* the ranges spelled out (valid_date checked them) so that gcc sees the 10 characters */
    snprintf(out, (size_t)outlen, "%04u-%02u-%02u", (unsigned)y % 10000u, (unsigned)m % 100u, (unsigned)dd % 100u);
    return 1;
}

/* the candidates' one valid date (out), 0 with *ambiguous when two read */
static int candidates(int year, int a, int b, int order, char *out, int outlen, int *ambiguous) {
    char v1[16] = "", v2[16] = "";
    const int dmy = order != 'm', mdy = order != 'd';
    const int o1 = dmy && iso_date(year, b, a, v1, sizeof(v1)), o2 = mdy && iso_date(year, a, b, v2, sizeof(v2));
    if (o1 && o2 && strcmp(v1, v2)) { *ambiguous = 1; return 0; }
    if (o1 || o2) { snprintf(out, (size_t)outlen, "%s", o1 ? v1 : v2); return 1; }
    return 0;
}

static int is_weekday(const U *w) {
    for (int i = 0; i < W.n_weekday; i++) if (u_eq(&W.weekday[i].w, w)) return 1;
    return 0;
}

/* a time: \d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})? over u[i, n) entirely, as ISO */
static int clock_iso(const U *u, int i, char *out, int outlen) {
    const int n = u->n;
    int h = run(u, i);
    if (h < 1 || h > 2) return 0;
    const int hh = num(u, i, i + h);
    int j = i + h;
    if (j >= n || u->c[j] != ':' || run(u, j + 1) < 2) return 0;
    const int mm = num(u, j + 1, j + 3);
    j += 3;
    int ss = 0, us = 0, has_s = 0;
    if (j < n && u->c[j] == ':' && run(u, j + 1) >= 2) {
        const int k = j + 3;
        if (k == n || u->c[k] == '.' || u->c[k] == 'Z' || u->c[k] == '+' || u->c[k] == '-') {
            ss = num(u, j + 1, k);
            has_s = 1;
            j = k;
            if (j < n && u->c[j] == '.') {
                const int f = run(u, j + 1);
                if (!f) return 0;
                char frac[7] = "000000";
                for (int q = 0; q < f && q < 6; q++) frac[q] = (char)u->c[j + 1 + q];
                if (f > 6 || (f != 3 && f != 6 && 0)) { /* fromisoformat reads any length, cut to microseconds */ }
                us = atoi(frac);
                j += 1 + f;
            }
        }
    }
    (void)has_s;
    char tz[32] = "";
    if (j < n && u->c[j] == 'Z') { snprintf(tz, sizeof(tz), "+00:00"); j++; }
    else if (j < n && (u->c[j] == '+' || u->c[j] == '-')) {
        if (run(u, j + 1) != 2 || j + 3 >= n || u->c[j + 3] != ':' || run(u, j + 4) != 2) return 0;
        const int th = num(u, j + 1, j + 3), tm = num(u, j + 4, j + 6);
        if (th > 23 || tm > 59) return -1;
        snprintf(tz, sizeof(tz), "%c%02d:%02d", (char)u->c[j], th, tm);
        j += 6;
    }
    if (j != n) return 0;
    if (hh > 23 || mm > 59 || ss > 59) return -1;
    if (us) snprintf(out, (size_t)outlen, "%02d:%02d:%02d.%06d%s", hh, mm, ss, us, tz);
    else snprintf(out, (size_t)outlen, "%02d:%02d:%02d%s", hh, mm, ss, tz);
    return 1;
}

static int parse_date(const U *t0, DateCtx *d, char *out, int outlen, int *ambiguous) {
    *ambiguous = 0;
    int lo = 0, hi = t0->n;
    strip(t0, &lo, &hi);
    if (lo >= hi) return 0;
    U t = u_slice(t0, lo, hi);
    int ok = 0;
    /* an explicitly written time and time zone: (.+?)[T\s]+(time) */
    for (int p = 1; p < t.n; p++) {
        if (t.c[p - 1] == '\n') break;
        if (!(t.c[p] == 'T' || is_space(t.c[p]))) continue;
        int j = p;
        while (j < t.n && (t.c[j] == 'T' || is_space(t.c[j]))) j++;
        char clock[64];
        U rest = { t.c, t.n };
        const int r = clock_iso(&rest, j, clock, sizeof(clock));
        if (!r) continue;
        U head = u_slice(&t, 0, p);
        char date[40];
        int amb;
        const int got = parse_date(&head, d, date, sizeof(date), &amb);
        free(head.c);
        if (!got) { *ambiguous = amb; goto done; }
        if (r < 0 || strchr(date, 'T')) goto done;
        snprintf(out, (size_t)outlen, "%sT%s", date, clock);
        ok = 1;
        goto done;
    }
    int g[6];
    if (numeric_at(&t, 0, g) == t.n) {
        const int a = num(&t, g[0], g[1]), b = num(&t, g[2], g[3]), c = num(&t, g[4], g[5]);
        if (g[1] - g[0] == 4) { ok = iso_date(a, b, c, out, outlen); goto done; }
        if (g[5] - g[4] == 4) { ok = candidates(c, a, b, date_order(d), out, outlen, ambiguous); goto done; }
        if (g[5] - g[4] != 2) goto done;
        /* a century is never invented: another unambiguous complete date must establish it */
        int centuries[64], nc = 0;
        const U *ctx = d->ctx;
        for (int pass = 0; pass < 2; pass++) {
            const U *src = pass ? dc_folded(d) : ctx;
            for (int i = 0; i < src->n;) {
                int e, h[6];
                if (pass == 0) {
                    e = numeric_at(src, i, h);
                    if (e && !(h[1] - h[0] == 4 || h[5] - h[4] == 4)) { i = e; continue; }
                } else e = word_date_at(src, i);
                if (!e) { i++; continue; }
                U cand = u_slice(src, i, e);
                char v[40];
                int amb;
                if (parse_date(&cand, d, v, sizeof(v), &amb) && !amb) {
                    const int cent = atoi(v) / 100 * 100;
                    int seen = 0;
                    for (int k = 0; k < nc; k++) seen |= centuries[k] == cent;
                    if (!seen && nc < 64) centuries[nc++] = cent;
                }
                free(cand.c);
                i = e;
            }
        }
        if (nc != 1) goto done;
        ok = candidates(centuries[0] + c, a, b, date_order(d), out, outlen, ambiguous);
        goto done;
    }
    {   /* 2026年10月20日 */
        int i = 0, parts[3][2], np = 0;
        static const cp marks[3][2] = { { 0x5E74, 0xB144 }, { 0x6708, 0xC6D4 }, { 0x65E5, 0xC77C } };
        for (; np < 3; np++) {
            const int r = run(&t, i);
            if (np == 0 ? r != 4 : (r < 1 || r > 2)) break;
            parts[np][0] = i;
            parts[np][1] = i + r;
            i += r;
            while (i < t.n && is_space(t.c[i])) i++;
            if (i >= t.n || (t.c[i] != marks[np][0] && t.c[i] != marks[np][1])) break;
            i++;
            if (np < 2) while (i < t.n && is_space(t.c[i])) i++;
        }
        if (np == 3 && i == t.n) {
            ok = iso_date(num(&t, parts[0][0], parts[0][1]), num(&t, parts[1][0], parts[1][1]),
                          num(&t, parts[2][0], parts[2][1]), out, outlen);
            goto done;
        }
    }
    {   /* words: 20 octobre 2026, Tue, 20 Oct 2026, October 20th, 2026 */
        U f = fold(&t);
        int cap = f.n + 8;
        U w = u_new(cap);
        for (int i = 0; i < f.n; i++) {
            /* (?<=\d)(?:st|nd|rd|th|er)\b removed */
            if (i > 0 && is_digit(f.c[i - 1]) && i + 1 < f.n) {
                static const char *const ord[] = { "st", "nd", "rd", "th", "er" };
                int cut = 0;
                for (int k = 0; k < 5 && !cut; k++)
                    if (f.c[i] == (cp)ord[k][0] && f.c[i + 1] == (cp)ord[k][1] && at_boundary(&f, i + 2)) cut = 2;
                if (cut) { i += cut - 1; continue; }
            }
            u_add(&w, f.c[i], &cap);
        }
        free(f.c);
        f = w;
        cap = f.n + 8;
        w = u_new(cap);
        for (int i = 0; i < f.n; i++) {   /* (?<=\d)\.?(?:o|a|°)\b removed */
            if (i > 0 && is_digit(f.c[i - 1])) {
                int j = i;
                if (j < f.n && f.c[j] == '.') j++;
                if (j < f.n && (f.c[j] == 'o' || f.c[j] == 'a' || f.c[j] == 0xB0) && at_boundary(&f, j + 1)) { i = j; continue; }
                if (j != i && j < f.n) { /* without the point */ }
            }
            u_add(&w, f.c[i], &cap);
        }
        free(f.c);
        f = w;
        cap = f.n + 8;
        w = u_new(cap);
        for (int i = 0; i < f.n; i++) {   /* \b(?:de|of|the|le|el|il|den)\b -> " " */
            static const char *const filler[] = { "de", "of", "the", "le", "el", "il", "den" };
            int cut = 0;
            if (at_boundary(&f, i))
                for (int k = 0; k < 7 && !cut; k++) {
                    const int l = (int)strlen(filler[k]);
                    if (lit_at_s(&f, i, filler[k]) && at_boundary(&f, i + l)) cut = l;
                }
            if (cut) { u_add(&w, ' ', &cap); i += cut - 1; continue; }
            u_add(&w, f.c[i] == ',' || f.c[i] == '.' ? ' ' : f.c[i], &cap);
        }
        free(f.c);
        /* split on white space */
        int ws[8][2], nw = 0;
        for (int i = 0; i < w.n;) {
            while (i < w.n && is_space(w.c[i])) i++;
            if (i >= w.n) break;
            const int s = i;
            while (i < w.n && !is_space(w.c[i])) i++;
            if (nw < 8) { ws[nw][0] = s; ws[nw][1] = i; }
            nw++;
        }
        int first = 0;
        if (nw >= 1 && nw <= 8) {
            int e = ws[0][1];
            U feira = u_lit("-feira");
            if (e - ws[0][0] >= feira.n) {
                int m = 1;
                for (int k = 0; k < feira.n; k++) m &= w.c[e - feira.n + k] == feira.c[k];
                if (m) e -= feira.n;
            }
            free(feira.c);
            U w0 = u_slice(&w, ws[0][0], e);
            if (is_weekday(&w0)) first = 1;
            free(w0.c);
        }
        if (nw - first == 3) {
            U a = u_slice(&w, ws[first][0], ws[first][1]), b = u_slice(&w, ws[first + 1][0], ws[first + 1][1]),
              c = u_slice(&w, ws[first + 2][0], ws[first + 2][1]);
            int month = 0;
            const U *day = NULL, *year = &c;
            if ((month = month_of(&a))) day = &b;
            else if ((month = month_of(&b))) day = &a;
            if (month && digits_only(day, 0, day->n) && digits_only(year, 0, year->n) && year->n == 4 && day->n <= 9)
                ok = iso_date(num(year, 0, 4), month, num(day, 0, day->n), out, outlen);
            free(a.c);
            free(b.c);
            free(c.c);
        }
        free(w.c);
    }
done:
    free(t.c);
    return ok;
}

int value_date(const char *text, int n, const char *context, int cn, char *out, int outlen, int *ambiguous) {
    init();
    U t = u_utf8(text, n), c = u_utf8(context ? context : "", context ? cn : 0);
    DateCtx d = { &c, { 0 }, 0, 0, 0 };
    *ambiguous = 0;
    const int ok = parse_date(&t, &d, out, outlen, ambiguous);
    if (d.have_folded) free(d.folded.c);
    free(t.c);
    free(c.c);
    return ok;
}
