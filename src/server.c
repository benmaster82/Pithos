/* server.c - minimal HTTP/1.1 server with an OpenAI-compatible API and the web chat UI.
 *
 * One request at a time runs on the model (an engine lock); every connection has its own
 * thread so the UI, /health and queued requests are served while a generation is running.
 * Prompts reuse the longest cached prefix (pcache): in a multi-turn chat only the new
 * message is processed. After each answer the context is rewritten in the form the chat
 * template gives to past turns (reasoning removed), while the client is reading. */
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
typedef SOCKET sock_t;
#define BAD_SOCK INVALID_SOCKET
#define sock_close closesocket
#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
#endif
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
typedef int sock_t;
#define BAD_SOCK (-1)
#define sock_close close
#endif

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "json.h"
#include "decide.h"
#include "platform.h"
#include "server.h"
#include "audio.h"
#include "mp3.h"
#include "speech.h"
#include "webui_html.h"
#include "talk_html.h"
#include "decide_html.h"

#define MAX_HEADER (64 * 1024)
#define MAX_BODY (64 * 1024 * 1024)
#define PREFILL_PIECE 128
#define MAX_STOPS 8

typedef struct {
    ServerConfig cfg;
    Model *m;
    Context *ctx;
    Tokenizer *tk;
    PCache *pc;
    PithosLock *lock;
    int t_im_end, t_eot, t_eos, t_think_end, t_tc_start, t_tc_end;
    int lfm3;                   /* LFM3 template: XML tool calls, <tools> block, <think></think> on past turns */
    int qwen;                   /* Qwen3.5 / 3.6 template (render_chat_qwen), XML tool calls as LFM3; Qwen4 too */
    int qwen4;                  /* Qwen4's template (render_chat_qwen4) */
    int minicpm;                /* MiniCPM5's template (render_chat_minicpm), its own XML tool calls */
    int reasons;                /* template_reasons: 0 for LFM3-Audio and dense LFM2.5 (no think tags) */
    int selfthink;              /* dense LFM2.5: plain prompt, the model may open <think> itself */
    int omni;                   /* template_omni: LFM3-Omni */
    int t_audio, t_think_start, t_audio_out, t_text_end, t_mixed_start, t_audio_start, t_image, t_video;
    /* Inkling 2: its blocks' header, content kinds and end (render_chat_inkling, on_token) */
    int ik, t_ik_head, t_ik_think, t_ik_text, t_ik_tool, t_ik_end;
    /* Media of the request being rendered, under the lock (media_begin / media_end): render_content
     * turns input_audio parts into clips, image_url parts into pictures and video parts into pairs
     * of frames (LFM3-Omni), and toks_text each placeholder (<|audio|>, <|image|>, <|video|>) into
     * its item's token ids -1, -2... (ctx_set_embeds); prompts with them are not reused (the ids
     * repeat). Only the thread serving that request (t_collect) does so: /tokenize and
     * /apply-template run without the lock. */
    struct Media { int kind; float *pcm; int n; Image a, b; int rw, rh, ntok; } *clip;
    int n_clips, cap_clips, clip_used, clip_ids;
    char clip_err[160];
    float *emb;
    uint64_t rng;
    volatile int busy;
    char *ui;
    int ui_len;
} Server;

static Server S;
static PITHOS_THREAD_LOCAL int t_collect;   /* this thread renders a request with media (media_begin) */

enum { MEDIA_AUDIO, MEDIA_PICTURE, MEDIA_PAIR };
#define CHAT_MAX_FRAMES 384                     /* LFM3-Omni's video processor */
static PITHOS_THREAD_LOCAL int t_voice;     /* this thread renders a request answered in speech (handle_chat) */
static PITHOS_THREAD_LOCAL const char *t_effort;   /* Inkling: the thinking effort level of the request being rendered */
static PITHOS_THREAD_LOCAL int t_first_user;      /* render_chat: where the first user message starts (0: none) */

/* ------------------------------------------------------------------ connection */

typedef struct {
    sock_t s;
    int dead, closed;
    char peer[64];
    /* in-process client (server_local_chat): the response goes to sink instead of a socket */
    void (*sink)(void *u, const char *s, int n);
    void *sink_u;
    volatile int *stop;
} Conn;

static int conn_send(Conn *c, const char *p, int n) {
    if (n < 0) n = (int)strlen(p);
    if (c->sink) {
        c->sink(c->sink_u, p, n);
        return 1;
    }
    while (n > 0 && !c->dead) {
        int k = (int)send(c->s, p, n, 0);
        if (k <= 0) { c->dead = 1; break; }
        p += k;
        n -= k;
    }
    return !c->dead;
}

/* Non-blocking check: has the client closed the connection? */
static int conn_gone(Conn *c) {
    if (c->dead) return 1;
    if (c->sink) return c->stop && *c->stop;
    fd_set rs;
    FD_ZERO(&rs);
    FD_SET(c->s, &rs);
    struct timeval tv = { 0, 0 };
    if (select((int)c->s + 1, &rs, NULL, NULL, &tv) > 0) {
        char b;
        if (recv(c->s, &b, 1, MSG_PEEK) <= 0) c->dead = 1;
    }
    return c->dead;
}

static void set_recv_timeout(sock_t s, int ms) {
#if defined(_WIN32)
    DWORD t = (DWORD)ms;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&t, sizeof(t));
#else
    struct timeval tv = { ms / 1000, (ms % 1000) * 1000 };
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
}

/* Graceful close: the client sees the whole response even if it sent more than we read. */
static void conn_close(Conn *c) {
    if (c->closed) return;
    c->closed = 1;
    if (c->sink) return;
#if defined(_WIN32)
    shutdown(c->s, SD_SEND);
#else
    shutdown(c->s, SHUT_WR);
#endif
    set_recv_timeout(c->s, 500);
    char b[512];
    for (int i = 0; i < 64 && recv(c->s, b, sizeof(b), 0) > 0; i++) {}
    sock_close(c->s);
}

/* ------------------------------------------------------------------ HTTP */

typedef struct {
    char method[16], path[512];
    char *body;
    int body_len;
    char auth[512];
    char ctype[256];
} Req;

static const char *status_text(int code) {
    switch (code) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 500: return "Internal Server Error";
    default: return "Error";
    }
}

static int header_value(const char *hdr, const char *name, char *out, int cap) {
    size_t nl = strlen(name);
    for (const char *p = hdr; p && *p; ) {
        const char *eol = strstr(p, "\r\n");
        if (!eol) break;
        if ((size_t)(eol - p) > nl && p[nl] == ':') {
            int match = 1;
            for (size_t i = 0; i < nl; i++)
                if (tolower((unsigned char)p[i]) != tolower((unsigned char)name[i])) { match = 0; break; }
            if (match) {
                const char *v = p + nl + 1;
                while (v < eol && (*v == ' ' || *v == '\t')) v++;
                int n = (int)(eol - v);
                if (n >= cap) n = cap - 1;
                memcpy(out, v, (size_t)n);
                out[n] = 0;
                return 1;
            }
        }
        p = eol + 2;
    }
    return 0;
}

static int read_request(Conn *c, Req *r) {
    memset(r, 0, sizeof(*r));
    char *buf = (char *)malloc(MAX_HEADER + 1);
    int n = 0;
    char *hend = NULL;
    set_recv_timeout(c->s, 30000);
    while (!hend) {
        if (n >= MAX_HEADER) { free(buf); return 413; }
        int k = (int)recv(c->s, buf + n, MAX_HEADER - n, 0);
        if (k <= 0) { free(buf); return 0; }
        n += k;
        buf[n] = 0;
        hend = strstr(buf, "\r\n\r\n");
    }
    int hlen = (int)(hend - buf) + 4;
    if (sscanf(buf, "%15s %511s", r->method, r->path) != 2) { free(buf); return 400; }
    char *q = strchr(r->path, '?');
    if (q) *q = 0;
    hend[2] = 0; /* headers end with the last \r\n */
    const char *hdr = strstr(buf, "\r\n") + 2;
    char v[64];
    long long clen = 0;
    if (header_value(hdr, "Content-Length", v, sizeof(v))) clen = atoll(v);
    if (clen < 0 || clen > MAX_BODY) { free(buf); return 413; }
    header_value(hdr, "Authorization", r->auth, sizeof(r->auth));
    header_value(hdr, "Content-Type", r->ctype, sizeof(r->ctype));
    if (clen > n - hlen && header_value(hdr, "Expect", v, sizeof(v)) && strstr(v, "100"))
        conn_send(c, "HTTP/1.1 100 Continue\r\n\r\n", -1);
    r->body = (char *)malloc((size_t)clen + 1);
    int have = n - hlen;
    if (have > clen) have = (int)clen;
    memcpy(r->body, buf + hlen, (size_t)have);
    free(buf);
    while (have < clen) {
        int k = (int)recv(c->s, r->body + have, (int)(clen - have), 0);
        if (k <= 0) { free(r->body); r->body = NULL; return 0; }
        have += k;
    }
    r->body[clen] = 0;
    r->body_len = (int)clen;
    return 200;
}

static void send_head(Conn *c, int code, const char *ctype, long long len) {
    char h[512];
    int n = snprintf(h, sizeof(h),
                     "HTTP/1.1 %d %s\r\nServer: pithos\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n"
                     "Access-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n",
                     code, status_text(code));
    if (ctype) n += snprintf(h + n, sizeof(h) - (size_t)n, "Content-Type: %s\r\n", ctype);
    if (len >= 0) n += snprintf(h + n, sizeof(h) - (size_t)n, "Content-Length: %lld\r\n", len);
    else n += snprintf(h + n, sizeof(h) - (size_t)n, "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n");
    n += snprintf(h + n, sizeof(h) - (size_t)n, "\r\n");
    conn_send(c, h, n);
}

static void send_body(Conn *c, int code, const char *ctype, const char *body, int len) {
    send_head(c, code, ctype, len);
    conn_send(c, body, len);
}

static void send_json(Conn *c, int code, const Buf *b) { send_body(c, code, "application/json; charset=utf-8", b->s, b->n); }

static void send_error(Conn *c, int code, const char *type, const char *msg) {
    Buf b = { 0 };
    buf_add(&b, "{\"error\":{\"code\":", -1);
    buf_printf(&b, "%d,\"type\":", code);
    buf_json_str(&b, type, -1);
    buf_add(&b, ",\"message\":", -1);
    buf_json_str(&b, msg, -1);
    buf_add(&b, "}}", 2);
    send_json(c, code, &b);
    buf_free(&b);
}

/* ------------------------------------------------------------------ tokens */

typedef struct { int *v; int n, cap; } Toks;

static void toks_push(Toks *t, int id) {
    if (t->n == t->cap) {
        t->cap = t->cap ? t->cap * 2 : 1024;
        t->v = (int *)realloc(t->v, sizeof(int) * (size_t)t->cap);
    }
    t->v[t->n++] = id;
}

static void toks_text(Toks *t, const char *s, int len) {
    if (len < 0) len = (int)strlen(s);
    int need = len + 8;
    if (t->n + need > t->cap) {
        t->cap = (t->n + need) * 2;
        t->v = (int *)realloc(t->v, sizeof(int) * (size_t)t->cap);
    }
    int k = tok_encode(S.tk, s, len, 1, t->v + t->n, t->cap - t->n);
    if (k > t->cap - t->n) {
        t->cap = t->n + k + 1024;
        t->v = (int *)realloc(t->v, sizeof(int) * (size_t)t->cap);
        k = tok_encode(S.tk, s, len, 1, t->v + t->n, t->cap - t->n);
    }
    t->n += k;
    for (int i = t->n - k; i < t->n && t_collect && S.clip_used < S.n_clips; i++) {
        const int kind = S.clip[S.clip_used].kind;
        if (t->v[i] != (kind == MEDIA_AUDIO ? S.t_audio : kind == MEDIA_PICTURE ? S.t_image : S.t_video)) continue;
        const int nt = S.clip[S.clip_used].ntok;
        if (t->n + nt > t->cap) {
            t->cap = t->n + nt + 1024;
            t->v = (int *)realloc(t->v, sizeof(int) * (size_t)t->cap);
        }
        memmove(t->v + i + nt, t->v + i + 1, sizeof(int) * (size_t)(t->n - i - 1));
        for (int j = 0; j < nt; j++) t->v[i + j] = -1 - (S.clip_ids + j);
        S.clip_ids += nt;
        S.clip_used++;
        t->n += nt - 1;
        i += nt - 1;
    }
}

/* ------------------------------------------------------------------ audio input */

static int b64_val(int ch) {
    if (ch >= 'A' && ch <= 'Z') return ch - 'A';
    if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
    if (ch >= '0' && ch <= '9') return ch - '0' + 52;
    if (ch == '+' || ch == '-') return 62;
    if (ch == '/' || ch == '_') return 63;
    return -1;
}

/* base64 (standard or URL alphabet, padding and whitespace ignored); the caller frees */
static unsigned char *b64_decode(const char *s, int len, size_t *out_len) {
    unsigned char *o = (unsigned char *)malloc((size_t)len / 4 * 3 + 3);
    size_t n = 0;
    unsigned acc = 0;
    int bits = 0;
    for (int i = 0; i < len; i++) {
        const int v = b64_val((unsigned char)s[i]);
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

static struct Media *media_add(int kind) {
    if (S.n_clips == S.cap_clips) {
        S.cap_clips = S.cap_clips ? 2 * S.cap_clips : 16;
        S.clip = (struct Media *)realloc(S.clip, sizeof(*S.clip) * (size_t)S.cap_clips);
    }
    struct Media *it = &S.clip[S.n_clips++];
    memset(it, 0, sizeof(*it));
    it->kind = kind;
    return it;
}

static int media_count(int kind) {
    int n = 0;
    for (int i = 0; i < S.n_clips; i++) n += S.clip[i].kind == kind;
    return n;
}

static void add_clip(const unsigned char *wav, size_t len) {
    if (S.clip_err[0]) return;
    char e[120];
    int n = 0;
    float *pcm = audio_decode_wav(wav, len, &n, e, sizeof(e));
    if (!pcm || n <= 0) {
        snprintf(S.clip_err, sizeof(S.clip_err), "audio part %d: %s", media_count(MEDIA_AUDIO) + 1, pcm ? "no samples" : e);
        free(pcm);
        return;
    }
    struct Media *it = media_add(MEDIA_AUDIO);
    it->pcm = pcm;
    it->n = n;
    it->ntok = audio_n_tokens(n);
}

/* an OpenAI input_audio part: {"data": base64 WAV, "format": "wav"} */
static void audio_part(Buf *b, const Json *in) {
    buf_add(b, audio_markup(S.omni), -1);
    if (!t_collect) return;
    const char *fmt = json_str(json_get(in, "format"), "wav");
    const Json *d = json_get(in, "data");
    if (strcmp(fmt, "wav") || !d || d->t != J_STR) {
        if (!S.clip_err[0]) snprintf(S.clip_err, sizeof(S.clip_err), "input_audio needs \"data\": base64 WAV, \"format\": \"wav\"");
        return;
    }
    size_t len = 0;
    unsigned char *wav = b64_decode(d->s, d->len, &len);
    add_clip(wav, len);
    free(wav);
}

/* a picture as a data URL (base64 PNG or JPEG), 0 with S.clip_err */
static int read_data_picture(const Json *j, Image *im, const char *what, int k) {
    const char *url = j && j->t == J_STR ? j->s : NULL;
    const char *comma = url ? strchr(url, ',') : NULL;
    if (!url || strncmp(url, "data:", 5) || !comma || !strstr(url, ";base64")) {
        snprintf(S.clip_err, sizeof(S.clip_err), "%s %d: a picture is a data URL, \"data:image/jpeg;base64,...\"", what, k);
        return 0;
    }
    size_t len = 0;
    unsigned char *d = b64_decode(comma + 1, j->len - (int)(comma + 1 - url), &len);
    char e[120];
    const int ok = image_decode(d, len, im, e, sizeof(e));
    free(d);
    if (!ok) snprintf(S.clip_err, sizeof(S.clip_err), "%s %d: %s", what, k, e);
    return ok;
}

/* an OpenAI image_url part: {"url": "data:image/png;base64,..."}, or the URL itself */
static void image_part(Buf *b, const Json *iu) {
    buf_add(b, "<|vision_start|><|image|><|vision_end|>", -1);
    if (!t_collect || S.clip_err[0]) return;
    const int k = media_count(MEDIA_PICTURE) + 1;
    Image im;
    if (!read_data_picture(iu && iu->t == J_OBJ ? json_get(iu, "url") : iu, &im, "picture", k)) return;
    const int nt = vision_tokens(S.cfg.vision, im.w, im.h, 0);
    if (!nt) {
        image_free(&im);
        snprintf(S.clip_err, sizeof(S.clip_err), "picture %d is longer than 200 times its width", k);
        return;
    }
    struct Media *it = media_add(MEDIA_PICTURE);
    it->a = im;
    it->ntok = nt;
}

/* a video part, {"type": "video", "frames": [pictures as data URLs], "fps": their rate}: its frames
 * sampled as the video processor does, in pairs, each after its time (as in decide.c) */
static void video_part(Buf *b, const Json *v) {
    const Json *fr = json_get(v, "frames"), *fj = json_get(v, "fps");
    if (!fr || fr->t != J_ARR || !fr->n || !fj || fj->t != J_NUM || !(fj->num > 0) || !isfinite(fj->num)) {
        buf_add(b, "<|vision_start|><|video|><|vision_end|>", -1);
        if (t_collect && !S.clip_err[0])
            snprintf(S.clip_err, sizeof(S.clip_err), "a video part is {\"type\": \"video\", \"frames\": [its frames as data URLs], \"fps\": their rate}");
        return;
    }
    const int total = fr->n;
    const Json **all = (const Json **)malloc(sizeof(Json *) * (size_t)total);
    int i = 0;
    for (const Json *f = fr->child; f; f = f->next) all[i++] = f;
    int *idx = (int *)malloc(sizeof(int) * (size_t)(total + 1));
    const int num = vision_video_pick(total, fj->num, CHAT_MAX_FRAMES, idx), k = media_count(MEDIA_PAIR) + 1;
    int w0 = 0, h0 = 0, rw = 0, rh = 0;
    buf_add(b, "<|vision_start|>", -1);
    for (int g = 0; g < (num + 1) / 2; g++) {
        char when[48];
        vision_pair_time(idx, g, fj->num, 0, when, sizeof(when));
        buf_add(b, when, -1);
        buf_add(b, "<|vision_start|><|video|><|vision_end|>", -1);
        if (!t_collect || S.clip_err[0]) continue;
        Image a, c;
        if (!read_data_picture(all[idx[2 * g]], &a, "video frame", idx[2 * g] + 1)) continue;
        if (2 * g + 1 < num) {
            if (!read_data_picture(all[idx[2 * g + 1]], &c, "video frame", idx[2 * g + 1] + 1)) { image_free(&a); continue; }
        } else {   /* an odd count: the last frame twice */
            c = a;
            c.rgb = (uint8_t *)malloc((size_t)a.w * a.h * 3);
            memcpy(c.rgb, a.rgb, (size_t)a.w * a.h * 3);
        }
        if (!w0) {
            w0 = a.w;
            h0 = a.h;
            if (!vision_video_size(num, w0, h0, &rw, &rh)) snprintf(S.clip_err, sizeof(S.clip_err), "video %d is longer than 200 times its width", k);
        }
        if (!S.clip_err[0] && (a.w != w0 || a.h != h0 || c.w != w0 || c.h != h0))
            snprintf(S.clip_err, sizeof(S.clip_err), "video %d: its frames are not all %d x %d", k, w0, h0);
        if (S.clip_err[0]) { image_free(&a); image_free(&c); continue; }
        struct Media *it = media_add(MEDIA_PAIR);
        it->a = a;
        it->b = c;
        it->rw = rw;
        it->rh = rh;
        it->ntok = rw / 32 * (rh / 32);
    }
    buf_add(b, "<|vision_end|>", -1);
    free(all);
    free(idx);
}

/* the request's media parts: 1 clips, 2 pictures or videos */
static int has_media_parts(const Json *messages) {
    int has = 0;
    for (const Json *m = messages ? messages->child : NULL; m; m = m->next) {
        const Json *c = json_get(m, "content");
        for (const Json *it = c && c->t == J_ARR ? c->child : NULL; it; it = it->next) {
            const char *type = it->t == J_OBJ ? json_str(json_get(it, "type"), "") : "";
            has |= !strcmp(type, "input_audio") ? 1 : !strcmp(type, "image_url") || !strcmp(type, "video") ? 2 : 0;
        }
    }
    return has;
}

/* under the lock: from here render_content and toks_text collect the request's media */
static void media_begin(void) {
    t_collect = 1;
    S.n_clips = S.clip_used = S.clip_ids = 0;
    S.clip_err[0] = 0;
}

/* the embeddings of the collected media, in token order; 0 with err on a mismatch */
static int media_encode(char *err, int errlen) {
    if (S.clip_used != S.n_clips) { snprintf(err, (size_t)errlen, "%d media parts but %d placeholders", S.n_clips, S.clip_used); return 0; }
    const int D = S.m->dim;
    S.emb = (float *)malloc(sizeof(float) * (size_t)(S.clip_ids ? S.clip_ids : 1) * D);
    int off = 0;
    for (int i = 0; i < S.n_clips; i++) {
        const struct Media *it = &S.clip[i];
        int n = 0;
        char e[120] = "";
        float *x = it->kind == MEDIA_AUDIO ? audio_embed(S.cfg.audio, it->pcm, it->n, &n)
                   : it->kind == MEDIA_PICTURE ? vision_embed(S.cfg.vision, &it->a, 0, &n, e, sizeof(e))
                   : vision_embed_pair(S.cfg.vision, &it->a, &it->b, it->rw, it->rh, &n);
        if (n != it->ntok) { free(x); snprintf(err, (size_t)errlen, "media part %d: encoding failed%s%s", i + 1, e[0] ? ": " : "", e); return 0; }
        memcpy(S.emb + (size_t)off * D, x, sizeof(float) * (size_t)n * D);
        off += n;
        free(x);
    }
    ctx_set_embeds(S.ctx, S.emb, S.clip_ids);
    return 1;
}

static void media_end(void) {
    for (int i = 0; i < S.n_clips; i++) {
        free(S.clip[i].pcm);
        image_free(&S.clip[i].a);
        image_free(&S.clip[i].b);
    }
    S.n_clips = S.clip_used = S.clip_ids = 0;
    t_collect = 0;
    S.clip_err[0] = 0;
    ctx_set_embeds(S.ctx, NULL, 0);
    free(S.emb);
    S.emb = NULL;
}

/* ------------------------------------------------------------------ chat template (LFM2) */

static int truthy(const Json *j) {
    if (!j) return 0;
    switch (j->t) {
    case J_NULL: case J_FALSE: return 0;
    case J_STR: return j->len > 0;
    case J_ARR: case J_OBJ: return j->n > 0;
    case J_NUM: return j->num != 0;
    default: return 1;
    }
}

/* parse_content macro: string, list of parts (text / image), or JSON */
static void render_content(Buf *b, const Json *c) {
    if (!c) return;
    if (c->t == J_STR) { buf_add(b, c->s, c->len); return; }
    if (c->t == J_ARR) {
        for (const Json *it = c->child; it; it = it->next) {
            if (it->t == J_STR) { buf_add(b, it->s, it->len); continue; }
            const char *type = json_str(json_get(it, "type"), NULL);
            if (type && !strcmp(type, "image")) buf_add(b, S.qwen ? "<|vision_start|><|image_pad|><|vision_end|>" : S.lfm3 ? "<|vision_start|><|image|><|vision_end|>" : "<image>", -1);
            else if (type && !strcmp(type, "text")) buf_add(b, json_str(json_get(it, "text"), ""), -1);
            else if (type && !strcmp(type, "input_audio")) audio_part(b, json_get(it, "input_audio"));
            else if (type && !strcmp(type, "image_url")) image_part(b, json_get(it, "image_url"));
            else if (type && !strcmp(type, "video")) video_part(b, it);
            else json_write(b, it);
        }
        return;
    }
    json_write(b, c);
}

static void render_arg_value(Buf *b, const Json *v) {
    switch (v->t) {
    case J_STR:
        buf_add(b, "'", 1);
        for (int i = 0; i < v->len; i++) {
            char ch = v->s[i];
            if (ch == '\\') buf_add(b, "\\\\", 2);
            else if (ch == '\'') buf_add(b, "\\'", 2);
            else if (ch == '\n') buf_add(b, "\\n", 2);
            else if (ch == '\r') buf_add(b, "\\r", 2);
            else buf_add(b, &ch, 1);
        }
        buf_add(b, "'", 1);
        break;
    case J_TRUE: buf_add(b, "True", 4); break;
    case J_FALSE: buf_add(b, "False", 5); break;
    case J_NULL: buf_add(b, "None", 4); break;
    case J_NUM: buf_add(b, v->s, v->len); break;
    default: json_write(b, v);
    }
}

/* render_tool_calls macro: <|tool_call_start|>[name(arg='v', n=1)]<|tool_call_end|> */
static int render_tool_calls(Buf *b, const Json *calls, char *err, int errlen) {
    buf_add(b, "<|tool_call_start|>[", -1);
    for (const Json *tc = calls->child; tc; tc = tc->next) {
        const Json *fn = json_get(tc, "function");
        if (!fn) fn = tc;
        const char *name = json_str(json_get(fn, "name"), NULL);
        if (!name) { snprintf(err, (size_t)errlen, "tool call without a function name"); return 0; }
        if (tc != calls->child) buf_add(b, ", ", 2);
        buf_add(b, name, -1);
        buf_add(b, "(", 1);
        const Json *args = json_get(fn, "arguments");
        Json *parsed = NULL;
        if (args && args->t == J_STR) {
            /* OpenAI clients send arguments as a JSON-encoded string */
            parsed = json_parse(args->s, args->len, err, errlen);
            if (!parsed && args->len > 0) {
                const char *t = args->s;
                while (*t == ' ') t++;
                if (*t) { snprintf(err, (size_t)errlen, "tool call arguments are not valid JSON"); return 0; }
            }
            args = parsed;
        }
        if (args && args->t == J_OBJ)
            for (const Json *a = args->child; a; a = a->next) {
                if (a != args->child) buf_add(b, ", ", 2);
                buf_add(b, a->key, -1);
                buf_add(b, "=", 1);
                render_arg_value(b, a);
            }
        json_free(parsed);
        buf_add(b, ")", 1);
    }
    buf_add(b, "]<|tool_call_end|>", -1);
    if (err) err[0] = 0;
    return 1;
}

static void trim_view(const char **s, int *n) {
    while (*n > 0 && isspace((unsigned char)**s)) { (*s)++; (*n)--; }
    while (*n > 0 && isspace((unsigned char)(*s)[*n - 1])) (*n)--;
}

/* One assistant turn as the template renders it. reasoning == NULL: past turn without it. */
static int render_assistant(Buf *b, const char *reasoning, int rlen, const char *content, int clen, int keep_thinking,
                            const Json *calls, char *err, int errlen) {
    buf_add(b, "<|im_start|>assistant\n", -1);
    if (reasoning && rlen > 0 && keep_thinking) {
        buf_add(b, "<think>", -1);
        buf_add(b, reasoning, rlen);
        buf_add(b, "</think>", -1);
    }
    if (!keep_thinking && content) {
        /* content.split("</think>")[-1] | trim */
        const char *last = NULL;
        for (const char *p = content; (p = strstr(p, "</think>")) != NULL && p < content + clen; p += 8) last = p;
        if (last) {
            clen -= (int)(last + 8 - content);
            content = last + 8;
            trim_view(&content, &clen);
        }
    }
    if (content) buf_add(b, content, clen);
    if (calls && truthy(calls) && !render_tool_calls(b, calls, err, errlen)) return 0;
    buf_add(b, "<|im_end|>\n", -1);
    return 1;
}

/* ------------------------------------------------------------------ chat template (LFM3) */

static const char *find_in(const char *s, int n, const char *needle) {
    const int k = (int)strlen(needle);
    for (int i = 0; i + k <= n; i++)
        if (s[i] == needle[0] && !memcmp(s + i, needle, (size_t)k)) return s + i;
    return NULL;
}

/* render_value macro: strings verbatim, the rest as JSON (true / false / null in lower case) */
static void render_value_lfm3(Buf *b, const Json *v) {
    if (v->t == J_STR) buf_add(b, v->s, v->len);
    else json_write(b, v);
}

/* <tool_call>\n<function=name>\n<parameter=k>\nvalue\n</parameter>\n</function>\n</tool_call>, "\n\n" between */
static int render_tool_calls_lfm3(Buf *b, const Json *calls, char *err, int errlen) {
    for (const Json *tc = calls->child; tc; tc = tc->next) {
        const Json *fn = json_get(tc, "function");
        if (!fn) fn = tc;
        const char *name = json_str(json_get(fn, "name"), NULL);
        if (!name) { snprintf(err, (size_t)errlen, "tool call without a function name"); return 0; }
        if (tc != calls->child) buf_add(b, "\n\n", 2);
        buf_add(b, "<tool_call>\n<function=", -1);
        buf_add(b, name, -1);
        buf_add(b, ">\n", 2);
        const Json *args = json_get(fn, "arguments");
        Json *parsed = NULL;
        if (args && args->t == J_STR) {
            /* OpenAI clients send arguments as a JSON-encoded string */
            parsed = json_parse(args->s, args->len, err, errlen);
            if (!parsed && args->len > 0) {
                const char *t = args->s;
                while (*t == ' ') t++;
                if (*t) { snprintf(err, (size_t)errlen, "tool call arguments are not valid JSON"); return 0; }
            }
            args = parsed;
        }
        if (args && args->t == J_OBJ)
            for (const Json *a = args->child; a; a = a->next) {
                buf_add(b, "<parameter=", -1);
                buf_add(b, a->key, -1);
                buf_add(b, ">\n", 2);
                render_value_lfm3(b, a);
                buf_add(b, "\n</parameter>\n", -1);
            }
        json_free(parsed);
        buf_add(b, "</function>\n</tool_call>", -1);
    }
    if (err) err[0] = 0;
    return 1;
}

/* tool_to_json macro: the function object without its defer_loading key */
static void tool_to_json_lfm3(Buf *b, const Json *fn) {
    int first = 1;
    buf_add(b, "{", 1);
    for (const Json *c = fn->child; c; c = c->next) {
        if (!strcmp(c->key, "defer_loading")) continue;
        if (!first) buf_add(b, ", ", 2);
        first = 0;
        buf_json_str(b, c->key, -1);
        buf_add(b, ": ", 2);
        json_write(b, c);
    }
    buf_add(b, "}", 1);
}

/* the <tools> block appended to the system prompt; tools with defer_loading are left out */
static void render_tools_lfm3(Buf *sys, const Json *tools) {
    Buf lines = { 0 };
    for (const Json *t = tools->child; t; t = t->next) {
        const Json *fn = json_get(t, "function");
        if (!fn) fn = t;
        if (fn->t != J_OBJ) continue;
        if (truthy(json_get(fn, "defer_loading")) || truthy(json_get(t, "defer_loading"))) continue;
        if (lines.n) buf_add(&lines, "\n", 1);
        tool_to_json_lfm3(&lines, fn);
    }
    if (lines.n) {
        if (sys->n) buf_add(sys, "\n\n", 2);
        buf_add(sys, "<tools>\n", -1);
        buf_add(sys, lines.s, lines.n);
        buf_add(sys, "\n</tools>", -1);
    }
    buf_free(&lines);
}

/* render_tool_response macro, for plain results (additional_tools is not supported) */
static void render_tool_response_lfm3(Buf *b, const Json *c) {
    if (c && c->t == J_STR && find_in(c->s, c->len, "<tool_response>")) { buf_add(b, c->s, c->len); return; }
    buf_add(b, "<tool_response>\n", -1);
    if (c && c->t == J_ARR) {
        for (const Json *it = c->child; it; it = it->next) {
            if (it != c->child) buf_add(b, "\n", 1);
            const char *type = it->t == J_OBJ ? json_str(json_get(it, "type"), NULL) : NULL;
            if (it->t == J_STR) buf_add(b, it->s, it->len);
            else if (type && !strcmp(type, "text")) buf_add(b, json_str(json_get(it, "text"), ""), -1);
            else json_write(b, it);
        }
    } else if (c && c->t == J_OBJ) {
        const char *type = json_str(json_get(c, "type"), NULL);
        if (type && !strcmp(type, "text")) buf_add(b, json_str(json_get(c, "text"), ""), -1);
        else json_write(b, c);
    } else if (c && c->t == J_STR) {
        buf_add(b, c->s, c->len);
    } else if (c && c->t != J_NULL) {
        json_write(b, c);
    }
    buf_add(b, "\n</tool_response>", -1);
}

/* One assistant message. keep: its thinking is kept (turns after the last user message, or
 * preserve_thinking); a turn without thinking gets an empty <think></think>. */
static int render_assistant_lfm3(Buf *b, const Json *m, int keep, char *err, int errlen) {
    static const char cfm[] = "CONTINUE_FINAL_MESSAGE_TAG ";
    const int ncfm = (int)sizeof(cfm) - 1;
    const Json *content = json_get(m, "content");
    const Json *th = json_get(m, "thinking");
    if (!th) th = json_get(m, "reasoning");
    if (!th) th = json_get(m, "reasoning_content");
    Buf cb = { 0 };
    if (truthy(content)) render_content(&cb, content);
    if (!cb.s) buf_add(&cb, "", 0);
    buf_add(b, "<|im_start|>assistant\n", -1);
    if (th && keep) {
        buf_add(b, "<think>", -1);
        if (th->t == J_STR) buf_add(b, th->s, th->len);
        else if (truthy(th)) json_write(b, th);
        buf_add(b, "</think>", -1);
    } else if (keep && S.reasons && !(content && content->t == J_STR && find_in(content->s, content->len, "</think>"))) {
        buf_add(b, "<think></think>", -1);
    }
    const char *cs = cb.s;
    int cn = cb.n;
    if (!keep) {
        /* content.split("</think>")[-1] | trim, after an empty <think></think> */
        const char *last = NULL;
        for (const char *p = cs; (p = find_in(p, (int)(cs + cn - p), "</think>")) != NULL; p += 8) last = p;
        if (last) {
            cn -= (int)(last + 8 - cs);
            cs = last + 8;
            trim_view(&cs, &cn);
        }
        if (S.reasons) buf_add(b, "<think></think>", -1);
    }
    const int has_cfm = cn >= ncfm && !memcmp(cs + cn - ncfm, cfm, (size_t)ncfm);
    if (has_cfm) cn -= ncfm;
    buf_add(b, cs, cn);
    const Json *calls = json_get(m, "tool_calls");
    int ok = 1;
    if (calls && truthy(calls)) ok = render_tool_calls_lfm3(b, calls, err, errlen);
    if (has_cfm) buf_add(b, cfm, ncfm);
    buf_add(b, "<|im_end|>\n", -1);
    buf_free(&cb);
    return ok;
}

/* ------------------------------------------------------------------ chat template (Qwen3.5 / 3.6) */

static const char qwen_tools_rules[] =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested "
    "within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, "
    "but NOT after\n- If there is no function call available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n</IMPORTANT>";

/* render_content(content)|trim into b (reset first); the view of the trimmed text in *s, *n */
static void content_trim(Buf *b, const Json *c, const char **s, int *n) {
    b->n = 0;
    render_content(b, c);
    *s = b->s ? b->s : "";
    *n = b->n;
    trim_view(s, n);
}

static int starts_with(const char *s, int n, const char *p) {
    const int k = (int)strlen(p);
    return n >= k && !memcmp(s, p, (size_t)k);
}

/* One assistant message. keep: its reasoning is written (turns after the last user query, or
 * preserve_thinking); otherwise only the answer. */
static int render_assistant_qwen(Buf *b, const Json *m, int keep, char *err, int errlen) {
    Buf cb = { 0 };
    const char *cs, *rs = "";
    int cn, rn = 0;
    content_trim(&cb, json_get(m, "content"), &cs, &cn);
    const Json *th = json_get(m, "reasoning_content");
    if (!th || th->t != J_STR) th = json_get(m, "reasoning");
    if (!th || th->t != J_STR) th = json_get(m, "thinking");
    const char *end = find_in(cs, cn, "</think>");
    if (th && th->t == J_STR) {
        rs = th->s;
        rn = th->len;
    } else if (end) {
        /* content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') */
        rs = cs;
        rn = (int)(end - cs);
        while (rn > 0 && rs[rn - 1] == '\n') rn--;
        for (const char *p; (p = find_in(rs, rn, "<think>")) != NULL;) { rn -= (int)(p + 7 - rs); rs = p + 7; }
        while (rn > 0 && *rs == '\n') { rs++; rn--; }
    }
    if (end) {   /* content.split('</think>')[-1].lstrip('\n') */
        const char *last = end;
        for (const char *p = end + 8; (p = find_in(p, (int)(cs + cn - p), "</think>")) != NULL; p += 8) last = p;
        cn -= (int)(last + 8 - cs);
        cs = last + 8;
        while (cn > 0 && *cs == '\n') { cs++; cn--; }
    }
    trim_view(&rs, &rn);
    buf_add(b, "<|im_start|>assistant\n", -1);
    if (keep) {
        buf_add(b, "<think>\n", -1);
        buf_add(b, rs, rn);
        buf_add(b, "\n</think>\n\n", -1);
    }
    buf_add(b, cs, cn);
    const char *ct = cs;
    int ctn = cn;
    trim_view(&ct, &ctn);
    const Json *calls = json_get(m, "tool_calls");
    int ok = 1;
    if (calls && calls->t == J_ARR)
        for (const Json *tc = calls->child; tc && ok; tc = tc->next) {
            const Json *fn = json_get(tc, "function");
            if (!fn) fn = tc;
            const char *name = json_str(json_get(fn, "name"), NULL);
            if (!name) { snprintf(err, (size_t)errlen, "tool call without a function name"); ok = 0; break; }
            buf_add(b, tc != calls->child ? "\n<tool_call>\n<function=" : ctn ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=", -1);
            buf_add(b, name, -1);
            buf_add(b, ">\n", 2);
            const Json *args = json_get(fn, "arguments");
            Json *parsed = NULL;
            if (args && args->t == J_STR) {   /* OpenAI clients send arguments as a JSON-encoded string */
                parsed = json_parse(args->s, args->len, err, errlen);
                if (!parsed && args->len > 0) {
                    const char *t = args->s;
                    while (*t == ' ') t++;
                    if (*t) { snprintf(err, (size_t)errlen, "tool call arguments are not valid JSON"); ok = 0; break; }
                }
                args = parsed;
            }
            if (args && args->t == J_OBJ)
                for (const Json *a = args->child; a; a = a->next) {
                    buf_add(b, "<parameter=", -1);
                    buf_add(b, a->key, -1);
                    buf_add(b, ">\n", 2);
                    render_value_lfm3(b, a);   /* strings verbatim, the rest as JSON */
                    buf_add(b, "\n</parameter>\n", -1);
                }
            json_free(parsed);
            buf_add(b, "</function>\n</tool_call>", -1);
        }
    if (ok && err) err[0] = 0;
    buf_add(b, "<|im_end|>\n", -1);
    buf_free(&cb);
    return ok;
}

static void push_segment(Toks *out, Buf *text, const Buf *seg, int **bounds, int *nb, int *cap) {
    if (*nb == *cap) { *cap *= 2; *bounds = (int *)realloc(*bounds, sizeof(int) * (size_t)*cap); }
    (*bounds)[(*nb)++] = out->n;
    toks_text(out, seg->s ? seg->s : "", seg->n);
    if (text) buf_add(text, seg->s ? seg->s : "", seg->n);
}

/* render_chat for Qwen's template: no BOS; the tools block and the system message in one system
 * turn; tool results inside user turns; every content trimmed. */
static int render_chat_qwen(const Json *messages, const Json *tools, int preserve_thinking, int think, Toks *out,
                            int **bounds, int *nbounds, Buf *text, char *err, int errlen) {
    int nb = 0, cap = messages->n + 2, ok = 1;
    *bounds = (int *)malloc(sizeof(int) * (size_t)cap);
    Buf seg = { 0 }, cb = { 0 };
    const char *cs;
    int cn;
    const Json *first = messages->child;
    const int has_sys = first && !strcmp(json_str(json_get(first, "role"), ""), "system");
    if (tools && tools->t == J_ARR && tools->n > 0) {
        buf_add(&seg, "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>", -1);
        for (const Json *t = tools->child; t; t = t->next) {
            buf_add(&seg, "\n", 1);
            json_write(&seg, t);
        }
        buf_add(&seg, "\n</tools>", -1);
        buf_add(&seg, qwen_tools_rules, -1);
        if (has_sys) {
            content_trim(&cb, json_get(first, "content"), &cs, &cn);
            if (cn) {
                /* a bound (a checkpoint) after the tools: a system text that changes (the agent's date
                 * and folder) does not make them be read again. After the "\n\n": "</IMPORTANT>\n\n" is
                 * one pre-token of Qwen's tokenizer, and the trimmed text starts a new one, so the
                 * tokens are those of the whole text */
                buf_add(&seg, "\n\n", 2);
                push_segment(out, text, &seg, bounds, &nb, &cap);
                seg.n = 0;
                buf_add(&seg, cs, cn);
            }
        }
        buf_add(&seg, "<|im_end|>\n", -1);
    } else if (has_sys) {
        content_trim(&cb, json_get(first, "content"), &cs, &cn);
        buf_add(&seg, "<|im_start|>system\n", -1);
        buf_add(&seg, cs, cn);
        buf_add(&seg, "<|im_end|>\n", -1);
    }
    if (seg.n) push_segment(out, text, &seg, bounds, &nb, &cap);
    /* the last user message that is not a wrapped tool result */
    int idx = 0, last_query = -1;
    for (const Json *m = first; m; m = m->next, idx++) {
        if (strcmp(json_str(json_get(m, "role"), ""), "user")) continue;
        content_trim(&cb, json_get(m, "content"), &cs, &cn);
        if (!(starts_with(cs, cn, "<tool_response>") && cn >= 16 && !memcmp(cs + cn - 16, "</tool_response>", 16)))
            last_query = idx;
    }
    idx = 0;
    const Json *prev = NULL;
    for (const Json *m = first; m && ok; prev = m, m = m->next, idx++) {
        const char *role = json_str(json_get(m, "role"), NULL);
        if (!role) { snprintf(err, (size_t)errlen, "message %d has no role", idx); ok = 0; break; }
        if (idx == 0 && has_sys) continue;   /* in the system turn above */
        seg.n = 0;
        if (!strcmp(role, "assistant")) {
            ok = render_assistant_qwen(&seg, m, preserve_thinking || idx > last_query, err, errlen);
        } else if (!strcmp(role, "tool")) {
            content_trim(&cb, json_get(m, "content"), &cs, &cn);
            if (prev && strcmp(json_str(json_get(prev, "role"), ""), "tool")) buf_add(&seg, "<|im_start|>user", -1);
            buf_add(&seg, "\n<tool_response>\n", -1);
            buf_add(&seg, cs, cn);
            buf_add(&seg, "\n</tool_response>", -1);
            if (!m->next || strcmp(json_str(json_get(m->next, "role"), ""), "tool")) buf_add(&seg, "<|im_end|>\n", -1);
        } else {
            content_trim(&cb, json_get(m, "content"), &cs, &cn);
            buf_add(&seg, "<|im_start|>", -1);
            buf_add(&seg, role, -1);
            buf_add(&seg, "\n", 1);
            buf_add(&seg, cs, cn);
            buf_add(&seg, "<|im_end|>\n", -1);
        }
        if (ok && !t_first_user && !strcmp(role, "user")) t_first_user = out->n;
        if (ok) push_segment(out, text, &seg, bounds, &nb, &cap);
    }
    seg.n = 0;
    buf_add(&seg, think ? think_on_prompt(CHAT_QWEN) : think_off_prompt(CHAT_QWEN), -1);
    push_segment(out, text, &seg, bounds, &nb, &cap);
    *nbounds = nb;
    buf_free(&seg);
    buf_free(&cb);
    return ok;
}

/* ------------------------------------------------------------------ chat template (Qwen4) */

/* One assistant message of Qwen4's template: <think>reasoning|trim</think>content|trim, then the
 * tool calls back to back; keep = 0 drops the reasoning (preserve_thinking off, before the last
 * user turn) */
static int render_assistant_qwen4(Buf *b, const Json *m, int keep, char *err, int errlen) {
    Buf cb = { 0 }, rb = { 0 };
    const char *cs, *rs = "";
    int cn, rn = 0;
    content_trim(&cb, json_get(m, "content"), &cs, &cn);
    const Json *th = json_get(m, "reasoning_content");
    if (!th) th = json_get(m, "reasoning");
    if (th && keep) content_trim(&rb, th, &rs, &rn);
    buf_add(b, "<|im_start|>assistant\n<think>", -1);
    buf_add(b, rs, rn);
    buf_add(b, "</think>", -1);
    buf_add(b, cs, cn);
    const Json *calls = json_get(m, "tool_calls");
    int ok = 1;
    if (calls && calls->t == J_ARR)
        for (const Json *tc = calls->child; tc && ok; tc = tc->next) {
            const Json *fn = json_get(tc, "function");
            if (!fn) fn = tc;
            const char *name = json_str(json_get(fn, "name"), NULL);
            if (!name) { snprintf(err, (size_t)errlen, "tool call without a function name"); ok = 0; break; }
            buf_add(b, "<tool_call>\n<function=", -1);
            buf_add(b, name, -1);
            buf_add(b, ">\n", 2);
            const Json *args = json_get(fn, "arguments");
            Json *parsed = NULL;
            if (args && args->t == J_STR) {   /* OpenAI clients send arguments as a JSON-encoded string */
                parsed = json_parse(args->s, args->len, err, errlen);
                if (!parsed && args->len > 0) {
                    const char *t = args->s;
                    while (*t == ' ') t++;
                    if (*t) { snprintf(err, (size_t)errlen, "tool call arguments are not valid JSON"); ok = 0; break; }
                }
                args = parsed;
            }
            if (args && args->t == J_OBJ)
                for (const Json *a = args->child; a; a = a->next) {
                    buf_add(b, "<parameter=", -1);
                    buf_add(b, a->key, -1);
                    buf_add(b, ">\n", 2);
                    render_value_lfm3(b, a);   /* strings verbatim, the rest as JSON */
                    buf_add(b, "\n</parameter>\n", -1);
                }
            json_free(parsed);
            buf_add(b, "</function>\n</tool_call>", -1);
        }
    if (ok && err) err[0] = 0;
    buf_add(b, "<|im_end|>\n", -1);
    buf_free(&cb);
    buf_free(&rb);
    return ok;
}

/* render_chat for Qwen4's template: a system turn with the reasoning effort and the tools first,
 * then every message as it is (system and user contents untrimmed), tool results in turns of
 * their own; the generation prompt opens the reasoning block, closed at once with effort off */
static int render_chat_qwen4(const Json *messages, const Json *tools, int preserve_thinking, int think, Toks *out,
                             int **bounds, int *nbounds, Buf *text, char *err, int errlen) {
    int nb = 0, cap = messages->n + 2, ok = 1;
    *bounds = (int *)malloc(sizeof(int) * (size_t)cap);
    Buf seg = { 0 }, cb = { 0 };
    buf_add(&seg, "<|im_start|>system\nReasoning effort is set to ", -1);
    buf_add(&seg, think ? "high" : "off", -1);
    buf_add(&seg, ".", 1);
    if (tools && tools->t == J_ARR && tools->n > 0) {
        buf_add(&seg, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                      "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n", -1);
        for (const Json *t = tools->child; t; t = t->next) {
            json_write(&seg, t);
            buf_add(&seg, "\n", 1);
        }
        buf_add(&seg, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n"
                      "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
                      "</function>\n</tool_call>", -1);
    }
    buf_add(&seg, "<|im_end|>\n", -1);
    push_segment(out, text, &seg, bounds, &nb, &cap);
    int idx = 0, last_user = -1;
    for (const Json *m = messages->child; m; m = m->next, idx++)
        if (!strcmp(json_str(json_get(m, "role"), ""), "user")) last_user = idx;
    idx = 0;
    for (const Json *m = messages->child; m && ok; m = m->next, idx++) {
        const char *role = json_str(json_get(m, "role"), NULL);
        if (!role) { snprintf(err, (size_t)errlen, "message %d has no role", idx); ok = 0; break; }
        if (!strcmp(role, "developer")) role = "system";
        seg.n = 0;
        if (!strcmp(role, "assistant")) {
            ok = render_assistant_qwen4(&seg, m, preserve_thinking || idx >= last_user, err, errlen);
        } else if (!strcmp(role, "tool")) {
            cb.n = 0;
            render_content(&cb, json_get(m, "content"));
            buf_add(&seg, "<|im_start|>tool\n", -1);
            buf_add(&seg, cb.s ? cb.s : "", cb.n);
            buf_add(&seg, "\n<|im_end|>\n", -1);
        } else if (!strcmp(role, "system") || !strcmp(role, "user")) {
            cb.n = 0;
            render_content(&cb, json_get(m, "content"));
            buf_add(&seg, "<|im_start|>", -1);
            buf_add(&seg, role, -1);
            buf_add(&seg, "\n", 1);
            buf_add(&seg, cb.s ? cb.s : "", cb.n);
            buf_add(&seg, "<|im_end|>\n", -1);
        } else {
            snprintf(err, (size_t)errlen, "unexpected message role '%s'", role);
            ok = 0;
        }
        if (ok && !t_first_user && !strcmp(role, "user")) t_first_user = out->n;
        if (ok) push_segment(out, text, &seg, bounds, &nb, &cap);
    }
    seg.n = 0;
    buf_add(&seg, think ? think_on_prompt(CHAT_QWEN4) : think_off_prompt(CHAT_QWEN4), -1);
    push_segment(out, text, &seg, bounds, &nb, &cap);
    *nbounds = nb;
    buf_free(&seg);
    buf_free(&cb);
    return ok;
}

/* ------------------------------------------------------------------ chat template (Inkling 2) */

/* JSON with the separators "," and ":" (tojson(separators=(",", ":"))), keys sorted if sort
 * (sort_keys=true: by code point, the byte order of UTF-8) */
static void json_write_compact(Buf *b, const Json *j, int sort) {
    if (j->t != J_ARR && j->t != J_OBJ) { json_write(b, j); return; }
    const Json *stack[64], **kids = j->n <= 64 ? stack : (const Json **)malloc(sizeof(Json *) * (size_t)j->n);
    int n = 0;
    for (const Json *c = j->child; c; c = c->next) kids[n++] = c;
    if (sort && j->t == J_OBJ)
        for (int i = 1; i < n; i++)
            for (int k = i; k > 0 && strcmp(kids[k - 1]->key, kids[k]->key) > 0; k--) {
                const Json *t = kids[k]; kids[k] = kids[k - 1]; kids[k - 1] = t;
            }
    buf_add(b, j->t == J_ARR ? "[" : "{", 1);
    for (int i = 0; i < n; i++) {
        if (i) buf_add(b, ",", 1);
        if (j->t == J_OBJ) { buf_json_str(b, kids[i]->key, -1); buf_add(b, ":", 1); }
        json_write_compact(b, kids[i], sort);
    }
    buf_add(b, j->t == J_ARR ? "]" : "}", 1);
    if (kids != stack) free((void *)kids);
}

const char *ik_effort(int budget) {
    return budget == THINK_OFF ? "0" : budget > 0 && budget <= 512 ? "0.2" : budget > 0 && budget <= 2048 ? "0.7" : "0.9";
}

/* The request's effort level: "reasoning_effort" by the template's names (or a number), also
 * inside chat_template_kwargs as llama.cpp clients send it, else from the reasoning setting */
static const char *ik_effort_req(const Json *body, int budget, char *buf, int len) {
    static const char *names[][2] = { {"none", "0"}, {"minimal", "0.1"}, {"low", "0.2"}, {"medium", "0.7"},
                                      {"high", "0.9"}, {"xhigh", "0.99"}, {"max", "0.99"} };
    const Json *e = json_get(body, "reasoning_effort");
    if (!e) e = json_get(json_get(body, "chat_template_kwargs"), "reasoning_effort");
    if (!e) e = json_get(json_get(body, "reasoning"), "effort");
    if (e && e->t == J_NUM && e->num >= 0 && e->num <= 0.99) {
        if (e->num == 0) return "0";
        snprintf(buf, (size_t)len, "%g", e->num);
        return buf;
    }
    for (size_t i = 0; e && e->t == J_STR && i < sizeof(names) / sizeof(names[0]); i++)
        if (!strcmp(e->s, names[i][0])) return names[i][1];
    return ik_effort(budget);
}

/* The tool calls of an assistant message, as the template writes them */
static int ik_tool_calls(Buf *b, const Json *calls, char *err, int errlen) {
    for (const Json *tc = calls && calls->t == J_ARR ? calls->child : NULL; tc; tc = tc->next) {
        const Json *fn = json_get(tc, "function");
        if (!fn) fn = tc;
        const char *name = json_str(json_get(fn, "name"), NULL);
        if (!name) { snprintf(err, (size_t)errlen, "tool call function name must be a string"); return 0; }
        const Json *args = json_get(fn, "arguments");
        Json *parsed = NULL;
        if (args && args->t == J_STR) {   /* OpenAI clients send arguments as a JSON-encoded string */
            parsed = args->len ? json_parse(args->s, args->len, err, errlen) : NULL;
            if (args->len && !parsed) { snprintf(err, (size_t)errlen, "tool call arguments are not valid JSON"); return 0; }
            args = parsed;
        }
        if (args && args->t != J_OBJ && args->t != J_NULL) {
            json_free(parsed);
            snprintf(err, (size_t)errlen, "tool call arguments must be an object");
            return 0;
        }
        buf_add(b, "<|message_model|>", -1);
        buf_add(b, name, -1);
        buf_add(b, "<|content_invoke_tool_json|>{\"name\":", -1);
        buf_json_str(b, name, -1);
        buf_add(b, ",\"args\":{", -1);
        /* the arguments by key (dictsort), each value as compact JSON in its own key order */
        const Json *kids[256];
        int n = 0;
        for (const Json *a = args && args->t == J_OBJ ? args->child : NULL; a && n < 256; a = a->next) kids[n++] = a;
        for (int i = 1; i < n; i++)
            for (int k = i; k > 0 && strcmp(kids[k - 1]->key, kids[k]->key) > 0; k--) {
                const Json *t = kids[k]; kids[k] = kids[k - 1]; kids[k - 1] = t;
            }
        for (int i = 0; i < n; i++) {
            if (i) buf_add(b, ",", 1);
            buf_json_str(b, kids[i]->key, -1);
            buf_add(b, ":", 1);
            json_write_compact(b, kids[i], 0);
        }
        buf_add(b, "}}<|end_message|>", -1);
        json_free(parsed);
    }
    return 1;
}

/* One message as Inkling's template renders it: a block per content part, the reasoning first,
 * the tool calls last, an assistant turn closed by <|content_model_end_sampling|>. all: the
 * conversation (a tool result's header names the tool of its tool_call_id). */
static int render_message_inkling(Buf *b, const Json *m, const Json *all, char *err, int errlen) {
    const char *role = json_str(json_get(m, "role"), "");
    const int asst = !strcmp(role, "assistant");
    Buf head = { 0 };
    buf_add(&head, asst ? "<|message_model|>" : !strcmp(role, "user") ? "<|message_user|>" : !strcmp(role, "system") ? "<|message_system|>"
                   : "<|message_tool|>", -1);
    const char *name = json_str(json_get(m, "name"), NULL);
    if (!strcmp(role, "tool") && !(name && *name)) {
        const char *id = json_str(json_get(m, "tool_call_id"), NULL);
        for (const Json *p = all->child; p && id; p = p->next) {
            if (strcmp(json_str(json_get(p, "role"), ""), "assistant")) continue;
            const Json *calls = json_get(p, "tool_calls");
            for (const Json *tc = calls && calls->t == J_ARR ? calls->child : NULL; tc; tc = tc->next)
                if (!strcmp(json_str(json_get(tc, "id"), ""), id)) name = json_str(json_get(json_get(tc, "function"), "name"), name);
        }
    }
    if ((asst || !strcmp(role, "tool")) && name && *name) buf_add(&head, name, -1);
    const Json *th = json_get(m, "reasoning_content");
    if (!th || th->t != J_STR) th = json_get(m, "reasoning");
    const Json *content = json_get(m, "content"), *calls = json_get(m, "tool_calls");
    const int has_th = asst && th && th->t == J_STR && th->len > 0;
    if (has_th) {
        buf_add(b, head.s, head.n);
        buf_add(b, "<|content_thinking|>", -1);
        buf_add(b, th->s, th->len);
        buf_add(b, "<|end_message|>", -1);
    }
    int ok = 1;
    if (content && content->t == J_STR) {
        if (content->len || !(asst && (truthy(calls) || has_th))) {
            buf_add(b, head.s, head.n);
            buf_add(b, "<|content_text|>", -1);
            buf_add(b, content->s, content->len);
            buf_add(b, "<|end_message|>", -1);
        }
    } else if (content && content->t == J_ARR) {
        for (const Json *it = content->child; it && ok; it = it->next) {
            const char *type = it->t == J_OBJ ? json_str(json_get(it, "type"), NULL) : NULL;
            if (it->t != J_STR && type && strcmp(type, "text") && strcmp(type, "input_text")) {
                snprintf(err, (size_t)errlen, "%s content is not supported for this model in Pithos", type);
                ok = 0;
                break;
            }
            buf_add(b, head.s, head.n);
            buf_add(b, "<|content_text|>", -1);
            if (it->t == J_STR) buf_add(b, it->s, it->len);
            else buf_add(b, json_str(json_get(it, "text"), ""), -1);
            buf_add(b, "<|end_message|>", -1);
        }
    }
    if (ok && asst && truthy(calls)) ok = ik_tool_calls(b, calls, err, errlen);
    if (asst) buf_add(b, "<|content_model_end_sampling|>", -1);
    buf_free(&head);
    return ok;
}

/* render_chat for Inkling's template: no BOS and no generation prompt (the model opens its first
 * block itself); the tools declared in a system block; the thinking effort as a system message
 * before the first message that is not a system one. */
static int render_chat_inkling(const Json *messages, const Json *tools, Toks *out, int **bounds, int *nbounds, Buf *text,
                               char *err, int errlen) {
    int nb = 0, cap = messages->n + 2, ok = 1, effort = 0;
    *bounds = (int *)malloc(sizeof(int) * (size_t)cap);
    Buf seg = { 0 };
    if (tools && tools->t == J_ARR && tools->n > 0) {
        buf_add(&seg, "<|message_system|>tool_declare<|content_xml|>[", -1);
        for (const Json *t = tools->child; t; t = t->next) {
            const Json *fn = json_get(t, "function");
            if (!fn) fn = t;
            const Json *desc = json_get(fn, "description"), *params = json_get(fn, "parameters");
            const char *type = json_str(json_get(t, "type"), "function");
            if (t != tools->child) buf_add(&seg, ",", 1);
            buf_add(&seg, "{\"description\":", -1);
            buf_json_str(&seg, desc && desc->t == J_STR ? desc->s : "", desc && desc->t == J_STR ? desc->len : 0);
            buf_add(&seg, ",\"name\":", -1);
            buf_json_str(&seg, json_str(json_get(fn, "name"), ""), -1);
            buf_add(&seg, ",\"parameters\":", -1);
            if (truthy(params)) json_write_compact(&seg, params, 1);
            else buf_add(&seg, "{}", 2);
            buf_add(&seg, ",\"type\":", -1);
            buf_json_str(&seg, *type ? type : "function", -1);
            buf_add(&seg, "}", 1);
        }
        buf_add(&seg, "]<|end_message|>", -1);
        push_segment(out, text, &seg, bounds, &nb, &cap);
    }
    int idx = 0;
    for (const Json *m = messages->child; m && ok; m = m->next, idx++) {
        const char *role = json_str(json_get(m, "role"), NULL);
        if (!role || (strcmp(role, "user") && strcmp(role, "assistant") && strcmp(role, "system") && strcmp(role, "tool"))) {
            snprintf(err, (size_t)errlen, "message %d: unknown role %s", idx, role ? role : "(none)");
            ok = 0;
            break;
        }
        seg.n = 0;
        if (!effort && strcmp(role, "system")) {
            buf_printf(&seg, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", t_effort ? t_effort : "0.9");
            effort = 1;
        }
        ok = render_message_inkling(&seg, m, messages, err, errlen);
        if (ok && !t_first_user && !strcmp(role, "user")) t_first_user = out->n;
        if (ok) push_segment(out, text, &seg, bounds, &nb, &cap);
    }
    seg.n = 0;
    if (!effort) {
        buf_printf(&seg, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", t_effort ? t_effort : "0.9");
        push_segment(out, text, &seg, bounds, &nb, &cap);
        seg.n = 0;
    }
    push_segment(out, text, &seg, bounds, &nb, &cap);   /* the last bound: where the answer starts */
    *nbounds = nb;
    buf_free(&seg);
    return ok;
}

/* ------------------------------------------------------------------ chat template (MiniCPM5) */

static const char *param_type(const Json *tools, const char *name, int nl, const char *key, int kl);
static void random_id(char *out, int n);

static const char minicpm_tools_rules[] =
    "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer "
    "normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within "
    "<function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
    "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: "
    "<param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

/* One assistant message of MiniCPM5's template: the reasoning (reasoning_content, or the text before
 * </think> in the content) kept, an empty block if there is none, then the tool calls as
 * <function name="f"><param name="k">value</param></function>, strings as they are, other values
 * as JSON, in CDATA when they hold <, & or a newline */
static int render_assistant_minicpm(Buf *b, const Json *m, char *err, int errlen) {
    const Json *cj = json_get(m, "content"), *th = json_get(m, "reasoning_content");
    const char *cs = cj && cj->t == J_STR ? cj->s : "", *rs = "";
    int cn = cj && cj->t == J_STR ? cj->len : 0, rn = 0;
    if (th && th->t == J_STR) {
        rs = th->s;
        rn = th->len;
    } else {
        const char *end = find_in(cs, cn, "</think>");
        if (end) {   /* content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') */
            const char *r0 = cs, *re = end;
            for (const char *p = cs; (p = find_in(p, (int)(end - p), "<think>")) != NULL; p += 7) r0 = p + 7;
            while (re > r0 && re[-1] == '\n') re--;
            while (r0 < re && *r0 == '\n') r0++;
            rs = r0;
            rn = (int)(re - r0);
            const char *last = end;   /* content.split('</think>')[-1].lstrip('\n') */
            for (const char *p = end + 8; (p = find_in(p, (int)(cs + cn - p), "</think>")) != NULL; p += 8) last = p;
            cn -= (int)(last + 8 - cs);
            cs = last + 8;
            while (cn > 0 && *cs == '\n') { cs++; cn--; }
        }
    }
    buf_add(b, "<|im_start|>assistant\n", -1);
    if (rn) {
        while (rn > 0 && *rs == '\n') { rs++; rn--; }
        while (rn > 0 && rs[rn - 1] == '\n') rn--;
        buf_add(b, "<think>\n", -1);
        buf_add(b, rs, rn);
        buf_add(b, "\n</think>\n\n", -1);
        while (cn > 0 && *cs == '\n') { cs++; cn--; }
    } else if (!find_in(cs, cn, "<think>") && !find_in(cs, cn, "</think>")) {
        buf_add(b, "<think>\n\n</think>\n\n", -1);
        while (cn > 0 && *cs == '\n') { cs++; cn--; }
    }
    buf_add(b, cs, cn);
    const Json *calls = json_get(m, "tool_calls");
    int ok = 1;
    if (calls && calls->t == J_ARR)
        for (const Json *tc = calls->child; tc && ok; tc = tc->next) {
            const Json *fn = json_get(tc, "function");
            if (!fn) fn = tc;
            const char *name = json_str(json_get(fn, "name"), NULL);
            if (!name) { snprintf(err, (size_t)errlen, "tool call without a function name"); ok = 0; break; }
            if (tc != calls->child || cn) buf_add(b, "\n", 1);
            buf_add(b, "<function name=\"", -1);
            buf_add(b, name, -1);
            buf_add(b, "\">", 2);
            const Json *args = json_get(fn, "arguments");
            Json *parsed = NULL;
            if (args && args->t == J_STR) {   /* OpenAI clients send arguments as a JSON-encoded string */
                parsed = json_parse(args->s, args->len, err, errlen);
                if (!parsed && args->len > 0) {
                    const char *t = args->s;
                    while (*t == ' ') t++;
                    if (*t) { snprintf(err, (size_t)errlen, "tool call arguments are not valid JSON"); ok = 0; break; }
                }
                args = parsed;
            }
            if (args && args->t == J_OBJ)
                for (const Json *a = args->child; a; a = a->next) {
                    Buf vb = { 0 };
                    if (a->t == J_STR) buf_add(&vb, a->s, a->len);
                    else json_write(&vb, a);
                    const char *v = vb.s ? vb.s : "";
                    const int cdata = memchr(v, '<', (size_t)vb.n) || memchr(v, '&', (size_t)vb.n) || memchr(v, '\n', (size_t)vb.n);
                    buf_add(b, "<param name=\"", -1);
                    buf_add(b, a->key, -1);
                    buf_add(b, "\">", 2);
                    if (cdata) buf_add(b, "<![CDATA[", -1);
                    buf_add(b, v, vb.n);
                    if (cdata) buf_add(b, "]]>", -1);
                    buf_add(b, "</param>", -1);
                    buf_free(&vb);
                }
            json_free(parsed);
            buf_add(b, "</function>", -1);
        }
    if (ok && err) err[0] = 0;
    buf_add(b, "<|im_end|>\n", -1);
    return ok;
}

/* render_chat for MiniCPM5's template: BOS; the tools block after the system message (or in its
 * place, at <tool_def_sep>) in one system turn; tool results inside user turns; contents as they are */
static int render_chat_minicpm(const Json *messages, const Json *tools, int think, Toks *out, int **bounds, int *nbounds,
                               Buf *text, char *err, int errlen) {
    int nb = 0, cap = messages->n + 2, ok = 1;
    *bounds = (int *)malloc(sizeof(int) * (size_t)cap);
    Buf seg = { 0 }, cb = { 0 };
    toks_push(out, tok_bos(S.tk));
    if (text) {
        int bl;
        const char *bp = tok_piece(S.tk, tok_bos(S.tk), &bl);
        buf_add(text, bp, bl);
    }
    const Json *first = messages->child;
    const int has_sys = first && !strcmp(json_str(json_get(first, "role"), ""), "system");
    if (has_sys && truthy(json_get(first, "content"))) render_content(&cb, json_get(first, "content"));
    if (tools && tools->t == J_ARR && tools->n > 0) {
        Buf td = { 0 };
        buf_add(&td, "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>", -1);
        for (const Json *t = tools->child; t; t = t->next) {
            buf_add(&td, "\n", 1);
            json_write(&td, t);
        }
        buf_add(&td, minicpm_tools_rules, -1);
        buf_add(&seg, "<|im_start|>system\n", -1);
        const char *sep = has_sys ? find_in(cb.s ? cb.s : "", cb.n, "<tool_def_sep>") : NULL;
        if (sep) {   /* every <tool_def_sep> becomes the tools block */
            const char *p = cb.s, *e = cb.s + cb.n;
            while ((sep = find_in(p, (int)(e - p), "<tool_def_sep>")) != NULL) {
                buf_add(&seg, p, (int)(sep - p));
                buf_add(&seg, td.s, td.n);
                p = sep + 14;
            }
            buf_add(&seg, p, (int)(e - p));
        } else if (has_sys) {
            buf_add(&seg, cb.s ? cb.s : "", cb.n);
            buf_add(&seg, "\n\n", 2);
            buf_add(&seg, td.s, td.n);
        } else {
            buf_add(&seg, td.s, td.n);
        }
        buf_add(&seg, "<|im_end|>\n", -1);
        buf_free(&td);
    } else if (has_sys) {
        buf_add(&seg, "<|im_start|>system\n", -1);
        buf_add(&seg, cb.s ? cb.s : "", cb.n);
        buf_add(&seg, "<|im_end|>\n", -1);
    }
    if (seg.n) push_segment(out, text, &seg, bounds, &nb, &cap);
    int idx = 0;
    const Json *prev = NULL;
    for (const Json *m = first; m && ok; prev = m, m = m->next, idx++) {
        const char *role = json_str(json_get(m, "role"), NULL);
        if (!role) { snprintf(err, (size_t)errlen, "message %d has no role", idx); ok = 0; break; }
        if (idx == 0 && has_sys) continue;   /* in the system turn above */
        seg.n = 0;
        cb.n = 0;
        if (truthy(json_get(m, "content"))) render_content(&cb, json_get(m, "content"));
        if (!strcmp(role, "assistant")) {
            ok = render_assistant_minicpm(&seg, m, err, errlen);
        } else if (!strcmp(role, "tool")) {
            if (!prev || strcmp(json_str(json_get(prev, "role"), ""), "tool")) buf_add(&seg, "<|im_start|>user", -1);
            buf_add(&seg, "\n<tool_response>\n", -1);
            buf_add(&seg, cb.s ? cb.s : "", cb.n);
            buf_add(&seg, "\n</tool_response>", -1);
            if (!m->next || strcmp(json_str(json_get(m->next, "role"), ""), "tool")) buf_add(&seg, "<|im_end|>\n", -1);
        } else {
            buf_add(&seg, "<|im_start|>", -1);
            buf_add(&seg, role, -1);
            buf_add(&seg, "\n", 1);
            buf_add(&seg, cb.s ? cb.s : "", cb.n);
            buf_add(&seg, "<|im_end|>\n", -1);
        }
        if (ok && !t_first_user && !strcmp(role, "user")) t_first_user = out->n;
        if (ok) push_segment(out, text, &seg, bounds, &nb, &cap);
    }
    seg.n = 0;
    buf_add(&seg, think ? think_on_prompt(CHAT_MINICPM) : think_off_prompt(CHAT_MINICPM), -1);
    push_segment(out, text, &seg, bounds, &nb, &cap);
    *nbounds = nb;
    buf_free(&seg);
    buf_free(&cb);
    return ok;
}

/* MiniCPM5: ' name="f"><param name="k">value</param>...' (the text between <function and
 * </function>, the template's own tokens) -> one OpenAI tool_calls element appended to `out`.
 * CDATA values are unwrapped; types as parse_tool_call_xml. */
static int parse_tool_call_minicpm(const char *s, int n, const Json *tools, Buf *out, int *count) {
    const char *e = s + n, *p = s;
    while (p < e && isspace((unsigned char)*p)) p++;
    if (e - p < 6 || memcmp(p, "name=\"", 6)) return 0;
    p += 6;
    const char *ne = memchr(p, '"', (size_t)(e - p));
    if (!ne || ne == p || ne + 1 >= e || ne[1] != '>') return 0;
    const char *name = p;
    const int nl = (int)(ne - p);
    p = ne + 2;
    Buf args = { 0 };
    buf_add(&args, "{", 1);
    int nargs = 0;
    for (;;) {
        while (p < e && isspace((unsigned char)*p)) p++;
        if (p == e) break;
        if (e - p < 13 || memcmp(p, "<param name=\"", 13)) { buf_free(&args); return 0; }
        p += 13;
        const char *ke = memchr(p, '"', (size_t)(e - p));
        if (!ke || ke == p || ke + 1 >= e || ke[1] != '>') { buf_free(&args); return 0; }
        const char *key = p;
        const int kl = (int)(ke - p);
        p = ke + 2;
        const char *v = p, *ve;
        if (e - p >= 9 && !memcmp(p, "<![CDATA[", 9)) {
            v = p + 9;
            ve = find_in(v, (int)(e - v), "]]></param>");
            if (!ve) { buf_free(&args); return 0; }
            p = ve + 11;
        } else {
            ve = find_in(p, (int)(e - p), "</param>");
            if (!ve) { buf_free(&args); return 0; }
            p = ve + 8;
        }
        const int vl = (int)(ve - v);
        if (nargs++) buf_add(&args, ",", 1);
        buf_json_str(&args, key, kl);
        buf_add(&args, ":", 1);
        char err[8];
        const char *ty = param_type(tools, name, nl, key, kl);
        Json *j = vl > 0 && !(ty && !strcmp(ty, "string")) ? json_parse(v, vl, err, sizeof(err)) : NULL;
        if (j && j->t != J_STR) json_write(&args, j);
        else buf_json_str(&args, v, vl);
        json_free(j);
    }
    buf_add(&args, "}", 1);
    char id[32];
    memcpy(id, "call_", 5);
    random_id(id + 5, 24);
    const int k = *count;
    if (k) buf_add(out, ",", 1);
    buf_printf(out, "{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":", k, id);
    buf_json_str(out, name, nl);
    buf_add(out, ",\"arguments\":", -1);
    buf_json_str(out, args.s, args.n);
    buf_add(out, "}}", 2);
    buf_free(&args);
    *count = k + 1;
    return 1;
}

/* Renders the conversation into tokens; bounds[] receives the token position where each
 * message starts (the last one is the start of the generation prompt). */
static int render_chat(const Json *messages, const Json *tools, int preserve_thinking, int think, Toks *out,
                       int **bounds, int *nbounds, Buf *text, char *err, int errlen) {
    t_first_user = 0;
    if (S.qwen4) return render_chat_qwen4(messages, tools, preserve_thinking, think, out, bounds, nbounds, text, err, errlen);
    if (S.qwen) return render_chat_qwen(messages, tools, preserve_thinking, think, out, bounds, nbounds, text, err, errlen);
    if (S.ik) return render_chat_inkling(messages, tools, out, bounds, nbounds, text, err, errlen);
    if (S.minicpm) return render_chat_minicpm(messages, tools, think, out, bounds, nbounds, text, err, errlen);
    const Json *msg = messages->child;
    Buf sys = { 0 }, seg = { 0 };
    int nb = 0, cap = messages->n + 2;
    *bounds = (int *)malloc(sizeof(int) * (size_t)cap);
    toks_push(out, tok_bos(S.tk));
    if (text) buf_add(text, "<|startoftext|>", -1);
    if (msg && !strcmp(json_str(json_get(msg, "role"), ""), "system")) {
        const Json *c = json_get(msg, "content");
        if (truthy(c)) render_content(&sys, c);
        msg = msg->next;
    }
    if (S.lfm3 && tools && tools->t == J_ARR && tools->n > 0) {
        render_tools_lfm3(&sys, tools);
    } else if (tools && tools->t == J_ARR && tools->n > 0) {
        if (sys.n) buf_add(&sys, "\n", 1);
        buf_add(&sys, "List of tools: [", -1);
        for (const Json *t = tools->child; t; t = t->next) {
            if (t != tools->child) buf_add(&sys, ", ", 2);
            if (t->t == J_STR) buf_add(&sys, t->s, t->len);
            else json_write(&sys, t);
        }
        buf_add(&sys, "]", 1);
    }
    if (sys.n) {
        (*bounds)[nb++] = out->n;
        buf_add(&seg, "<|im_start|>system\n", -1);
        buf_add(&seg, sys.s, sys.n);
        buf_add(&seg, "<|im_end|>\n", -1);
        toks_text(out, seg.s, seg.n);
        if (text) buf_add(text, seg.s, seg.n);
    }
    int idx = 0, last_user = -1;
    for (const Json *m = msg; m; m = m->next, idx++)
        if (!strcmp(json_str(json_get(m, "role"), ""), "user")) last_user = idx;
    idx = 0;
    int ok = 1;
    for (const Json *m = msg; m && ok; m = m->next, idx++) {
        const char *role = json_str(json_get(m, "role"), NULL);
        if (!role) { snprintf(err, (size_t)errlen, "message %d has no role", idx); ok = 0; break; }
        seg.n = 0;
        const Json *content = json_get(m, "content");
        if (S.lfm3 && !strcmp(role, "assistant")) {
            ok = render_assistant_lfm3(&seg, m, preserve_thinking || idx > last_user, err, errlen);
        } else if (S.lfm3 && !strcmp(role, "tool")) {
            buf_add(&seg, "<|im_start|>tool\n", -1);
            render_tool_response_lfm3(&seg, content);
            buf_add(&seg, "<|im_end|>\n", -1);
        } else if (!strcmp(role, "assistant")) {
            int keep = preserve_thinking || idx > last_user;
            const Json *th = json_get(m, "thinking");
            if (!th || th->t != J_STR) th = json_get(m, "reasoning");
            if (!th || th->t != J_STR) th = json_get(m, "reasoning_content");
            Buf cb = { 0 };
            if (truthy(content)) render_content(&cb, content);
            ok = render_assistant(&seg, th && th->t == J_STR ? th->s : NULL, th && th->t == J_STR ? th->len : 0,
                                  cb.s ? cb.s : "", cb.n, keep, json_get(m, "tool_calls"), err, errlen);
            buf_free(&cb);
        } else {
            buf_add(&seg, "<|im_start|>", -1);
            buf_add(&seg, role, -1);
            buf_add(&seg, "\n", 1);
            if (truthy(content)) render_content(&seg, content);
            buf_add(&seg, "<|im_end|>\n", -1);
        }
        if (nb == cap) { cap *= 2; *bounds = (int *)realloc(*bounds, sizeof(int) * (size_t)cap); }
        (*bounds)[nb++] = out->n;
        if (ok && !t_first_user && !strcmp(role, "user")) t_first_user = out->n;
        if (ok) toks_text(out, seg.s, seg.n);
        if (ok && text) buf_add(text, seg.s, seg.n);
    }
    if (nb == cap) { cap++; *bounds = (int *)realloc(*bounds, sizeof(int) * (size_t)cap); }
    (*bounds)[nb++] = out->n;
    /* after audio, or with the reasoning off for a template without reasoning blocks, the plain
     * generation prompt of LFM3-Audio's template (after audio the model may open <think> itself) */
    /* a spoken answer opens with <|mixed_start|>; with tools LFM3-Omni picks its first token itself: a tool
     * call, <|mixed_start|> to speak, or text */
    const char *gp = t_voice ? (S.omni ? (truthy(tools) ? plain_prompt(1) : "<|im_start|>assistant\n<think></think><|mixed_start|>")
                                       : "<|im_start|>assistant\n<|mixed_start|>")
                     : S.omni || S.selfthink || (t_collect && S.n_clips) ? plain_prompt(S.omni)
                     : think ? "<|im_start|>assistant\n<think>"
                     : S.reasons ? think_off_prompt(S.lfm3) : "<|im_start|>assistant\n";
    toks_text(out, gp, -1);
    if (text) buf_add(text, gp, -1);
    *nbounds = nb;
    buf_free(&sys);
    buf_free(&seg);
    return ok;
}

/* ------------------------------------------------------------------ tool calls emitted by the model */

typedef struct { const char *p, *e; } Cur;

static void cur_ws(Cur *c) { while (c->p < c->e && isspace((unsigned char)*c->p)) c->p++; }

static int cur_ident(Cur *c, const char **s, int *n) {
    cur_ws(c);
    *s = c->p;
    while (c->p < c->e && (isalnum((unsigned char)*c->p) || *c->p == '_' || *c->p == '.' || *c->p == '-' ||
                           (unsigned char)*c->p >= 0x80))
        c->p++;
    *n = (int)(c->p - *s);
    return *n > 0;
}

/* Python string literal -> raw bytes */
static int py_string(Cur *c, Buf *o) {
    char q = *c->p++;
    while (c->p < c->e && *c->p != q) {
        char ch = *c->p++;
        if (ch != '\\' || c->p >= c->e) { buf_add(o, &ch, 1); continue; }
        ch = *c->p++;
        switch (ch) {
        case 'n': buf_add(o, "\n", 1); break;
        case 't': buf_add(o, "\t", 1); break;
        case 'r': buf_add(o, "\r", 1); break;
        case 'u': case 'x': {
            int nd = ch == 'u' ? 4 : 2;
            unsigned cp = 0;
            for (int i = 0; i < nd && c->p < c->e && isxdigit((unsigned char)*c->p); i++, c->p++)
                cp = cp * 16 + (unsigned)(isdigit((unsigned char)*c->p) ? *c->p - '0' : (tolower((unsigned char)*c->p) - 'a' + 10));
            char u[4];
            int k;
            if (cp < 0x80) { u[0] = (char)cp; k = 1; }
            else if (cp < 0x800) { u[0] = (char)(0xC0 | cp >> 6); u[1] = (char)(0x80 | (cp & 63)); k = 2; }
            else { u[0] = (char)(0xE0 | cp >> 12); u[1] = (char)(0x80 | ((cp >> 6) & 63)); u[2] = (char)(0x80 | (cp & 63)); k = 3; }
            buf_add(o, u, k);
            break;
        }
        default: buf_add(o, &ch, 1); /* \\ \' \" and unknown escapes */
        }
    }
    if (c->p >= c->e) return 0;
    c->p++;
    return 1;
}

/* Python literal -> compact JSON */
static int py_value(Cur *c, Buf *o, int depth) {
    cur_ws(c);
    if (c->p >= c->e || depth > 32) return 0;
    char ch = *c->p;
    if (ch == '\'' || ch == '"') {
        Buf s = { 0 };
        int ok = py_string(c, &s);
        if (ok) buf_json_str(o, s.s ? s.s : "", s.n);
        buf_free(&s);
        return ok;
    }
    if (ch == '[' || ch == '(') {
        char close = ch == '[' ? ']' : ')';
        c->p++;
        buf_add(o, "[", 1);
        for (int first = 1;; first = 0) {
            cur_ws(c);
            if (c->p < c->e && *c->p == close) { c->p++; break; }
            if (!first) {
                if (c->p >= c->e || *c->p != ',') return 0;
                c->p++;
                cur_ws(c);
                if (c->p < c->e && *c->p == close) { c->p++; break; }
                buf_add(o, ",", 1);
            }
            if (!py_value(c, o, depth + 1)) return 0;
        }
        buf_add(o, "]", 1);
        return 1;
    }
    if (ch == '{') {
        c->p++;
        buf_add(o, "{", 1);
        for (int first = 1;; first = 0) {
            cur_ws(c);
            if (c->p < c->e && *c->p == '}') { c->p++; break; }
            if (!first) {
                if (c->p >= c->e || *c->p != ',') return 0;
                c->p++;
                cur_ws(c);
                if (c->p < c->e && *c->p == '}') { c->p++; break; }
                buf_add(o, ",", 1);
            }
            Buf k = { 0 };
            if (!py_value(c, &k, depth + 1)) { buf_free(&k); return 0; }
            if (k.s[0] == '"') buf_add(o, k.s, k.n);
            else buf_json_str(o, k.s, k.n);
            buf_free(&k);
            cur_ws(c);
            if (c->p >= c->e || *c->p != ':') return 0;
            c->p++;
            buf_add(o, ":", 1);
            if (!py_value(c, o, depth + 1)) return 0;
        }
        buf_add(o, "}", 1);
        return 1;
    }
    const char *s;
    int n;
    if (ch == '-' || ch == '+' || ch == '.' || isdigit((unsigned char)ch)) {
        s = c->p;
        while (c->p < c->e && strchr("+-.0123456789eE", *c->p)) c->p++;
        char num[64];
        n = (int)(c->p - s);
        if (n <= 0 || n >= 64) return 0;
        memcpy(num, s, (size_t)n);
        num[n] = 0;
        char *end;
        strtod(num, &end);
        if (*end) return 0;
        buf_add(o, num[0] == '+' ? num + 1 : num, -1);
        return 1;
    }
    if (!cur_ident(c, &s, &n)) return 0;
    if ((n == 4 && !memcmp(s, "True", 4)) || (n == 4 && !memcmp(s, "true", 4))) buf_add(o, "true", 4);
    else if ((n == 5 && !memcmp(s, "False", 5)) || (n == 5 && !memcmp(s, "false", 5))) buf_add(o, "false", 5);
    else if ((n == 4 && !memcmp(s, "None", 4)) || (n == 4 && !memcmp(s, "null", 4))) buf_add(o, "null", 4);
    else return 0;
    return 1;
}

static void random_id(char *out, int n) {
    static const char al[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    for (int i = 0; i < n; i++) {
        S.rng ^= S.rng << 13; S.rng ^= S.rng >> 7; S.rng ^= S.rng << 17;
        out[i] = al[S.rng % 62];
    }
    out[n] = 0;
}

/* "[f(a='x', b=1), g()]" -> OpenAI tool_calls array elements appended to `out`. */
static int parse_tool_calls(const char *s, int n, Buf *out, int *count) {
    Cur c = { s, s + n };
    Buf tmp = { 0 };
    int k = *count;
    cur_ws(&c);
    int bracket = c.p < c.e && *c.p == '[';
    if (bracket) c.p++;
    for (;;) {
        const char *name;
        int nl;
        if (!cur_ident(&c, &name, &nl)) goto fail;
        cur_ws(&c);
        if (c.p >= c.e || *c.p != '(') goto fail;
        c.p++;
        Buf args = { 0 };
        buf_add(&args, "{", 1);
        for (int first = 1;; first = 0) {
            cur_ws(&c);
            if (c.p < c.e && *c.p == ')') { c.p++; break; }
            if (!first) {
                if (c.p >= c.e || *c.p != ',') { buf_free(&args); goto fail; }
                c.p++;
                buf_add(&args, ",", 1);
            }
            const char *an;
            int al;
            if (!cur_ident(&c, &an, &al)) { buf_free(&args); goto fail; }
            cur_ws(&c);
            if (c.p >= c.e || *c.p != '=') { buf_free(&args); goto fail; }
            c.p++;
            buf_json_str(&args, an, al);
            buf_add(&args, ":", 1);
            if (!py_value(&c, &args, 0)) { buf_free(&args); goto fail; }
        }
        buf_add(&args, "}", 1);
        char id[32];
        memcpy(id, "call_", 5);
        random_id(id + 5, 24);
        if (tmp.n || k) buf_add(&tmp, ",", 1);
        buf_printf(&tmp, "{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":", k++, id);
        buf_json_str(&tmp, name, nl);
        buf_add(&tmp, ",\"arguments\":", -1);
        buf_json_str(&tmp, args.s, args.n);
        buf_add(&tmp, "}}", 2);
        buf_free(&args);
        cur_ws(&c);
        if (c.p < c.e && *c.p == ',') { c.p++; continue; }
        break;
    }
    cur_ws(&c);
    if (bracket) {
        if (c.p >= c.e || *c.p != ']') goto fail;
        c.p++;
    }
    cur_ws(&c);
    if (c.p != c.e) goto fail;
    if (tmp.n) buf_add(out, tmp.s, tmp.n);
    buf_free(&tmp);
    *count = k;
    return 1;
fail:
    buf_free(&tmp);
    return 0;
}

/* The JSON-schema type of parameter key of function name among the request's tools, or NULL */
static const char *param_type(const Json *tools, const char *name, int nl, const char *key, int kl) {
    for (const Json *t = tools && tools->t == J_ARR ? tools->child : NULL; t; t = t->next) {
        const Json *f = json_get(t, "function");
        const char *fn = json_str(json_get(f, "name"), NULL);
        if (!fn || (int)strlen(fn) != nl || memcmp(fn, name, (size_t)nl)) continue;
        const Json *props = json_get(json_get(f, "parameters"), "properties");
        for (const Json *q = props && props->t == J_OBJ ? props->child : NULL; q; q = q->next)
            if (q->key && (int)strlen(q->key) == kl && !memcmp(q->key, key, (size_t)kl)) return json_str(json_get(q, "type"), NULL);
        return NULL;
    }
    return NULL;
}

/* LFM3 / Qwen: "\n<function=name>\n<parameter=k>\nvalue\n</parameter>\n</function>\n" (the text
 * between <tool_call> and </tool_call>) -> one OpenAI tool_calls element appended to `out`. A
 * parameter the tool declares as a string stays a string ("570", "0042"); otherwise a value that
 * is valid JSON other than a string (number, true, object...) keeps its type, and anything else
 * is a string. */
static int parse_tool_call_xml(const char *s, int n, const Json *tools, Buf *out, int *count) {
    const char *e = s + n, *p = find_in(s, n, "<function=");
    if (!p) return 0;
    p += 10;
    const char *ne = memchr(p, '>', (size_t)(e - p));
    if (!ne || ne == p) return 0;
    const char *name = p;
    const int nl = (int)(ne - p);
    p = ne + 1;
    Buf args = { 0 };
    buf_add(&args, "{", 1);
    int nargs = 0;
    for (;;) {
        while (p < e && isspace((unsigned char)*p)) p++;
        if (e - p >= 11 && !memcmp(p, "</function>", 11)) { p += 11; break; }
        if (e - p < 11 || memcmp(p, "<parameter=", 11)) { buf_free(&args); return 0; }
        p += 11;
        const char *ke = memchr(p, '>', (size_t)(e - p));
        if (!ke || ke == p) { buf_free(&args); return 0; }
        const char *key = p;
        const int kl = (int)(ke - p);
        p = ke + 1;
        const char *ve = find_in(p, (int)(e - p), "</parameter>");
        if (!ve) { buf_free(&args); return 0; }
        const char *v = p;
        int vl = (int)(ve - p);
        p = ve + 12;
        /* the template writes "\n" + value + "\n" */
        if (vl > 0 && v[0] == '\n') { v++; vl--; }
        if (vl > 0 && v[vl - 1] == '\n') vl--;
        if (nargs++) buf_add(&args, ",", 1);
        buf_json_str(&args, key, kl);
        buf_add(&args, ":", 1);
        char err[8];
        const char *ty = param_type(tools, name, nl, key, kl);
        Json *j = vl > 0 && !(ty && !strcmp(ty, "string")) ? json_parse(v, vl, err, sizeof(err)) : NULL;
        if (j && j->t != J_STR) json_write(&args, j);
        else buf_json_str(&args, v, vl);
        json_free(j);
    }
    while (p < e && isspace((unsigned char)*p)) p++;
    if (p != e) { buf_free(&args); return 0; }
    buf_add(&args, "}", 1);
    char id[32];
    memcpy(id, "call_", 5);
    random_id(id + 5, 24);
    const int k = *count;
    if (k) buf_add(out, ",", 1);
    buf_printf(out, "{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":", k, id);
    buf_json_str(out, name, nl);
    buf_add(out, ",\"arguments\":", -1);
    buf_json_str(out, args.s, args.n);
    buf_add(out, "}}", 2);
    buf_free(&args);
    *count = k + 1;
    return 1;
}

/* Inkling: {"name":"f","args":{...}} (the text between <|content_invoke_tool_json|> and
 * <|end_message|>) -> one OpenAI tool_calls element appended to `out`; name: the block header's */
static int parse_tool_call_inkling(const char *s, int n, const char *name, Buf *out, int *count) {
    char err[64];
    Json *j = json_parse(s, n, err, sizeof(err));
    const Json *args = json_get(j, "args");
    const char *fn = json_str(json_get(j, "name"), name);
    if (!j || !fn || !*fn || (args && args->t != J_OBJ)) { json_free(j); return 0; }
    Buf a = { 0 };
    if (args) json_write(&a, args);
    else buf_add(&a, "{}", 2);
    char id[32];
    memcpy(id, "call_", 5);
    random_id(id + 5, 24);
    const int k = *count;
    if (k) buf_add(out, ",", 1);
    buf_printf(out, "{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":", k, id);
    buf_json_str(out, fn, -1);
    buf_add(out, ",\"arguments\":", -1);
    buf_json_str(out, a.s, a.n);
    buf_add(out, "}}", 2);
    buf_free(&a);
    json_free(j);
    *count = k + 1;
    return 1;
}

/* ------------------------------------------------------------------ generation */

int think_parse(const char *s, int *budget) {
    if (!strcmp(s, "off") || !strcmp(s, "none")) *budget = THINK_OFF;
    else if (!strcmp(s, "low") || !strcmp(s, "minimal")) *budget = 512;
    else if (!strcmp(s, "medium")) *budget = 2048;
    else if (!strcmp(s, "high")) *budget = THINK_FULL;
    else if (isdigit((unsigned char)s[0])) *budget = atoi(s) > 0 ? atoi(s) : THINK_OFF;
    else return 0;
    return 1;
}

/* The generation prompt with the reasoning off. LFM3's template writes "<think></think>"
 * (enable_thinking=false), but with it LFM3 often reasons anyway inside the answer; one newline
 * inside the block avoids most of that (measured: 13 of 30 GSM8K answers reasoned, then 3).
 * LFM2.5 has no switch in its template; the plain empty block works best for it. Qwen: its template's. */
const char *think_off_prompt(int family) {
    return family == CHAT_INKLING ? "" : family == CHAT_QWEN || family == CHAT_MINICPM ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
           : family == CHAT_LFM3 ? "<|im_start|>assistant\n<think>\n</think>\n" : "<|im_start|>assistant\n<think></think>";
}

const char *think_on_prompt(int family) {
    return family == CHAT_INKLING ? "" : family == CHAT_QWEN || family == CHAT_MINICPM ? "<|im_start|>assistant\n<think>\n"
                                                                                       : "<|im_start|>assistant\n<think>";
}

int chat_family(const Model *m) {
    return !strcmp(m->arch, "qwen35moe") ? CHAT_QWEN : !strcmp(m->arch, "qwen4exp") ? CHAT_QWEN4
           : !strcmp(m->arch, "lfm3") ? CHAT_LFM3 : !strcmp(m->arch, "inkling2_loop") ? CHAT_INKLING
           : !strcmp(m->arch, "minicpm5_moe") ? CHAT_MINICPM : CHAT_LFM2;
}

int template_reasons(const Model *m) {
    uint64_t tl;
    const char *tpl = gguf_get_str(&m->gguf, "tokenizer.chat_template", &tl);
    if (!strcmp(m->arch, "lfm2")) return 0;   /* dense LFM2.5: the template has no think tags */
    if (strcmp(m->arch, "lfm3")) return 1;    /* LFM2.5 MoE: no switch in the template, but it reasons */
    return !tpl || find_in(tpl, (int)tl, "enable_thinking") != NULL;
}

/* Dense LFM2.5: the template ends with a plain assistant prompt; the model may open <think> itself. */
int template_selfthink(const Model *m) { return !strcmp(m->arch, "lfm2"); }

int template_omni(const Model *m) {
    if (strcmp(m->arch, "lfm3") || m->decision) return 0;
    uint64_t tl;
    const char *tpl = gguf_get_str(&m->gguf, "tokenizer.chat_template", &tl);
    return tpl && find_in(tpl, (int)tl, "<|vision_start|><|audio|><|vision_end|>") != NULL;
}

const char *audio_markup(int omni) { return omni ? "<|vision_start|><|audio|><|vision_end|>" : "<|audio|>"; }

const char *plain_prompt(int omni) { return omni ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n"; }

int *embed_tokens(const Tokenizer *tk, const Model *m, const char *text, int max, int *n, int *cut) {
    const int len = (int)strlen(text), bos = m->add_bos && tok_bos(tk) >= 0;
    int cap = len + 8;
    int *v = (int *)malloc(sizeof(int) * (size_t)cap);
    int k = tok_encode(tk, text, len, 1, v + bos, cap - bos);
    if (k > cap - bos) {
        cap = k + bos;
        v = (int *)realloc(v, sizeof(int) * (size_t)cap);
        k = tok_encode(tk, text, len, 1, v + bos, cap - bos);
    }
    if (bos) v[0] = tok_bos(tk);
    *n = k + bos;
    *cut = *n > max;
    if (*cut) *n = max;
    return v;
}

/* Closing with a sentence (the budget-forcing one from Qwen3) or with a bare </think> measured the
 * same on MATH; the sentence gives the answer a cleaner start. */
const char *think_close(void) {
    return "\n\nConsidering the limited time, I have to give the solution based on the thinking directly now.\n"
           "</think>\n\n";
}

enum { ST_THINK, ST_CONTENT, ST_TOOL, ST_HEAD };   /* ST_HEAD: Inkling, after a block header (a tool's name) */
enum { FIN_NONE, FIN_STOP, FIN_LENGTH, FIN_TOOLS, FIN_ABORT };

typedef struct {
    Conn *c;
    int chat, stream, include_usage, progress;
    int max_tokens;
    SamplerParams sp;
    char *stops[MAX_STOPS];
    int nstops;
    char id[48];
    long long created;
    /* output */
    int state, skip_ws, finish;
    Buf reasoning, content, toolraw, calls;
    int rsent, csent, ncalls, calls_sent, calls_off;
    int n_prompt, n_reused, n_gen;
    int think_budget, n_think;  /* THINK_FULL / THINK_OFF / tokens; reasoning tokens so far */
    double t_prompt, t_gen;
    const Json *tools;          /* the request's tools: the types of their parameters (XML calls) */
    char tname[128];            /* Inkling: the tool named by the current block's header */
} Gen;

static const char *finish_name(int f) {
    switch (f) {
    case FIN_LENGTH: return "length";
    case FIN_TOOLS: return "tool_calls";
    default: return "stop";
    }
}

/* Bytes of s[0..n) that end on a complete UTF-8 character. */
static int utf8_complete(const char *s, int n) {
    for (int back = 1; back <= 4 && back <= n; back++) {
        unsigned char ch = (unsigned char)s[n - back];
        if ((ch & 0xC0) == 0x80) continue;
        int need = ch < 0x80 ? 1 : (ch >> 5) == 6 ? 2 : (ch >> 4) == 14 ? 3 : (ch >> 3) == 30 ? 4 : 1;
        return need > back ? n - back : n;
    }
    return n;
}

static void chunk_open(Gen *g, Buf *b) {
    buf_add(b, "data: {\"id\":", -1);
    buf_json_str(b, g->id, -1);
    buf_printf(b, ",\"object\":\"%s\",\"created\":%lld,\"model\":", g->chat ? "chat.completion.chunk" : "text_completion",
               g->created);
    buf_json_str(b, S.cfg.alias, -1);
    buf_add(b, ",\"system_fingerprint\":\"pithos\",\"choices\":[", -1);
}

static void send_delta(Gen *g, const char *field, const char *s, int n) {
    Buf b = { 0 };
    chunk_open(g, &b);
    if (g->chat) {
        buf_printf(&b, "{\"index\":0,\"delta\":{\"%s\":", field);
        buf_json_str(&b, s, n);
        buf_add(&b, "},\"logprobs\":null,\"finish_reason\":null}]}\n\n", -1);
    } else {
        buf_add(&b, "{\"index\":0,\"text\":", -1);
        buf_json_str(&b, s, n);
        buf_add(&b, ",\"logprobs\":null,\"finish_reason\":null}]}\n\n", -1);
    }
    conn_send(g->c, b.s, b.n);
    buf_free(&b);
}

static void timings_json(Gen *g, Buf *b) {
    int pn = g->n_prompt - g->n_reused;
    buf_printf(b,
               "{\"cache_n\":%d,\"prompt_n\":%d,\"prompt_ms\":%.3f,\"prompt_per_second\":%.3f,"
               "\"predicted_n\":%d,\"predicted_ms\":%.3f,\"predicted_per_second\":%.3f}",
               g->n_reused, pn, g->t_prompt * 1e3, pn / (g->t_prompt > 0 ? g->t_prompt : 1e-9), g->n_gen, g->t_gen * 1e3,
               g->n_gen / (g->t_gen > 0 ? g->t_gen : 1e-9));
}

static void usage_json(Gen *g, Buf *b) {
    buf_printf(b, "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
                  "\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
               g->n_prompt, g->n_gen, g->n_prompt + g->n_gen, g->n_reused);
}

/* Longest suffix of s[0..n) that is a proper prefix of a stop string (must be held back). */
static int stop_holdback(Gen *g, const char *s, int n) {
    int hold = 0;
    for (int i = 0; i < g->nstops; i++) {
        int sl = (int)strlen(g->stops[i]);
        for (int k = sl - 1; k > hold; k--)
            if (k <= n && !memcmp(s + n - k, g->stops[i], (size_t)k)) { hold = k; break; }
    }
    return hold;
}

/* Send what is ready. final: no more text will come. */
static void flush_text(Gen *g, int final) {
    int r = final ? g->reasoning.n : utf8_complete(g->reasoning.s, g->reasoning.n);
    if (r > g->rsent) {
        if (g->stream) send_delta(g, "reasoning_content", g->reasoning.s + g->rsent, r - g->rsent);
        g->rsent = r;
    }
    int cn = g->content.n;
    if (!final) cn = utf8_complete(g->content.s, cn - stop_holdback(g, g->content.s, cn));
    if (cn > g->csent) {
        if (g->stream) send_delta(g, g->chat ? "content" : "text", g->content.s + g->csent, cn - g->csent);
        g->csent = cn;
    }
    if (g->ncalls > g->calls_sent) {
        if (g->stream) {
            Buf b = { 0 };
            chunk_open(g, &b);
            buf_add(&b, "{\"index\":0,\"delta\":{\"tool_calls\":[", -1);
            /* calls completed since the last flush (the buffer is a comma-separated list) */
            int off = g->calls_off;
            if (off < g->calls.n && g->calls.s[off] == ',') off++;
            buf_add(&b, g->calls.s + off, g->calls.n - off);
            buf_add(&b, "]},\"logprobs\":null,\"finish_reason\":null}]}\n\n", -1);
            conn_send(g->c, b.s, b.n);
            buf_free(&b);
        }
        g->calls_sent = g->ncalls;
        g->calls_off = g->calls.n;
    }
}

/* Inkling's block tokens; 0 when tok is none of them */
static int on_token_inkling(Gen *g, int tok) {
    if (tok == S.t_ik_head) {
        g->state = ST_HEAD;
        g->toolraw.n = 0;
    } else if (tok == S.t_ik_think) {
        g->state = ST_THINK;
    } else if (tok == S.t_ik_text) {
        g->state = ST_CONTENT;
    } else if (tok == S.t_ik_tool) {
        const char *s = g->toolraw.s ? g->toolraw.s : "";
        int n = g->toolraw.n;
        trim_view(&s, &n);
        snprintf(g->tname, sizeof(g->tname), "%.*s", n, s);
        g->toolraw.n = 0;
        g->state = ST_TOOL;
    } else if (tok == S.t_ik_end) {
        if (g->state == ST_TOOL) {
            const int before = g->calls.n;
            if (!parse_tool_call_inkling(g->toolraw.s ? g->toolraw.s : "", g->toolraw.n, g->tname, &g->calls, &g->ncalls)) {
                g->calls.n = before;
                buf_add(&g->content, g->toolraw.s ? g->toolraw.s : "", g->toolraw.n);   /* not parseable: keep it visible */
            }
        }
        g->state = ST_CONTENT;   /* between blocks: stray text is content */
    } else {
        return 0;
    }
    return 1;
}

/* Appends a token's text to the right channel. Returns 1 when generation must stop. */
static int on_token(Gen *g, int tok) {
    if (g->chat && S.ik && on_token_inkling(g, tok)) return 0;
    if (S.ik) goto text;
    if (g->chat && tok == S.t_think_start && g->state == ST_CONTENT && !g->content.n && !g->ncalls) {
        g->state = ST_THINK;   /* the model opens its reasoning itself (after audio) */
        return 0;
    }
    if (g->chat && tok == S.t_think_end && g->state == ST_THINK) {
        g->state = ST_CONTENT;
        g->skip_ws = 1;
        return 0;
    }
    if (g->chat && tok == S.t_think_end && g->state == ST_CONTENT) {
        /* The model reasoned inside the answer (reasoning off, or past its budget) and closed it
         * now: what it wrote so far was reasoning, as the template's split("</think>")[-1] reads
         * it. Streaming clients already have that text as content: content_to_reasoning tells them. */
        flush_text(g, 0);
        const int unsent = g->content.n - g->csent; /* held back: it goes out as reasoning */
        buf_add(&g->reasoning, g->content.s ? g->content.s : "", g->content.n);
        g->rsent = g->reasoning.n - unsent;
        g->content.n = 0;
        g->csent = 0;
        g->skip_ws = 1;
        if (g->stream) send_delta(g, "content_to_reasoning", "", 0);
        return 0;
    }
    if (g->chat && tok == S.t_tc_start && g->state != ST_TOOL) {
        g->state = ST_TOOL;
        g->toolraw.n = 0;
        return 0;
    }
    if (g->chat && tok == S.t_tc_end && g->state == ST_TOOL) {
        int calls_before = g->calls.n;
        const char *raw = g->toolraw.s ? g->toolraw.s : "";
        if (!(S.minicpm ? parse_tool_call_minicpm(raw, g->toolraw.n, g->tools, &g->calls, &g->ncalls)
              : S.lfm3 || S.qwen ? parse_tool_call_xml(raw, g->toolraw.n, g->tools, &g->calls, &g->ncalls)
                                 : parse_tool_calls(raw, g->toolraw.n, &g->calls, &g->ncalls))) {
            g->calls.n = calls_before;
            buf_add(&g->content, S.minicpm ? "<function" : S.lfm3 || S.qwen ? "<tool_call>" : "<|tool_call_start|>", -1); /* not parseable: keep it visible */
            buf_add(&g->content, raw, g->toolraw.n);
            buf_add(&g->content, S.minicpm ? "</function>" : S.lfm3 || S.qwen ? "</tool_call>" : "<|tool_call_end|>", -1);
        }
        g->state = ST_CONTENT;
        return 0;
    }
text:
    /* MiniCPM5's <param and </param> are control tokens of its vocabulary, part of the call */
    if (tok_is_control(S.tk, tok) && !(S.minicpm && g->state == ST_TOOL)) return 0;
    int pl;
    const char *piece = tok_piece(S.tk, tok, &pl);
    if (g->state == ST_THINK) { buf_add(&g->reasoning, piece, pl); return 0; }
    if (g->state == ST_TOOL || g->state == ST_HEAD) { buf_add(&g->toolraw, piece, pl); return 0; }
    if (g->skip_ws) {
        while (pl > 0 && (*piece == '\n' || *piece == ' ' || *piece == '\r' || *piece == '\t')) { piece++; pl--; }
        if (pl == 0) return 0;
        g->skip_ws = 0;
    }
    int before = g->content.n;
    buf_add(&g->content, piece, pl);
    for (int i = 0; i < g->nstops; i++) {
        int sl = (int)strlen(g->stops[i]);
        int from = before - sl + 1;
        if (from < 0) from = 0;
        for (int p = from; p + sl <= g->content.n; p++)
            if (!memcmp(g->content.s + p, g->stops[i], (size_t)sl)) {
                g->content.n = p;
                g->content.s[p] = 0;
                return 1;
            }
    }
    return 0;
}

static void send_progress(Gen *g, int done, int total) {
    Buf b = { 0 };
    chunk_open(g, &b);
    buf_printf(&b, "],\"prompt_progress\":{\"total\":%d,\"cache\":%d,\"processed\":%d,\"time_ms\":%.0f}}\n\n", total,
               g->n_reused, done, g->t_prompt * 1e3);
    conn_send(g->c, b.s, b.n);
    buf_free(&b);
}

/* Process the prompt after the reused prefix, with checkpoints at message boundaries. */
static float *prefill(Gen *g, const Toks *t, const int *bounds, int nb) {
    double t0 = time_sec();
    int cur = pcache_prepare(S.pc, t->v, t->n, 0);
    g->n_reused = cur;
    float *lg = NULL;
    int bi = 0;
    if (g->stream && g->progress) send_progress(g, cur, t->n);
    while (cur < t->n) {
        while (bi < nb && bounds[bi] <= cur) bi++;
        int end = t->n;
        if (bi < nb && bounds[bi] < end) end = bounds[bi];
        if (end - cur > PREFILL_PIECE) end = cur + PREFILL_PIECE;
        lg = pcache_feed(S.pc, t->v + cur, end - cur);
        if (!lg) return NULL;
        cur = end;
        if (bi < nb && cur == bounds[bi]) pcache_checkpoint(S.pc);
        g->t_prompt = time_sec() - t0;
        if (g->stream && g->progress) send_progress(g, cur, t->n);
        if (conn_gone(g->c)) { g->finish = FIN_ABORT; return NULL; }
    }
    g->t_prompt = time_sec() - t0;
    return lg;
}

static void generate(Gen *g, float *lg, const Toks *prompt) {
    Sampler smp;
    sampler_init(&smp, &g->sp, S.m->n_vocab);
    int sp[4];
    sampler_ban(&smp, sp, tok_speech_ids(S.tk, sp));
    if (g->chat && !S.reasons && !S.selfthink && g->think_budget == THINK_OFF) {   /* no reasoning of its own */
        const int th[2] = { S.t_think_start, S.t_think_end };
        sampler_ban(&smp, th, 2);
    }
    int from = prompt->n > g->sp.repeat_last_n ? prompt->n - g->sp.repeat_last_n : 0;
    for (int i = from; i < prompt->n; i++) sampler_accept(&smp, prompt->v[i]);
    sampler_output(&smp);
    double t0 = time_sec();
    int limit = g->max_tokens > 0 ? g->max_tokens : ctx_n_ctx(S.ctx);
    g->finish = FIN_LENGTH;
    for (int i = 0; i < limit; i++) {
        int tok = sampler_sample(&smp, lg);
        g->n_gen++;
        if (tok == S.t_im_end || tok == S.t_eot || tok == S.t_eos) { g->finish = FIN_STOP; break; }
        if (on_token(g, tok)) { g->finish = FIN_STOP; break; }
        flush_text(g, 0);
        if (g->c->dead || ((i & 7) == 7 && conn_gone(g->c))) { g->finish = FIN_ABORT; break; }
        sampler_accept(&smp, tok);
        if (ctx_pos(S.ctx) + 1 >= ctx_n_ctx(S.ctx)) break;
        lg = pcache_feed(S.pc, &tok, 1);
        if (!lg) break;
        if (!S.ik && g->state == ST_THINK && g->think_budget > 0 && ++g->n_think >= g->think_budget) {
            /* reasoning budget spent: close the reasoning ourselves, the model continues with the answer */
            Toks close = { 0 };
            toks_text(&close, think_close(), -1);
            if (ctx_pos(S.ctx) + close.n + 1 >= ctx_n_ctx(S.ctx)) { free(close.v); break; }
            for (int k = 0; k < close.n; k++) {
                on_token(g, close.v[k]);
                sampler_accept(&smp, close.v[k]);
            }
            flush_text(g, 0);
            g->n_gen += close.n;
            i += close.n;
            lg = pcache_feed(S.pc, close.v, close.n);
            free(close.v);
            if (!lg) break;
        }
    }
    if (g->state == ST_TOOL) {
        /* unterminated tool call block: show it as text */
        if (!S.ik) buf_add(&g->content, S.minicpm ? "<function" : S.lfm3 || S.qwen ? "<tool_call>" : "<|tool_call_start|>", -1);
        buf_add(&g->content, g->toolraw.s ? g->toolraw.s : "", g->toolraw.n);
    }
    if (g->finish == FIN_STOP && g->ncalls) g->finish = FIN_TOOLS;
    if (!g->content.s) buf_add(&g->content, "", 0);
    if (!g->reasoning.s) buf_add(&g->reasoning, "", 0);
    g->t_gen = time_sec() - t0;
    sampler_free(&smp);
}

/* ------------------------------------------------------------------ spoken answers */

static void b64_encode(Buf *b, const unsigned char *d, size_t n) {
    static const char tab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    char q[4];
    for (size_t i = 0; i < n; i += 3) {
        const unsigned v = (unsigned)d[i] << 16 | (i + 1 < n ? (unsigned)d[i + 1] << 8 : 0) | (i + 2 < n ? d[i + 2] : 0);
        q[0] = tab[v >> 18 & 63];
        q[1] = tab[v >> 12 & 63];
        q[2] = i + 1 < n ? tab[v >> 6 & 63] : '=';
        q[3] = i + 2 < n ? tab[v & 63] : '=';
        buf_add(b, q, 4);
    }
}

/* n samples of speech as an SSE event: delta.audio.data, base64 of 16-bit 24 kHz mono PCM */
static void send_audio(Gen *g, const float *pcm, int n) {
    if (n <= 0 || !g->stream) return;
    unsigned char *raw = (unsigned char *)malloc(2 * (size_t)n);
    for (int i = 0; i < n; i++) {
        float x = pcm[i] * 32767.f;
        x = x > 32767.f ? 32767.f : x < -32768.f ? -32768.f : x;
        const short v = (short)lrintf(x);
        raw[2 * i] = (unsigned char)v;
        raw[2 * i + 1] = (unsigned char)((unsigned short)v >> 8);
    }
    Buf b = { 0 };
    chunk_open(g, &b);
    buf_add(&b, "{\"index\":0,\"delta\":{\"audio\":{\"data\":\"", -1);
    b64_encode(&b, raw, 2 * (size_t)n);
    buf_add(&b, "\"}},\"logprobs\":null,\"finish_reason\":null}]}\n\n", -1);
    conn_send(g->c, b.s, b.n);
    buf_free(&b);
    free(raw);
}

/* The model's interleaved answer (prompt ending with <|mixed_start|>): 6 text tokens, then 12
 * frames of speech, and so on; <|text_end|> ends the text, the speech goes on to its end code,
 * after which the model writes text again (usually <|im_end|>). As generate() in the reference.
 * The text streams as content (the captions), the speech as audio. */
/* free_start: the prompt ends before the speech marker (tools): the model starts in text and may open speech
 * with <|mixed_start|> or <|audio_start|>, or call a tool. */
static void generate_voice(Gen *g, float *lg, const Toks *prompt, int free_start) {
    enum { TEXT, AUDIO, MIXED };
    Sampler smp;
    sampler_init(&smp, &g->sp, S.m->n_vocab);
    const int ban[2] = { S.t_audio, S.t_audio_out };   /* placeholders, never sampled */
    sampler_ban(&smp, ban, 2);
    int from = prompt->n > g->sp.repeat_last_n ? prompt->n - g->sp.repeat_last_n : 0;
    for (int i = from; i < prompt->n; i++)
        if (prompt->v[i] >= 0) sampler_accept(&smp, prompt->v[i]);
    Speech *sp = S.cfg.speech;
    SpeechParams spp = speech_params(sp);
    uint64_t rng = S.rng = S.rng * 6364136223846793005ull + 1442695040888963407ull;
    float *pcm = (float *)malloc(sizeof(float) * 2 * SPEECH_FRAME);
    float *row = (float *)malloc(sizeof(float) * (size_t)S.m->dim);
    ctx_set_embeds(S.ctx, row, 1);
    speech_reset(sp);
    int mode = free_start ? TEXT : MIXED, slots = 6, speaking = 0, text_done = 0, frames = 0, in_speech = 0;
    const float *h = ctx_hidden(S.ctx);
    const int limit = g->max_tokens > 0 ? g->max_tokens : ctx_n_ctx(S.ctx);
    const double t0 = time_sec();
    double tt[5] = { 0 };   /* PITHOS_SPEECH_PROFILE: text steps, depth decoder, codec, sending, audio steps of the model */
    g->finish = FIN_LENGTH;
    for (int i = 0; i < limit && lg && h; i++) {
        const int interleaving = mode == MIXED;
        double ta = time_sec();
        if (mode == TEXT || (interleaving && !speaking)) {
            const int tok = sampler_sample(&smp, lg);
            g->n_gen++;
            if (tok == S.t_im_end || tok == S.t_eot || tok == S.t_eos) { g->finish = FIN_STOP; break; }
            if (interleaving && tok == S.t_text_end) {
                text_done = 1;
                speaking = 1;
            } else if (!interleaving && tok == S.t_text_end && !(free_start && g->state == ST_TOOL)) {
                g->finish = FIN_STOP;
                break;
            } else if (!interleaving && tok == S.t_audio_start) {
                mode = AUDIO;
            } else if (!interleaving && tok == S.t_mixed_start) {
                mode = MIXED;
                slots = 6;
                speaking = text_done = 0;
            } else {
                on_token(g, tok);
                flush_text(g, 0);
            }
            sampler_accept(&smp, tok);
            if (ctx_pos(S.ctx) + 1 >= ctx_n_ctx(S.ctx)) break;
            lg = pcache_feed(S.pc, &tok, 1);
            tt[0] += time_sec() - ta;
        } else {
            int codes[SPEECH_CODEBOOKS];
            const int eos = speech_frame(sp, h, &spp, &rng, codes);
            double tb = time_sec();
            tt[1] += tb - ta;
            frames++;
            int np;
            if (eos) {   /* the end of this stretch of speech: its tail, and back to text */
                np = speech_flush(sp, pcm);
                in_speech = 0;
                mode = TEXT;
                speaking = 0;
            } else {
                np = speech_decode(sp, codes, pcm);
                in_speech = 1;
            }
            double tc = time_sec();
            tt[2] += tc - tb;
            send_audio(g, pcm, np);
            double td = time_sec();
            tt[3] += td - tc;
            speech_embed(sp, codes, row);
            if (ctx_pos(S.ctx) + 1 >= ctx_n_ctx(S.ctx)) break;
            const int id = -1;
            lg = pcache_feed(S.pc, &id, 1);
            tt[4] += time_sec() - td;
        }
        h = ctx_hidden(S.ctx);
        if (interleaving && !text_done && --slots == 0) {
            speaking = !speaking;
            slots = speaking ? 12 : 6;
        }
        if (g->c->dead || ((i & 7) == 7 && conn_gone(g->c))) { g->finish = FIN_ABORT; break; }
    }
    if (in_speech) send_audio(g, pcm, speech_flush(sp, pcm));   /* stopped mid-speech */
    else speech_reset(sp);
    if (g->finish == FIN_STOP && g->ncalls) g->finish = FIN_TOOLS;
    ctx_set_embeds(S.ctx, NULL, 0);
    if (!g->content.s) buf_add(&g->content, "", 0);
    if (!g->reasoning.s) buf_add(&g->reasoning, "", 0);
    g->t_gen = time_sec() - t0;
    if (S.cfg.verbose) fprintf(stderr, "  spoken answer: %d frames (%.1f s)\n", frames, frames * 0.08);
    if (getenv("PITHOS_SPEECH_PROFILE"))
        fprintf(stderr, "  text steps %.0f ms | per frame: depth %.1f ms, codec %.1f ms, sending %.1f ms, model %.1f ms\n",
                1e3 * tt[0], 1e3 * tt[1] / (frames ? frames : 1), 1e3 * tt[2] / (frames ? frames : 1),
                1e3 * tt[3] / (frames ? frames : 1), 1e3 * tt[4] / (frames ? frames : 1));
    sampler_free(&smp);
    free(pcm);
    free(row);
}

static void send_final(Gen *g) {
    Buf b = { 0 };
    if (g->stream) {
        flush_text(g, 1);
        chunk_open(g, &b);
        if (g->chat) buf_printf(&b, "{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":\"%s\"}]", finish_name(g->finish));
        else buf_printf(&b, "{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"%s\"}]", finish_name(g->finish));
        buf_add(&b, ",\"timings\":", -1);
        timings_json(g, &b);
        buf_add(&b, "}\n\n", -1);
        if (g->include_usage) {
            chunk_open(g, &b);
            buf_add(&b, "],\"usage\":", -1);
            usage_json(g, &b);
            buf_add(&b, ",\"timings\":", -1);
            timings_json(g, &b);
            buf_add(&b, "}\n\n", -1);
        }
        buf_add(&b, "data: [DONE]\n\n", -1);
        conn_send(g->c, b.s, b.n);
        buf_free(&b);
        return;
    }
    buf_add(&b, "{\"id\":", -1);
    buf_json_str(&b, g->id, -1);
    buf_printf(&b, ",\"object\":\"%s\",\"created\":%lld,\"model\":", g->chat ? "chat.completion" : "text_completion", g->created);
    buf_json_str(&b, S.cfg.alias, -1);
    buf_add(&b, ",\"system_fingerprint\":\"pithos\",\"choices\":[{\"index\":0,", -1);
    if (g->chat) {
        buf_add(&b, "\"message\":{\"role\":\"assistant\",\"content\":", -1);
        if (g->content.n || !g->ncalls) buf_json_str(&b, g->content.s, g->content.n);
        else buf_add(&b, "null", 4);
        if (g->reasoning.n) {
            buf_add(&b, ",\"reasoning_content\":", -1);
            buf_json_str(&b, g->reasoning.s, g->reasoning.n);
        }
        if (g->ncalls) {
            buf_add(&b, ",\"tool_calls\":[", -1);
            buf_add(&b, g->calls.s, g->calls.n);
            buf_add(&b, "]", 1);
        }
        buf_add(&b, "}", 1);
    } else {
        buf_add(&b, "\"text\":", -1);
        buf_json_str(&b, g->content.s, g->content.n);
    }
    buf_printf(&b, ",\"logprobs\":null,\"finish_reason\":\"%s\"}],\"usage\":", finish_name(g->finish));
    usage_json(g, &b);
    buf_add(&b, ",\"timings\":", -1);
    timings_json(g, &b);
    buf_add(&b, "}", 1);
    send_json(g->c, 200, &b);
    buf_free(&b);
}

static int parse_params(Gen *g, const Json *body, char *err, int errlen) {
    g->sp = S.cfg.sp;
    const Json *v;
    if ((v = json_get(body, "temperature")) && v->t == J_NUM) g->sp.temp = (float)v->num;
    if ((v = json_get(body, "top_p")) && v->t == J_NUM) g->sp.top_p = (float)v->num;
    if ((v = json_get(body, "top_k")) && v->t == J_NUM) g->sp.top_k = (int)v->num;
    if ((v = json_get(body, "min_p")) && v->t == J_NUM) g->sp.min_p = (float)v->num;
    if ((v = json_get(body, "repeat_penalty")) && v->t == J_NUM) g->sp.repeat_penalty = (float)v->num;
    if ((v = json_get(body, "repeat_last_n")) && v->t == J_NUM) g->sp.repeat_last_n = (int)v->num;
    if ((v = json_get(body, "presence_penalty")) && v->t == J_NUM) g->sp.presence_penalty = (float)v->num;
    if ((v = json_get(body, "seed")) && v->t == J_NUM) g->sp.seed = (uint64_t)v->num;
    if (g->sp.repeat_last_n < 0) g->sp.repeat_last_n = 64;
    g->max_tokens = S.cfg.n_predict;
    if ((v = json_get(body, "max_completion_tokens")) && v->t == J_NUM) g->max_tokens = (int)v->num;
    if ((v = json_get(body, "max_tokens")) && v->t == J_NUM) g->max_tokens = (int)v->num;
    if ((v = json_get(body, "n_predict")) && v->t == J_NUM) g->max_tokens = (int)v->num;
    g->stream = json_bool(json_get(body, "stream"), 0);
    g->include_usage = json_bool(json_get(json_get(body, "stream_options"), "include_usage"), 0);
    g->progress = json_bool(json_get(body, "return_progress"), 0);
    v = json_get(body, "stop");
    if (v && v->t == J_STR && v->len) g->stops[g->nstops++] = v->s;
    else if (v && v->t == J_ARR)
        for (const Json *s = v->child; s && g->nstops < MAX_STOPS; s = s->next)
            if (s->t == J_STR && s->len) g->stops[g->nstops++] = s->s;
    (void)err; (void)errlen;
    return 1;
}

/* MoE LFM2.5 with its reasoning off loses the thread on very short messages: "Hi" got answers to
 * questions nobody asked in about half of the tries on LFM2.5-8B, at any temperature but 0. Off
 * gives it this many tokens of reasoning instead, enough for a greeting or a simple request. */
#define LFM2_MIN_THINK 128

static int request_think_asked(const Json *body);

/* Reasoning for this request (see request_think_asked) */
static int request_think(const Json *body) {
    const int budget = request_think_asked(body);
    return budget == THINK_OFF && S.reasons && chat_family(S.m) == CHAT_LFM2 ? LFM2_MIN_THINK : budget;
}

/* What the request asks for: "thinking_budget" (tokens, 0 = off), then
 * chat_template_kwargs.enable_thinking=false, then "reasoning_effort" or "reasoning":{"effort"},
 * else the server default. */
static int request_think_asked(const Json *body) {
    const Json *v = json_get(body, "thinking_budget");
    if (v && v->t == J_NUM) return v->num > 0 ? (int)v->num : THINK_OFF;
    const Json *kw = json_get(json_get(body, "chat_template_kwargs"), "enable_thinking");
    if (kw && !json_bool(kw, 1)) return THINK_OFF;
    const char *effort = json_str(json_get(body, "reasoning_effort"), NULL);
    if (!effort) effort = json_str(json_get(json_get(body, "reasoning"), "effort"), NULL);
    int budget;
    if (S.omni) return THINK_OFF;   /* LFM3-Omni does not reason */
    if (effort && think_parse(effort, &budget)) return budget;
    return S.cfg.think_budget;
}

static void gen_free(Gen *g) {
    buf_free(&g->reasoning);
    buf_free(&g->content);
    buf_free(&g->toolraw);
    buf_free(&g->calls);
}

static int local_log;   /* server_log_local: log the in-process requests too */

void server_log_local(int on) { local_log = on; }

static void log_request(const char *what, Gen *g) {
    if (g->c->sink && !local_log) return; /* the in-process client shows its own statistics */
    int pn = g->n_prompt - g->n_reused;
    fprintf(stderr, "[%s] %s | prompt %d tok (%d cached, %d processed, %.1f tok/s) | answer %d tok, %.2f tok/s | %s\n",
            g->c->peer, what, g->n_prompt, g->n_reused, pn, pn / (g->t_prompt > 0 ? g->t_prompt : 1e-9), g->n_gen,
            g->n_gen / (g->t_gen > 0 ? g->t_gen : 1e-9), g->finish == FIN_ABORT ? "aborted" : finish_name(g->finish));
    const Stats *st = ctx_stats(S.ctx);
    if (S.m->xc && st->xc_hits + st->xc_misses)   /* --stream-experts, since the start */
        fprintf(stderr, "    experts: %.1f%% already in memory | %.0f MB read from the file in %.1f s = %.0f MB/s\n",
                100.0 * st->xc_hits / (st->xc_hits + st->xc_misses), st->xc_bytes / 1048576.0, st->t_xc_read,
                st->xc_bytes / 1048576.0 / (st->t_xc_read > 0 ? st->t_xc_read : 1e-9));
}

static void begin_gen(Gen *g, Conn *c, int chat) {
    memset(g, 0, sizeof(*g));
    g->c = c;
    g->chat = chat;
    g->created = (long long)time(NULL);
    char rid[32];
    random_id(rid, 24);
    snprintf(g->id, sizeof(g->id), "%s%s", chat ? "chatcmpl-" : "cmpl-", rid);
}

static void handle_chat(Conn *c, const Json *body) {
    char err[256] = "";
    const Json *messages = json_get(body, "messages");
    if (!messages || messages->t != J_ARR || messages->n == 0) {
        send_error(c, 400, "invalid_request_error", "'messages' must be a non-empty array");
        return;
    }
    Gen g;
    begin_gen(&g, c, 1);
    parse_params(&g, body, err, sizeof(err));
    const Json *kw = json_get(body, "chat_template_kwargs");
    int preserve = json_bool(json_get(kw, "preserve_thinking"), 0);
    g.think_budget = request_think(body);
    g.tools = json_get(body, "tools");
    if (g.think_budget == THINK_OFF && S.cfg.sp_auto && (S.qwen || S.minicpm)) {
        /* Qwen3.6's model card without reasoning: temperature 0.7, top-p 0.8 (unless the request sets them);
         * MiniCPM5's also top-k 20 and presence penalty 1.5 */
        const Json *v = json_get(body, "temperature");
        if (!v || v->t != J_NUM) g.sp.temp = 0.7f;
        v = json_get(body, "top_p");
        if (!v || v->t != J_NUM) g.sp.top_p = 0.8f;
        if (S.minicpm) {
            v = json_get(body, "top_k");
            if (!v || v->t != J_NUM) g.sp.top_k = 20;
            v = json_get(body, "presence_penalty");
            if (!v || v->t != J_NUM) g.sp.presence_penalty = 1.5f;
        }
    }
    if (g.think_budget == THINK_OFF || S.selfthink) {
        g.state = ST_CONTENT;
        g.skip_ws = 1; /* the answer usually starts with a newline after the generation prompt */
    }
    char effort[16];
    if (S.ik) {   /* the model opens its blocks itself; the reasoning setting is its effort level */
        t_effort = ik_effort_req(body, g.think_budget, effort, sizeof(effort));
        g.think_budget = THINK_FULL;
        g.state = ST_CONTENT;
        g.skip_ws = 0;
    }
    const Json *mods = json_get(body, "modalities");
    int voice = 0;
    for (const Json *mo = mods && mods->t == J_ARR ? mods->child : NULL; mo; mo = mo->next)
        voice |= mo->t == J_STR && !strcmp(mo->s, "audio");
    if (voice && (!S.cfg.speech || !g.stream)) {
        send_error(c, 400, "invalid_request_error", !S.cfg.speech ? "this model does not speak (it needs LFM3-Audio and its mmproj file)"
                                                                  : "spoken answers (modalities: audio) need \"stream\": true");
        gen_free(&g);
        return;
    }
    t_voice = voice;
    const int media = has_media_parts(messages);
    if (((media & 1) && !S.cfg.audio) || ((media & 2) && !S.cfg.vision)) {
        send_error(c, 400, "invalid_request_error", media & 1 && !S.cfg.audio ? "this model takes no audio (it needs LFM3-Audio or LFM3-Omni and its mmproj file)"
                                                                             : "this model reads no pictures or videos (it needs LFM3-Omni and its mmproj file)");
        gen_free(&g);
        return;
    }
    if (media) { /* the media are decoded while rendering and encoded with the model's threads: one request at a time */
        lock_acquire(S.lock);
        media_begin();
    }
    Toks t = { 0 };
    int *bounds = NULL, nb = 0;
    int rendered = render_chat(messages, json_get(body, "tools"), preserve, g.think_budget != THINK_OFF, &t, &bounds, &nb,
                               NULL, err, sizeof(err));
    const int first_user = t_first_user;
    t_voice = 0;
    t_effort = NULL;
    if (rendered && S.clip_err[0]) { snprintf(err, sizeof(err), "%s", S.clip_err); rendered = 0; }
    if (!rendered || t.n >= ctx_n_ctx(S.ctx)) {
        if (rendered) {
            snprintf(err, sizeof(err), "the conversation (%d tokens) exceeds the context size (%d tokens)", t.n, ctx_n_ctx(S.ctx));
            send_error(c, 400, "exceed_context_size_error", err);
        } else send_error(c, 400, "invalid_request_error", err[0] ? err : "cannot render the conversation");
        if (media) { media_end(); lock_release(S.lock); }
        free(t.v); free(bounds); gen_free(&g);
        return;
    }
    g.n_prompt = t.n;
    const char *dump = getenv("PITHOS_PROMPT_DUMP");   /* the prompt's token ids, -1 for each embedding */
    FILE *df = dump ? fopen(dump, "w") : NULL;
    if (df) {
        for (int i = 0; i < t.n; i++) fprintf(df, "%d%c", t.v[i] < 0 ? -1 : t.v[i], i + 1 < t.n ? ' ' : '\n');
        fclose(df);
    }
    if (media || voice) {
        g.state = ST_CONTENT;
        g.skip_ws = 1;
    }
    if (!media) lock_acquire(S.lock);
    S.busy = 1;
    if (media && !media_encode(err, sizeof(err))) {
        send_error(c, 400, "invalid_request_error", err);
        media_end();
        S.busy = 0;
        lock_release(S.lock);
        free(t.v); free(bounds); gen_free(&g);
        return;
    }
    if (media || voice || !json_bool(json_get(body, "cache_prompt"), 1)) pcache_clear(S.pc);
    if (voice) ctx_need_hidden(S.ctx, 1);
    if (g.stream) send_head(c, 200, "text/event-stream; charset=utf-8", -1);
    pcache_shared(S.pc, first_user);
    float *lg = prefill(&g, &t, bounds, nb);
    if (lg) {
        if (g.stream) {
            Buf b = { 0 };
            chunk_open(&g, &b);
            buf_add(&b, "{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null},\"logprobs\":null,\"finish_reason\":null}]}\n\n", -1);
            conn_send(c, b.s, b.n);
            buf_free(&b);
        }
        if (voice) generate_voice(&g, lg, &t, S.omni && truthy(g.tools));
        else generate(&g, lg, &t);
        send_final(&g);
    } else if (g.finish != FIN_ABORT) {
        if (g.stream) conn_send(c, "data: {\"error\":{\"code\":500,\"message\":\"context full\"}}\n\n", -1);
        else send_error(c, 500, "server_error", "context full");
    }
    conn_close(c);
    log_request("chat", &g);

    if (voice) ctx_need_hidden(S.ctx, 0);
    if (media || voice) {   /* the state holds this request's media: nothing to keep */
        pcache_clear(S.pc);
        if (media) media_end();
    } else if (lg) {
        /* rewrite the answer as the template renders past turns, then persist the session */
        double t0 = time_sec();
        Buf a = { 0 }, mj = { 0 };
        buf_add(&mj, "{\"role\":\"assistant\",\"content\":", -1);
        buf_json_str(&mj, g.content.s ? g.content.s : "", g.content.n);
        buf_add(&mj, ",\"reasoning_content\":", -1);
        buf_json_str(&mj, g.reasoning.s ? g.reasoning.s : "", g.reasoning.n);
        if (g.ncalls) {
            buf_add(&mj, ",\"tool_calls\":[", -1);
            buf_add(&mj, g.calls.s, g.calls.n);
            buf_add(&mj, "]", 1);
        }
        buf_add(&mj, "}", 1);
        /* the answer as the next request will send it back */
        Json *msg = json_parse(mj.s, mj.n, NULL, 0);
        int ok = msg != NULL;
        if (ok && S.ik) ok = render_message_inkling(&a, msg, messages, err, sizeof(err));
        else if (ok && S.qwen4) ok = render_assistant_qwen4(&a, msg, 1, err, sizeof(err));
        else if (ok && S.minicpm) ok = render_assistant_minicpm(&a, msg, err, sizeof(err));
        else if (ok && S.qwen) ok = render_assistant_qwen(&a, msg, preserve, err, sizeof(err));
        else if (ok && S.lfm3) ok = render_assistant_lfm3(&a, msg, preserve, err, sizeof(err));
        else if (ok) ok = render_assistant(&a, g.reasoning.s, g.reasoning.n, g.content.s, g.content.n, preserve,
                                           json_get(msg, "tool_calls"), err, sizeof(err));
        if (ok) {
            int gp = bounds[nb - 1];
            t.n = gp;
            toks_text(&t, a.s, a.n);
            int r = pcache_prepare(S.pc, t.v, t.n, 1);
            if (r < t.n) pcache_feed(S.pc, t.v + r, t.n - r);
            pcache_checkpoint(S.pc);
            pcache_save(S.pc);
            if (S.cfg.verbose)
                fprintf(stderr, "  context realigned: %d tokens reprocessed in %.2f s, %d sessions on disk\n", t.n - r,
                        time_sec() - t0, pcache_n_files(S.pc));
        }
        json_free(msg);
        buf_free(&mj);
        buf_free(&a);
    }
    S.busy = 0;
    lock_release(S.lock);
    gen_free(&g);
    free(t.v);
    free(bounds);
}

static void handle_completion(Conn *c, const Json *body) {
    char err[256] = "";
    const char *prompt = json_str(json_get(body, "prompt"), NULL);
    if (!prompt) {
        const Json *p = json_get(body, "prompt");
        if (p && p->t == J_ARR && p->child && p->child->t == J_STR) prompt = p->child->s;
    }
    if (!prompt) { send_error(c, 400, "invalid_request_error", "'prompt' must be a string"); return; }
    Gen g;
    begin_gen(&g, c, 0);
    g.state = ST_CONTENT;
    parse_params(&g, body, err, sizeof(err));
    Toks t = { 0 };
    toks_text(&t, prompt, -1);
    if (t.n == 0) {
        toks_push(&t, tok_bos(S.tk));
    } else if (S.m->add_bos && t.v[0] != tok_bos(S.tk)) {
        toks_push(&t, 0);
        memmove(t.v + 1, t.v, sizeof(int) * (size_t)(t.n - 1));
        t.v[0] = tok_bos(S.tk);
    }
    g.n_prompt = t.n;
    if (t.n >= ctx_n_ctx(S.ctx)) {
        send_error(c, 400, "exceed_context_size_error", "the prompt exceeds the context size");
        free(t.v);
        return;
    }
    lock_acquire(S.lock);
    S.busy = 1;
    if (!json_bool(json_get(body, "cache_prompt"), 1)) pcache_clear(S.pc);
    if (g.stream) send_head(c, 200, "text/event-stream; charset=utf-8", -1);
    int end = t.n; /* checkpoint after the prompt */
    float *lg = prefill(&g, &t, &end, 1);
    if (lg) {
        generate(&g, lg, &t);
        send_final(&g);
    } else if (g.finish != FIN_ABORT) {
        send_error(c, 500, "server_error", "context full");
    }
    conn_close(c);
    log_request("completion", &g);
    S.busy = 0;
    lock_release(S.lock);
    gen_free(&g);
    free(t.v);
}

/* POST /v1/embeddings (OpenAI's format): "input" a string or an array of strings, a vector each
 * (length 1), "encoding_format" "float" (default) or "base64" (the float32 bytes, as OpenAI's
 * Python client asks by default). Longer texts are cut to the context, as sentence-transformers does. */
static void handle_embeddings(Conn *c, const Json *body) {
    const Json *in = json_get(body, "input");
    int n_in = in && in->t == J_STR ? 1 : in && in->t == J_ARR ? in->n : 0;
    for (const Json *x = in && in->t == J_ARR ? in->child : NULL; x; x = x->next)
        if (x->t != J_STR) n_in = 0;
    if (!n_in) { send_error(c, 400, "invalid_request_error", "'input' must be a string or an array of strings"); return; }
    const char *fmt = json_str(json_get(body, "encoding_format"), "float");
    const int b64 = !strcmp(fmt, "base64");
    if (!b64 && strcmp(fmt, "float")) { send_error(c, 400, "invalid_request_error", "'encoding_format' is \"float\" or \"base64\""); return; }
    const Json *dims = json_get(body, "dimensions");
    if (dims && (dims->t != J_NUM || (int)dims->num != S.m->dim)) {
        char msg[96];
        snprintf(msg, sizeof(msg), "'dimensions': this model's vectors have %d", S.m->dim);
        send_error(c, 400, "invalid_request_error", msg);
        return;
    }
    const int D = S.m->dim;
    float *v = (float *)malloc(sizeof(float) * (size_t)D);
    Buf b = { 0 };
    buf_add(&b, "{\"object\":\"list\",\"data\":[", -1);
    int n_tok = 0, n_cut = 0, ok = 1;
    lock_acquire(S.lock);
    S.busy = 1;
    pcache_clear(S.pc);   /* each text leaves the context holding its own tokens */
    const double t0 = time_sec();
    const Json *x = in->t == J_STR ? in : in->child;
    for (int i = 0; i < n_in && ok; i++, x = x->next) {
        int n, cut;
        int *ids = embed_tokens(S.tk, S.m, x->s, ctx_n_ctx(S.ctx), &n, &cut);
        ok = ctx_embed(S.ctx, ids, n, v);
        free(ids);
        n_tok += n;
        n_cut += cut;
        buf_printf(&b, "%s{\"object\":\"embedding\",\"index\":%d,\"embedding\":", i ? "," : "", i);
        if (b64) {
            buf_add(&b, "\"", 1);
            b64_encode(&b, (const unsigned char *)v, sizeof(float) * (size_t)D);   /* little-endian float32 */
            buf_add(&b, "\"", 1);
        } else {
            for (int k = 0; k < D; k++) buf_printf(&b, "%s%.7g", k ? "," : "[", v[k]);
            buf_add(&b, "]", 1);
        }
        buf_add(&b, "}", 1);
    }
    const double dt = time_sec() - t0;
    S.busy = 0;
    lock_release(S.lock);
    if (ok) {
        buf_add(&b, "],\"model\":", -1);
        buf_json_str(&b, S.cfg.alias, -1);
        buf_printf(&b, ",\"usage\":{\"prompt_tokens\":%d,\"total_tokens\":%d}}", n_tok, n_tok);
        send_json(c, 200, &b);
        fprintf(stderr, "embeddings: %d text(s), %d tokens%s in %.0f ms\n", n_in, n_tok, n_cut ? " (some cut to the context)" : "", dt * 1000);
    } else {
        send_error(c, 500, "server_error", "the text does not fit the context");
    }
    buf_free(&b);
    free(v);
}

/* ------------------------------------------------------------------ other endpoints */

static void handle_models(Conn *c) {
    Buf b = { 0 };
    buf_add(&b, "{\"object\":\"list\",\"data\":[{\"id\":", -1);
    buf_json_str(&b, S.cfg.alias, -1);
    buf_printf(&b, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"pithos\",\"meta\":{\"n_ctx\":%d,\"n_vocab\":%d,"
                   "\"n_ctx_train\":%d}}]}",
               (long long)time(NULL), ctx_n_ctx(S.ctx), S.m->n_vocab, S.m->n_ctx_train);
    send_json(c, 200, &b);
    buf_free(&b);
}

static void handle_props(Conn *c) {
    Buf b = { 0 };
    const SamplerParams *sp = &S.cfg.sp;
    buf_add(&b, "{\"model_alias\":", -1);
    buf_json_str(&b, S.cfg.alias, -1);
    buf_printf(&b, ",\"build_info\":\"pithos\",\"total_slots\":1,\"is_busy\":%s,\"n_ctx\":%d,\"cached_sessions\":%d,"
                   "\"agent_tools\":%d,",
               S.busy ? "true" : "false", ctx_n_ctx(S.ctx), pcache_n_files(S.pc), S.cfg.tools ? tools_count(S.cfg.tools) : 0);
    /* a decision model (d1) answers /v1/systemone only, pictures with its vision projector */
    buf_printf(&b, "\"decision\":%s,\"modalities\":{\"vision\":%s,\"audio\":%s,\"speech\":%s},", S.m->decision ? "true" : "false",
               S.cfg.vision ? "true" : "false", S.cfg.audio ? "true" : "false", S.cfg.speech ? "true" : "false");
    /* an embedding model answers /v1/embeddings only, vectors of n_embd numbers */
    if (S.m->embedding) buf_printf(&b, "\"embedding\":true,\"n_embd\":%d,", S.m->dim);
    /* the languages of its own spoken answers: LFM3-Audio's spoken chat is English only, LFM3-Omni speaks
     * the speech languages of its model card */
    if (S.cfg.speech)
        buf_add(&b, S.omni ? "\"voice_languages\":[\"ar\",\"da\",\"de\",\"el\",\"en\",\"es\",\"fi\",\"fr\",\"he\",\"it\",\"ja\",\"ko\",\"nl\",\"pl\","
                                 "\"pt\",\"sv\",\"tr\",\"zh\"],"
                             : "\"voice_languages\":[\"en\"],", -1);
    /* LFM3-Omni calls tools in its spoken answers too (the prompt leaves it the first token) */
    if (S.cfg.speech && S.omni && S.cfg.tools && tools_count(S.cfg.tools)) buf_add(&b, "\"voice_tools\":true,", -1);
    buf_add(&b, "\"system_info\":", -1);
    buf_json_str(&b, S.cfg.info ? S.cfg.info : "", -1);
    buf_printf(&b, ",\"default_generation_settings\":{\"n_ctx\":%d,\"params\":{\"temperature\":%g,\"top_k\":%d,"
                   "\"top_p\":%g,\"min_p\":%g,\"repeat_penalty\":%g,\"repeat_last_n\":%d,\"seed\":%llu,\"n_predict\":%d}}",
               ctx_n_ctx(S.ctx), sp->temp, sp->top_k, sp->top_p, sp->min_p, sp->repeat_penalty, sp->repeat_last_n,
               (unsigned long long)sp->seed, S.cfg.n_predict);
    /* the reasoning levels this model offers, and the one requests get without reasoning_effort */
    const char *def = "custom";
    int budget;
    static const char *const levels[] = { "high", "medium", "low", "off" };
    for (int i = 0; i < 4; i++)
        if (think_parse(levels[i], &budget) && budget == S.cfg.think_budget) { def = levels[i]; break; }
    buf_printf(&b, ",\"reasoning\":{\"default\":\"%s\",\"levels\":[%s\"high\",\"medium\",\"low\",\"off\"]}", def,
               strcmp(def, "custom") ? "" : "\"custom\",");
    uint64_t tl;
    const char *tpl = gguf_get_str(&S.m->gguf, "tokenizer.chat_template", &tl);
    if (tpl) {
        buf_add(&b, ",\"chat_template\":", -1);
        buf_json_str(&b, tpl, (int)tl);
    }
    buf_add(&b, "}", 1);
    send_json(c, 200, &b);
    buf_free(&b);
}

static void handle_tokenize(Conn *c, const Json *body) {
    const char *text = json_str(json_get(body, "content"), NULL);
    if (!text) { send_error(c, 400, "invalid_request_error", "'content' must be a string"); return; }
    Toks t = { 0 };
    toks_text(&t, text, -1);
    Buf b = { 0 };
    buf_add(&b, "{\"tokens\":[", -1);
    for (int i = 0; i < t.n; i++) buf_printf(&b, i ? ",%d" : "%d", t.v[i]);
    buf_add(&b, "]}", 2);
    send_json(c, 200, &b);
    buf_free(&b);
    free(t.v);
}

/* The rendered prompt text and its tokens (for checking the template). */
static void handle_apply_template(Conn *c, const Json *body) {
    char err[256] = "";
    const Json *messages = json_get(body, "messages");
    if (!messages || messages->t != J_ARR) { send_error(c, 400, "invalid_request_error", "'messages' must be an array"); return; }
    Toks t = { 0 };
    Buf text = { 0 };
    int *bounds = NULL, nb = 0;
    int preserve = json_bool(json_get(json_get(body, "chat_template_kwargs"), "preserve_thinking"), 0);
    char effort[16];
    t_effort = ik_effort_req(body, request_think(body), effort, sizeof(effort));
    const int rendered = render_chat(messages, json_get(body, "tools"), preserve, request_think(body) != THINK_OFF, &t, &bounds,
                                     &nb, &text, err, sizeof(err));
    t_effort = NULL;
    if (!rendered) {
        send_error(c, 400, "invalid_request_error", err);
    } else {
        Buf b = { 0 };
        buf_add(&b, "{\"prompt\":", -1);
        buf_json_str(&b, text.s, text.n);
        buf_add(&b, ",\"tokens\":[", -1);
        for (int i = 0; i < t.n; i++) buf_printf(&b, i ? ",%d" : "%d", t.v[i]);
        buf_add(&b, "]}", 2);
        send_json(c, 200, &b);
        buf_free(&b);
    }
    buf_free(&text);
    free(t.v);
    free(bounds);
}

static void handle_ui(Conn *c) {
    if (S.cfg.ui_path) {
        FILE *f = file_open(S.cfg.ui_path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long n = ftell(f);
            fseek(f, 0, SEEK_SET);
            char *s = (char *)malloc((size_t)n + 1);
            n = (long)fread(s, 1, (size_t)n, f);
            fclose(f);
            send_body(c, 200, "text/html; charset=utf-8", s, (int)n);
            free(s);
            return;
        }
    }
    send_body(c, 200, "text/html; charset=utf-8", (const char *)WEBUI_HTML, (int)sizeof(WEBUI_HTML) - 1);
}

/* ------------------------------------------------------------------ agent tools */

static void handle_tools_list(Conn *c) {
    Buf b = { 0 };
    if (S.cfg.tools) tools_list_json(S.cfg.tools, &b);
    else buf_add(&b, "{\"tools\":[],\"servers\":[],\"workspace\":\"\",\"web\":false}", -1);
    send_json(c, 200, &b);
    buf_free(&b);
}

static void handle_tools_call(Conn *c, const Json *body) {
    const char *name = json_str(json_get(body, "name"), NULL);
    if (!name) { send_error(c, 400, "invalid_request_error", "'name' is required"); return; }
    if (!S.cfg.tools) { send_error(c, 404, "not_found_error", "tools are disabled on this server"); return; }
    const Json *args = json_get(body, "arguments");
    Json *parsed = NULL;
    if (args && args->t == J_STR) {
        char err[160];
        parsed = json_parse(args->s, args->len, err, sizeof(err));
        if (!parsed && args->len) { send_error(c, 400, "invalid_request_error", "'arguments' is not valid JSON"); return; }
        args = parsed;
    }
    Buf out = { 0 };
    double t0 = time_sec();
    int ok = tools_call(S.cfg.tools, name, args, &out);
    double dt = time_sec() - t0;
    fprintf(stderr, "[%s] tool %s: %s, %d bytes, %.2f s\n", c->peer, name, ok ? "ok" : "error", out.n, dt);
    Buf b = { 0 };
    buf_printf(&b, "{\"ok\":%s,\"ms\":%.0f,\"content\":", ok ? "true" : "false", dt * 1e3);
    buf_json_str(&b, out.s, out.n);
    buf_add(&b, "}", 1);
    send_json(c, 200, &b);
    buf_free(&b);
    buf_free(&out);
    json_free(parsed);
}

static int authorized(const Req *r) {
    if (!S.cfg.api_key || !*S.cfg.api_key) return 1;
    const char *a = r->auth;
    if (!strncmp(a, "Bearer ", 7)) a += 7;
    return !strcmp(a, S.cfg.api_key);
}

static int is_path(const char *p, const char *a, const char *b) { return !strcmp(p, a) || (b && !strcmp(p, b)); }

/* ------------------------------------------------------------------ /v1/audio/transcriptions */

static const char *mem_find(const char *h, size_t hn, const char *n, size_t nn) {
    if (nn == 0 || hn < nn) return NULL;
    for (size_t i = 0; i + nn <= hn; i++)
        if (h[i] == n[0] && !memcmp(h + i, n, nn)) return h + i;
    return NULL;
}

typedef struct { char name[64]; const char *data; size_t len; } Part;

/* the parts of a multipart/form-data body, by their form field name */
static int multipart(const Req *r, Part *parts, int cap) {
    const char *bp = strstr(r->ctype, "boundary=");
    if (!bp || strncmp(r->ctype, "multipart/form-data", 19)) return -1;
    char delim[200];
    bp += 9;
    int bl = 0;
    if (*bp == '"') bp++;
    while (bp[bl] && bp[bl] != '"' && bp[bl] != ';' && bl < 150) bl++;
    const int dl = snprintf(delim, sizeof(delim), "\r\n--%.*s", bl, bp);
    /* the first delimiter may start the body without the CRLF */
    const char *body = r->body;
    const size_t blen = (size_t)r->body_len;
    const char *p = mem_find(body, blen, delim + 2, (size_t)dl - 2);
    int n = 0;
    while (p && n < cap) {
        p += p == body || p[0] == '-' ? (size_t)dl - 2 : (size_t)dl;
        if ((size_t)(p - body) + 2 > blen || !memcmp(p, "--", 2)) break;   /* the closing delimiter */
        const char *h = p + 2, *he = mem_find(h, blen - (size_t)(h - body), "\r\n\r\n", 4);
        if (!he) break;
        const char *d = he + 4, *e = mem_find(d, blen - (size_t)(d - body), delim, (size_t)dl);
        if (!e) break;
        Part *pt = &parts[n++];
        pt->name[0] = 0;
        const char *nm = mem_find(h, (size_t)(he - h), "name=\"", 6);
        if (nm) {
            nm += 6;
            int k = 0;
            while (nm + k < he && nm[k] != '"' && k < (int)sizeof(pt->name) - 1) k++;
            memcpy(pt->name, nm, (size_t)k);
            pt->name[k] = 0;
        }
        pt->data = d;
        pt->len = (size_t)(e - d);
        p = e;
    }
    return n;
}

static const Part *part_get(const Part *parts, int n, const char *name) {
    for (int i = 0; i < n; i++)
        if (!strcmp(parts[i].name, name)) return &parts[i];
    return NULL;
}

/* "it" -> "Italian": the language names of the model's prompts (ISO 639-1 codes) */
static const char *language_name(const char *code) {
    static const char *const map[][2] = {
        { "ar", "Arabic" }, { "da", "Danish" }, { "de", "German" }, { "el", "Greek" }, { "en", "English" },
        { "es", "Spanish" }, { "fi", "Finnish" }, { "fr", "French" }, { "he", "Hebrew" }, { "it", "Italian" },
        { "ja", "Japanese" }, { "ko", "Korean" }, { "nl", "Dutch" }, { "pl", "Polish" }, { "pt", "Portuguese" },
        { "sv", "Swedish" }, { "tr", "Turkish" }, { "zh", "Chinese" },
    };
    for (size_t i = 0; i < sizeof(map) / sizeof(map[0]); i++)
        if (!strcmp(code, map[i][0])) return map[i][1];
    return code;
}

/* ------------------------------------------------------------------ /v1/audio/speech */

#define SPEECH_MAX_FRAMES 1500   /* 2 minutes per request (speech_load's max_frames) */

#define SPEECH_MP3_KBPS 48   /* Media Foundation's highest at 24 kHz mono */

/* Where the speech goes as it is generated: SSE events (stream_format "sse"), the body itself
 * (pcm, mp3) or nothing until the end (wav, whose header holds the length). */
typedef struct {
    Conn *c;
    int sse;
    Mp3 *mp3;
} SpeechSink;

static void sink_bytes(void *ctx, const unsigned char *d, int n) {
    SpeechSink *k = (SpeechSink *)ctx;
    if (n <= 0) return;
    if (!k->sse) { conn_send(k->c, (const char *)d, n); return; }
    Buf b = { 0 };
    buf_add(&b, "data: {\"type\":\"speech.audio.delta\",\"audio\":\"", -1);
    b64_encode(&b, d, (size_t)n);
    buf_add(&b, "\"}\n\n", -1);
    conn_send(k->c, b.s, b.n);
    buf_free(&b);
}

/* n new samples: 16-bit PCM or MP3 frames to the sink */
static int sink_pcm(SpeechSink *k, const float *pcm, int n) {
    if (n <= 0) return 1;
    if (k->mp3) return mp3_encode(k->mp3, pcm, n);
    unsigned char *w = (unsigned char *)malloc(44 + 2 * (size_t)n);
    speech_wav_bytes(pcm, n, SPEECH_RATE, w);
    sink_bytes(k, w + 44, 2 * n);
    free(w);
    return 1;
}

/* one step of the model on the frame's row, h its hidden state (NULL: context full); a thread
 * function, so that it can run beside the codec */
typedef struct { const float *h; const int *id; } FrameStep;

static void frame_step(void *u) {
    FrameStep *st = (FrameStep *)u;
    st->h = pcache_feed(S.pc, st->id, 1) ? ctx_hidden(S.ctx) : NULL;
}

/* OpenAI's text-to-speech: {"input", "voice": "female" / "male" (other names: female),
 * "language": ISO code such as "it" (an extension; default en), "response_format": "wav", "pcm"
 * (16-bit 24 kHz mono) or "mp3", "stream_format": "audio" or "sse", "temperature"}. pcm and mp3
 * stream: the body grows as the speech is generated (80 ms per frame); with "sse" the audio comes
 * as speech.audio.delta events (base64 of pcm, or of mp3 frames), then speech.audio.done with the
 * usage. A wav body comes at once (its header holds the length). */
static void handle_speech(Conn *c, const Json *body) {
    if (!S.cfg.speech) { send_error(c, 400, "invalid_request_error", "this model does not speak (it needs LFM3-Audio and its mmproj file)"); return; }
    const char *input = json_str(json_get(body, "input"), NULL);
    if (!input || !*input) { send_error(c, 400, "invalid_request_error", "'input' must be a non-empty string"); return; }
    const char *sfmt = json_str(json_get(body, "stream_format"), "audio");
    if (strcmp(sfmt, "audio") && strcmp(sfmt, "sse")) { send_error(c, 400, "invalid_request_error", "stream_format must be audio or sse"); return; }
    SpeechSink sink = { c, !strcmp(sfmt, "sse"), NULL };
    const char *fmt = json_str(json_get(body, "response_format"), sink.sse ? "pcm" : "wav");
    if (strcmp(fmt, "wav") && strcmp(fmt, "pcm") && strcmp(fmt, "mp3")) {
        send_error(c, 400, "invalid_request_error", "response_format must be wav, pcm or mp3");
        return;
    }
    if (sink.sse && !strcmp(fmt, "wav")) { send_error(c, 400, "invalid_request_error", "with stream_format sse, response_format must be pcm or mp3"); return; }
    const int whole = !strcmp(fmt, "wav");
    if (!strcmp(fmt, "mp3")) {
        char merr[200];
        if (!(sink.mp3 = mp3_open(SPEECH_RATE, SPEECH_MP3_KBPS, sink_bytes, &sink, merr, sizeof(merr)))) {
            send_error(c, 400, "invalid_request_error", merr);
            return;
        }
    }
    const char *voice = json_str(json_get(body, "voice"), "female");
    SpeechParams sp = speech_params(S.cfg.speech);
    const Json *v = json_get(body, "temperature");
    if (v && v->t == J_NUM) sp.temp = (float)v->num;
    v = json_get(body, "seed");
    uint64_t rng = v && v->t == J_NUM ? (uint64_t)v->num * 0x9E3779B97F4A7C15ull | 1 : 0;
    char *prompt = speech_prompt(input, json_str(json_get(body, "language"), "en"), strcmp(voice, "male") ? "female" : "male", S.omni);
    Gen g;
    begin_gen(&g, c, 0);
    lock_acquire(S.lock);
    S.busy = 1;
    if (!rng) rng = S.rng = S.rng * 6364136223846793005ull + 1442695040888963407ull;
    pcache_clear(S.pc);   /* the frames' rows are not tokens: nothing of this state is reused */
    Toks t = { 0 };
    toks_text(&t, prompt, -1);
    free(prompt);
    const int max_frames = ctx_n_ctx(S.ctx) - t.n - 1 < SPEECH_MAX_FRAMES ? ctx_n_ctx(S.ctx) - t.n - 1 : SPEECH_MAX_FRAMES;
    float *pcm = (float *)malloc(sizeof(float) * ((size_t)(max_frames > 0 ? max_frames : 0) + 1) * SPEECH_FRAME);
    float *row = (float *)malloc(sizeof(float) * (size_t)S.m->dim);
    int n = 0, frames = 0;
    ctx_need_hidden(S.ctx, 1);
    const float *h = max_frames > 0 && prefill(&g, &t, NULL, 0) ? ctx_hidden(S.ctx) : NULL;
    ctx_set_embeds(S.ctx, row, 1);
    const double t0 = time_sec();
    const int id = -1;
    if (!h) send_error(c, 400, "invalid_request_error", "the text is too long for the context");
    else if (sink.sse) send_head(c, 200, "text/event-stream; charset=utf-8", -1);
    else if (!whole) send_head(c, 200, sink.mp3 ? "audio/mpeg" : "audio/pcm", -1);
    const int started = h != NULL;
    int ok = started;
    double first = 0, tt[3] = { 0 };   /* PITHOS_SPEECH_PROFILE: depth decoder, codec, language model */
    /* pipe: the codec has threads of its own and decodes a frame while the model takes the next
     * step and the depth decoder the next frame; overlap: with the token on the GPU, the codec of a
     * frame runs while the model takes the next step */
    const char *ov = getenv("PITHOS_SPEECH_OVERLAP");
    const int pipe = speech_decode_overlaps(S.cfg.speech);
    const int overlap = !pipe && ctx_token_on_gpu(S.ctx) && !(ov && ov[0] == '0');
    int pending = 0;
    while (h && frames < max_frames) {
        int codes[SPEECH_CODEBOOKS];
        const double t1 = time_sec();
        if (speech_frame(S.cfg.speech, h, &sp, &rng, codes)) break;
        const double t2 = time_sec();
        speech_embed(S.cfg.speech, codes, row);
        FrameStep st = { NULL, &id };
        PithosThread *th = overlap ? thread_create(frame_step, &st) : NULL;
        int k;
        if (pipe) {   /* the previous frame's audio, then this frame to the codec's thread */
            k = pending ? speech_decode_wait(S.cfg.speech) : 0;
            speech_decode_async(S.cfg.speech, codes, pcm + n + k);
            pending = 1;
        } else k = speech_decode(S.cfg.speech, codes, pcm + n);
        const double t3 = time_sec();
        if (!whole && ok) ok = sink_pcm(&sink, pcm + n, k);
        if (k && !first) first = time_sec() - t0;
        n += k;
        frames++;
        const double t4 = time_sec();
        if (th) thread_join(th);
        else frame_step(&st);
        h = st.h;
        tt[0] += t2 - t1;
        tt[1] += t3 - t2;
        tt[2] += time_sec() - t4;
        if ((frames & 15) == 0 && conn_gone(c)) { g.finish = FIN_ABORT; break; }
    }
    if (pending) {
        const int k = speech_decode_wait(S.cfg.speech);
        if (!whole && ok) ok = sink_pcm(&sink, pcm + n, k);
        n += k;
    }
    if (getenv("PITHOS_SPEECH_PROFILE") && frames)
        fprintf(stderr, "[speech] per frame: depth decoder %.1f ms, codec %.1f ms%s, language model %.1f ms%s\n",
                1e3 * tt[0] / frames, 1e3 * tt[1] / frames, pipe ? " (waited for, on its own threads)" : "",
                1e3 * tt[2] / frames, overlap ? " (beyond the codec)" : "");
    const int k = ok ? speech_flush(S.cfg.speech, pcm + n) : 0;
    if (!whole && ok && g.finish != FIN_ABORT) ok = sink_pcm(&sink, pcm + n, k) && (!sink.mp3 || mp3_finish(sink.mp3));
    n += k;
    g.t_gen = time_sec() - t0;
    g.n_prompt = t.n;
    g.n_gen = frames;
    ctx_set_embeds(S.ctx, NULL, 0);
    ctx_need_hidden(S.ctx, 0);
    pcache_clear(S.pc);
    if (ok && g.finish != FIN_ABORT) {
        if (whole) {
            unsigned char *wav = (unsigned char *)malloc(44 + 2 * (size_t)n);
            const size_t len = speech_wav_bytes(pcm, n, SPEECH_RATE, wav);
            send_body(c, 200, "audio/wav", (const char *)wav, (int)len);
            free(wav);
        } else if (sink.sse) {
            Buf b = { 0 };
            buf_printf(&b, "data: {\"type\":\"speech.audio.done\",\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d,"
                           "\"total_tokens\":%d}}\n\n", t.n, frames, t.n + frames);
            conn_send(c, b.s, b.n);
            buf_free(&b);
        }
        fprintf(stderr, "[speech] %.2f s of audio (%d frames, %s) in %.2f s, %.2fx real time, first audio after %.2f s\n",
                n / (double)SPEECH_RATE, frames, fmt, g.t_gen, n / (double)SPEECH_RATE / (g.t_gen > 0 ? g.t_gen : 1e-9),
                whole ? g.t_gen : first + g.t_prompt);
    } else if (started && !ok) fprintf(stderr, "[speech] the MP3 encoder failed\n");
    mp3_close(sink.mp3);
    conn_close(c);
    S.busy = 0;
    lock_release(S.lock);
    free(pcm);
    free(row);
    free(t.v);
    gen_free(&g);
}

/* OpenAI's speech-to-text: form fields file (WAV), language, response_format (json, text,
 * verbose_json), temperature; model and prompt are accepted and ignored. translate: the
 * /v1/audio/translations variant, the speech in English text; there "language" (an extension) names
 * the language spoken, which the model otherwise recognizes itself. */
static void transcribe(Conn *c, const unsigned char *wav, size_t wav_len, const char *lang, const char *fmt,
                       const char *temp, int translate);

static void handle_transcription(Conn *c, const Req *r, int translate) {
    if (!S.cfg.audio) { send_error(c, 400, "invalid_request_error", "this model takes no audio (it needs LFM3-Audio and its mmproj file)"); return; }
    Part parts[16];
    const int np = multipart(r, parts, 16);
    if (np < 0) { send_error(c, 400, "invalid_request_error", "expected a multipart/form-data body"); return; }
    const Part *file = part_get(parts, np, "file");
    if (!file) { send_error(c, 400, "invalid_request_error", "missing the 'file' field (a WAV file)"); return; }
    char lang[64] = "", fmt[32] = "json", temp[32] = "";
    const Part *v;
    if ((v = part_get(parts, np, "language")) && v->len < sizeof(lang)) { memcpy(lang, v->data, v->len); lang[v->len] = 0; }
    if ((v = part_get(parts, np, "response_format")) && v->len < sizeof(fmt)) { memcpy(fmt, v->data, v->len); fmt[v->len] = 0; }
    if ((v = part_get(parts, np, "temperature")) && v->len < sizeof(temp)) { memcpy(temp, v->data, v->len); temp[v->len] = 0; }
    if (strcmp(fmt, "json") && strcmp(fmt, "text") && strcmp(fmt, "verbose_json")) {
        send_error(c, 400, "invalid_request_error", "response_format must be json, text or verbose_json");
        return;
    }
    transcribe(c, (const unsigned char *)file->data, file->len, lang, fmt, temp, translate);
}

/* the transcription of a WAV file in lang (a code or a name, "" = unspecified), as fmt */
static void transcribe(Conn *c, const unsigned char *wav, size_t wav_len, const char *lang, const char *fmt,
                       const char *temp, int translate) {
    Gen g;
    begin_gen(&g, c, 1);
    g.sp = S.cfg.sp;
    g.sp.temp = temp[0] ? (float)atof(temp) : 0.f;   /* OpenAI's default: 0 */
    g.max_tokens = S.cfg.n_predict;
    g.state = ST_CONTENT;
    g.skip_ws = 1;
    lock_acquire(S.lock);
    S.busy = 1;
    media_begin();
    add_clip(wav, wav_len);
    char err[200] = "";
    Toks t = { 0 };
    float *lg = NULL;
    double secs = S.n_clips ? S.clip[0].n / (double)AUDIO_RATE : 0;
    const int heard = S.n_clips && audio_has_speech(S.clip[0].pcm, S.clip[0].n);
    if (S.clip_err[0]) snprintf(err, sizeof(err), "%s", S.clip_err + (strncmp(S.clip_err, "audio part 1: ", 14) ? 0 : 14));
    else if (!heard) buf_add(&g.content, "", 0);   /* no speech: an empty transcription, not made-up words */
    else {
        char sys[200];
        if (translate && S.omni)   /* LFM3-Omni's model card */
            snprintf(sys, sizeof(sys), "Please translate the following spoken %s into English text.", lang[0] ? language_name(lang) : "audio");
        else if (translate && lang[0]) snprintf(sys, sizeof(sys), "Translate the following speech from %s to English in text form.", language_name(lang));
        else if (translate) snprintf(sys, sizeof(sys), "Translate the following speech to English in text form.");
        else if (lang[0]) snprintf(sys, sizeof(sys), "Perform ASR in %s.", language_name(lang));
        else snprintf(sys, sizeof(sys), "Perform ASR.");
        Buf p = { 0 };
        buf_add(&p, "<|startoftext|><|im_start|>system\n", -1);
        buf_add(&p, sys, -1);
        buf_add(&p, "<|im_end|>\n<|im_start|>user\n", -1);
        buf_add(&p, audio_markup(S.omni), -1);
        buf_add(&p, "<|im_end|>\n", -1);
        buf_add(&p, plain_prompt(S.omni), -1);
        toks_text(&t, p.s, p.n);
        buf_free(&p);
        if (t.n >= ctx_n_ctx(S.ctx)) snprintf(err, sizeof(err), "the audio (%d tokens) exceeds the context size (%d tokens)", t.n, ctx_n_ctx(S.ctx));
        else if (media_encode(err, sizeof(err))) {
            pcache_clear(S.pc);
            g.n_prompt = t.n;
            lg = prefill(&g, &t, NULL, 0);
            if (lg) generate(&g, lg, &t);
            else snprintf(err, sizeof(err), "context full");
        }
    }
    if (err[0]) send_error(c, 400, "invalid_request_error", err);
    else if (!strcmp(fmt, "text")) send_body(c, 200, "text/plain; charset=utf-8", g.content.s, g.content.n);
    else {
        Buf b = { 0 };
        if (!strcmp(fmt, "verbose_json")) {
            buf_printf(&b, "{\"task\":\"%s\",\"duration\":%.2f,", translate ? "translate" : "transcribe", secs);
            if (lang[0]) {
                buf_add(&b, "\"language\":", -1);
                buf_json_str(&b, language_name(lang), -1);
                buf_add(&b, ",", 1);
            }
        } else buf_add(&b, "{", 1);
        buf_add(&b, "\"text\":", -1);
        buf_json_str(&b, g.content.s, g.content.n);
        buf_printf(&b, ",\"usage\":{\"type\":\"tokens\",\"input_tokens\":%d,\"output_tokens\":%d,\"total_tokens\":%d}}",
                   g.n_prompt, g.n_gen, g.n_prompt + g.n_gen);
        send_json(c, 200, &b);
        buf_free(&b);
    }
    conn_close(c);
    if (!err[0]) log_request(translate ? "translation" : "transcription", &g);
    pcache_clear(S.pc);
    media_end();
    S.busy = 0;
    lock_release(S.lock);
    gen_free(&g);
    free(t.v);
}

static void handle_systemone(Conn *c, const Json *body);

static void route(Conn *c, Req *r) {
    if (!strcmp(r->method, "OPTIONS")) { send_head(c, 204, NULL, 0); return; }
    int get = !strcmp(r->method, "GET"), post = !strcmp(r->method, "POST");
    if (get && is_path(r->path, "/", "/index.html")) { handle_ui(c); return; }
    if (get && is_path(r->path, "/talk", "/talk.html")) {   /* the voice conversation page */
        send_body(c, 200, "text/html; charset=utf-8", (const char *)TALK_HTML, (int)sizeof(TALK_HTML) - 1);
        return;
    }
    if (get && is_path(r->path, "/decide", "/decide.html")) {   /* questions for a decision model (/v1/systemone) */
        send_body(c, 200, "text/html; charset=utf-8", (const char *)DECIDE_HTML, (int)sizeof(DECIDE_HTML) - 1);
        return;
    }
    if (get && is_path(r->path, "/health", "/v1/health")) {
        const char *ok = "{\"status\":\"ok\"}";
        send_body(c, 200, "application/json", ok, (int)strlen(ok));
        return;
    }
    if (get && !strcmp(r->path, "/favicon.ico")) { send_head(c, 204, NULL, 0); return; }
    if (!authorized(r)) { send_error(c, 401, "authentication_error", "invalid API key"); return; }
    if (get && is_path(r->path, "/v1/models", "/models")) { handle_models(c); return; }
    if (get && is_path(r->path, "/props", NULL)) { handle_props(c); return; }
    if (get && is_path(r->path, "/v1/tools", "/tools")) { handle_tools_list(c); return; }
    int chat = is_path(r->path, "/v1/chat/completions", "/chat/completions");
    int compl = is_path(r->path, "/v1/completions", "/completions");
    int tokn = is_path(r->path, "/tokenize", NULL);
    int tmpl = is_path(r->path, "/apply-template", NULL);
    int tcall = is_path(r->path, "/v1/tools/call", "/tools/call");
    int trans = is_path(r->path, "/v1/audio/transcriptions", "/audio/transcriptions");
    int speech = is_path(r->path, "/v1/audio/speech", "/audio/speech");
    int transl = is_path(r->path, "/v1/audio/translations", "/audio/translations");
    int s1 = is_path(r->path, "/v1/systemone", "/systemone");
    int emb = is_path(r->path, "/v1/embeddings", "/embeddings");
    if (!chat && !compl && !tokn && !tmpl && !tcall && !trans && !speech && !transl && !s1 && !emb) { send_error(c, 404, "not_found_error", "unknown endpoint"); return; }
    if (!post) { send_error(c, 405, "invalid_request_error", "use POST"); return; }
    if (s1 ? !S.m->decision : S.m->decision && (chat || compl || speech || trans || transl)) {
        send_error(c, 400, "invalid_request_error", s1 ? "/v1/systemone needs a decision model (d1)"
                                                       : "this is a decision model (d1): ask its questions at /decide or POST /v1/systemone");
        return;
    }
    if (emb ? !S.m->embedding : S.m->embedding && (chat || compl || tmpl || speech || trans || transl)) {
        send_error(c, 400, "invalid_request_error", emb ? "/v1/embeddings needs an embedding model (LFM2.5-Embedding)"
                                                        : "this is an embedding model: POST /v1/embeddings");
        return;
    }
    if (trans || transl) { handle_transcription(c, r, transl); return; }
    char err[160];
    Json *body = json_parse(r->body, r->body_len, err, sizeof(err));
    if (!body || body->t != J_OBJ) {
        char msg[220];
        snprintf(msg, sizeof(msg), "invalid JSON body: %s", body ? "expected an object" : err);
        send_error(c, 400, "invalid_request_error", msg);
        json_free(body);
        return;
    }
    if (s1) handle_systemone(c, body);
    else if (emb) handle_embeddings(c, body);
    else if (chat) handle_chat(c, body);
    else if (compl) handle_completion(c, body);
    else if (tmpl) handle_apply_template(c, body);
    else if (tcall) handle_tools_call(c, body);
    else if (speech) handle_speech(c, body);
    else handle_tokenize(c, body);
    json_free(body);
}

/* POST /v1/systemone: a d1 decision model's answers (decide.c), in llama-server's request and response
 * format; "set_size" (default 16) the questions read together after their state */
static void handle_systemone(Conn *c, const Json *body) {
    const int set_size = (int)json_num(json_get(body, "set_size"), DECIDE_SET_SIZE);
    if (set_size < 1) { send_error(c, 400, "invalid_request_error", "\"set_size\" is a whole number from 1"); return; }
    Buf b = { 0 };
    buf_add(&b, "{\"model\": ", -1);
    buf_json_str(&b, S.cfg.alias, -1);
    buf_add(&b, ", ", 2);
    char err[400];
    int bad;
    lock_acquire(S.lock);
    S.busy = 1;
    pcache_clear(S.pc);   /* the pass leaves the context holding its own sequence */
    const double t0 = time_sec();
    Buf out = { 0 };
    const int ok = decide_json(S.ctx, S.m, S.tk, S.cfg.vision, S.cfg.audio, body, set_size, 0, &out, &bad, err, sizeof(err));
    const double dt = time_sec() - t0;
    S.busy = 0;
    lock_release(S.lock);
    if (ok) {
        buf_add(&b, out.s + 1, out.n - 1);   /* {"answers"... after "model" */
        send_json(c, 200, &b);
        fprintf(stderr, "systemone: %d question(s) in %.0f ms\n", json_get(body, "questions")->n, dt * 1000);
    } else
        send_error(c, bad ? 400 : 500, bad ? "invalid_request_error" : "server_error", err);
    buf_free(&out);
    buf_free(&b);
}

static void conn_main(void *arg) {
    Conn *c = (Conn *)arg;
    Req r;
    int rc = read_request(c, &r);
    if (rc == 200) route(c, &r);
    else if (rc) send_error(c, rc, "invalid_request_error", status_text(rc));
    free(r.body);
    conn_close(c);
    free(c);
}

/* ------------------------------------------------------------------ main loop */

void server_attach(const ServerConfig *cfg, Model *m, Context *ctx, Tokenizer *tk, PCache *pc) {
    memset(&S, 0, sizeof(S));
    S.cfg = *cfg;
    S.m = m;
    S.ctx = ctx;
    S.tk = tk;
    S.pc = pc;
    S.lock = lock_create();
    S.t_im_end = tok_find(tk, "<|im_end|>");
    S.t_eot = tok_find(tk, "<|endoftext|>");
    S.t_eos = tok_eos(tk);
    S.t_think_end = tok_find(tk, "</think>");
    S.t_think_start = tok_find(tk, "<think>");
    S.t_audio = tok_find(tk, "<|audio|>");
    S.t_audio_out = tok_find(tk, "<|audio_out|>");
    S.t_text_end = tok_find(tk, "<|text_end|>");
    S.t_mixed_start = tok_find(tk, "<|mixed_start|>");
    S.t_audio_start = tok_find(tk, "<|audio_start|>");
    S.t_image = tok_find(tk, "<|image|>");
    S.t_video = tok_find(tk, "<|video|>");
    S.lfm3 = chat_family(m) == CHAT_LFM3;
    S.qwen = CHAT_IS_QWEN(chat_family(m));
    S.qwen4 = chat_family(m) == CHAT_QWEN4;
    S.minicpm = chat_family(m) == CHAT_MINICPM;
    S.reasons = template_reasons(m);
    S.selfthink = template_selfthink(m);
    S.omni = template_omni(m);
    S.t_tc_start = tok_find(tk, S.minicpm ? "<function" : S.lfm3 || S.qwen ? "<tool_call>" : "<|tool_call_start|>");
    S.t_tc_end = tok_find(tk, S.minicpm ? "</function>" : S.lfm3 || S.qwen ? "</tool_call>" : "<|tool_call_end|>");
    S.ik = chat_family(m) == CHAT_INKLING;
    S.t_ik_head = tok_find(tk, "<|message_model|>");
    S.t_ik_think = tok_find(tk, "<|content_thinking|>");
    S.t_ik_text = tok_find(tk, "<|content_text|>");
    S.t_ik_tool = tok_find(tk, "<|content_invoke_tool_json|>");
    S.t_ik_end = tok_find(tk, "<|end_message|>");
    S.rng = (uint64_t)time(NULL) * 0x9E3779B97F4A7C15ull | 1;
}

void server_local_chat(const char *body, int len, void (*sink)(void *u, const char *s, int n), void *u,
                       volatile int *stop) {
    Conn c;
    memset(&c, 0, sizeof(c));
    c.sink = sink;
    c.sink_u = u;
    c.stop = stop;
    snprintf(c.peer, sizeof(c.peer), "local");
    char err[160];
    Json *j = json_parse(body, len, err, sizeof(err));
    if (!j || j->t != J_OBJ) {
        char msg[220];
        snprintf(msg, sizeof(msg), "invalid JSON body: %s", j ? "expected an object" : err);
        send_error(&c, 400, "invalid_request_error", msg);
    } else {
        handle_chat(&c, j);
    }
    json_free(j);
}

void server_local_transcribe(const unsigned char *wav, size_t len, const char *lang,
                             void (*sink)(void *u, const char *s, int n), void *u) {
    Conn c;
    memset(&c, 0, sizeof(c));
    c.sink = sink;
    c.sink_u = u;
    snprintf(c.peer, sizeof(c.peer), "local");
    if (!S.cfg.audio) send_error(&c, 400, "invalid_request_error", "this model takes no audio (it needs LFM3-Audio and its mmproj file)");
    else transcribe(&c, wav, len, lang ? lang : "", "text", "", 0);
}

void server_local_speech(const char *body, int len, void (*sink)(void *u, const char *s, int n), void *u,
                         volatile int *stop) {
    Conn c;
    memset(&c, 0, sizeof(c));
    c.sink = sink;
    c.sink_u = u;
    c.stop = stop;
    snprintf(c.peer, sizeof(c.peer), "local");
    char err[160];
    Json *j = json_parse(body, len, err, sizeof(err));
    if (!j || j->t != J_OBJ) send_error(&c, 400, "invalid_request_error", "invalid JSON body");
    else handle_speech(&c, j);
    json_free(j);
}

int server_run(const ServerConfig *cfg, Model *m, Context *ctx, Tokenizer *tk, PCache *pc) {
    server_attach(cfg, m, ctx, tk, pc);

#if defined(_WIN32)
    WSADATA wd;
    if (WSAStartup(MAKEWORD(2, 2), &wd)) { fprintf(stderr, "error: WSAStartup failed\n"); return 1; }
#else
    signal(SIGPIPE, SIG_IGN);
#endif
    struct addrinfo hints, *ai = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    char port[16];
    snprintf(port, sizeof(port), "%d", cfg->port);
    if (getaddrinfo(cfg->host, port, &hints, &ai) || !ai) {
        fprintf(stderr, "error: invalid address %s:%d\n", cfg->host, cfg->port);
        return 1;
    }
    sock_t ls = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    int one = 1;
#if !defined(_WIN32)
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char *)&one, sizeof(one));
#endif
    if (ls == BAD_SOCK || bind(ls, ai->ai_addr, (int)ai->ai_addrlen) || listen(ls, 64)) {
        fprintf(stderr, "error: cannot listen on %s:%d (port in use?)\n", cfg->host, cfg->port);
        freeaddrinfo(ai);
        return 1;
    }
    freeaddrinfo(ai);
    const char *shown = strcmp(cfg->host, "0.0.0.0") ? cfg->host : "127.0.0.1";
    fprintf(stderr, "\nPandora web UI: http://%s:%d\n", shown, cfg->port);
    fprintf(stderr, "OpenAI-compatible API: http://%s:%d/v1  (model \"%s\")\n", shown, cfg->port, cfg->alias);
    fprintf(stderr, "Press Ctrl+C to stop.\n\n");
    if (cfg->open_browser) {
        char cmd[400];
#if defined(_WIN32)
        snprintf(cmd, sizeof(cmd), "start \"\" \"http://%s:%d/\"", shown, cfg->port);
#elif defined(__APPLE__)
        snprintf(cmd, sizeof(cmd), "open 'http://%s:%d/'", shown, cfg->port);
#else
        snprintf(cmd, sizeof(cmd), "xdg-open 'http://%s:%d/' >/dev/null 2>&1 &", shown, cfg->port);
#endif
        if (system(cmd) != 0) fprintf(stderr, "(could not open the browser: visit the address above)\n");
    }
    for (;;) {
        struct sockaddr_storage sa;
        socklen_t sl = sizeof(sa);
        sock_t s = accept(ls, (struct sockaddr *)&sa, &sl);
        if (s == BAD_SOCK) continue;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
        Conn *c = (Conn *)calloc(1, sizeof(Conn));
        c->s = s;
        if (sa.ss_family == AF_INET)
            inet_ntop(AF_INET, &((struct sockaddr_in *)&sa)->sin_addr, c->peer, sizeof(c->peer));
        else if (sa.ss_family == AF_INET6)
            inet_ntop(AF_INET6, &((struct sockaddr_in6 *)&sa)->sin6_addr, c->peer, sizeof(c->peer));
        if (!thread_spawn(conn_main, c)) { sock_close(s); free(c); }
    }
}
