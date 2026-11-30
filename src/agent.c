/* agent.c - see agent.h. Each step sends the whole conversation to the in-process server
 * (chat template, tool-call parsing and prompt reuse are the server's), streams the answer to
 * the terminal, runs the tool calls (asking the user first when the mode requires it) and
 * feeds the results back, until the model answers without calling tools. */
#include "agent.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "json.h"
#include "platform.h"
#include "server.h"

#define RESULT_MAX 7000     /* characters of a tool result kept in the conversation */
#define FAIL_REPEAT 3       /* the same failing call this many times: tell the model to change approach */

#define DIM "\x1b[2m"
#define BOLD "\x1b[1m"
#define RESET "\x1b[0m"
#define RED "\x1b[31m"
#define GREEN "\x1b[32m"
#define YELLOW "\x1b[33m"
#define CYAN "\x1b[36m"

typedef struct {
    char role[12];
    char *content;
    char *calls;            /* assistant: JSON array of tool calls, or NULL */
    char id[64];            /* tool: the call it answers */
} Msg;

static const AgentConfig *C;
static volatile int g_stop;  /* Ctrl+C: stop the generation and the running tool */
static int g_auto;
static Msg *M;
static int nm, cap_m;
static char *g_system, *g_tools;
static char g_effort[24];           /* reasoning level sent with each request ("": the server's) */
static volatile int g_warming;      /* the prefix warm-up is still running */
static char g_always[32][64];
static int n_always;
static char g_fail_sig[512];
static int g_fail_count;

static void on_ctrl_c(void) {
    g_stop = 1;
    if (C && C->tools) tools_set_interrupt(C->tools, 1);
}

/* ------------------------------------------------------------------ terminal */

static void out(const char *s) { fputs(s, stdout); fflush(stdout); }
static void outn(const char *s, int n) { fwrite(s, 1, (size_t)n, stdout); fflush(stdout); }
static void col(const char *code) { if (C->color) out(code); }
static void status_clear(void) { if (C->color) out("\r\x1b[2K"); }

/* Up to max_lines lines of text, indented and dimmed. */
static void preview(const char *s, int max_lines, int max_cols) {
    col(DIM);
    int lines = 0;
    while (*s && lines < max_lines) {
        const char *e = strchr(s, '\n');
        int l = e ? (int)(e - s) : (int)strlen(s);
        int show = l > max_cols ? max_cols : l;
        while (show > 0 && ((unsigned char)s[show] & 0xC0) == 0x80 && show < l) show--;
        out("      ");
        outn(s, show);
        if (show < l) out("...");
        out("\n");
        lines++;
        if (!e) break;
        s = e + 1;
    }
    if (*s && lines == max_lines) {
        int more = 0;
        for (const char *p = s; *p; p++) more += *p == '\n';
        if (more > 0) {
            char m[64];
            snprintf(m, sizeof(m), "      ... (%d more lines)\n", more + 1);
            out(m);
        }
    }
    col(RESET);
}

/* ------------------------------------------------------------------ conversation */

static Msg *msg_new(const char *role) {
    if (nm == cap_m) {
        cap_m = cap_m ? cap_m * 2 : 32;
        M = (Msg *)realloc(M, sizeof(Msg) * (size_t)cap_m);
    }
    Msg *m = &M[nm++];
    memset(m, 0, sizeof(*m));
    snprintf(m->role, sizeof(m->role), "%s", role);
    return m;
}

static char *dup_n(const char *s, int n) {
    if (n < 0) n = (int)strlen(s);
    char *r = (char *)malloc((size_t)n + 1);
    memcpy(r, s, (size_t)n);
    r[n] = 0;
    return r;
}

static void msgs_clear(void) {
    for (int i = 0; i < nm; i++) { free(M[i].content); free(M[i].calls); }
    nm = 0;
}

/* Long tool results keep their start and, mostly, their end (errors and results come last). */
static char *clip_result(const char *s) {
    int n = (int)strlen(s);
    if (n <= RESULT_MAX) return dup_n(s, n);
    int head = RESULT_MAX / 4, from = n - (RESULT_MAX - head);
    while (head > 0 && ((unsigned char)s[head] & 0xC0) == 0x80) head--;
    while (from < n && ((unsigned char)s[from] & 0xC0) == 0x80) from++;
    Buf b = { 0 };
    buf_add(&b, s, head);
    buf_printf(&b, "\n[... %d characters omitted ...]\n", from - head);
    buf_add(&b, s + from, n - from);
    return b.s;
}

/* Frees context: old tool results shrink to a stub. Returns 1 if something was removed. */
static int compact(void) {
    int changed = 0, last_tools = 0;
    for (int i = nm - 1; i >= 0; i--) {
        if (strcmp(M[i].role, "tool")) continue;
        if (++last_tools <= 2) continue; /* keep the newest results whole */
        if (strlen(M[i].content) <= 300) continue;
        char *s = (char *)malloc(400);
        int k = 200;
        while (k > 0 && ((unsigned char)M[i].content[k] & 0xC0) == 0x80) k--;
        snprintf(s, 400, "%.*s\n[... rest of the output removed to save context: run the tool again if needed]", k,
                 M[i].content);
        free(M[i].content);
        M[i].content = s;
        changed = 1;
    }
    return changed;
}

static void build_request(Buf *b) {
    buf_add(b, "{\"messages\":[{\"role\":\"system\",\"content\":", -1);
    buf_json_str(b, g_system, -1);
    buf_add(b, "}", 1);
    for (int i = 0; i < nm; i++) {
        Msg *m = &M[i];
        buf_add(b, ",{\"role\":", -1);
        buf_json_str(b, m->role, -1);
        buf_add(b, ",\"content\":", -1);
        buf_json_str(b, m->content ? m->content : "", -1);
        if (m->calls) {
            buf_add(b, ",\"tool_calls\":", -1);
            buf_add(b, m->calls, -1);
        }
        if (m->id[0]) {
            buf_add(b, ",\"tool_call_id\":", -1);
            buf_json_str(b, m->id, -1);
        }
        buf_add(b, "}", 1);
    }
    buf_add(b, "],\"tools\":", -1);
    buf_add(b, g_tools, -1);
    buf_add(b, ",\"stream\":true,\"return_progress\":true", -1);
    if (g_effort[0]) {
        buf_add(b, ",\"reasoning_effort\":", -1);
        buf_json_str(b, g_effort, -1);
    }
    if (C->max_tokens > 0) buf_printf(b, ",\"max_tokens\":%d", C->max_tokens);
    buf_add(b, "}", 1);
}

/* ------------------------------------------------------------------ Markdown on the terminal */

/* The answer arrives in pieces: a small state machine turns **bold**, `code`, ``` blocks and
 * # headings into terminal styles as it streams (plain text without colors). */
static struct {
    int bold, code, block, stars, ticks, line_start, heading;
} md = { 0, 0, 0, 0, 0, 1, 0 };

static void md_style(void) {
    out(RESET);
    if (md.block) out(DIM);
    else if (md.code) out(CYAN);
    if (md.bold || md.heading) out(BOLD);
}

static void md_flush_marks(void) {
    if (md.ticks) {
        if (md.ticks >= 3) { md.block = !md.block; md.code = 0; } /* the fence itself is not shown */
        else if (!md.block) md.code = !md.code;
        else out("``");
        md.ticks = 0;
        md_style();
    }
    if (md.stars) {
        if (md.stars == 2 && !md.code && !md.block) { md.bold = !md.bold; md_style(); }
        else outn("***", md.stars > 3 ? 3 : md.stars);
        md.stars = 0;
    }
}

static void md_reset(void) {
    memset(&md, 0, sizeof(md));
    md.line_start = 1;
}

static void md_out(const char *s, int n) {
    if (!C->color) { outn(s, n); return; }
    for (int i = 0; i < n; i++) {
        char c = s[i];
        if (c == '`') { if (md.stars) md_flush_marks(); md.ticks++; continue; }
        if (c == '*' && !md.code && !md.block) { if (md.ticks) md_flush_marks(); md.stars++; continue; }
        md_flush_marks();
        if (md.line_start && c == '#' && !md.block) { md.heading = 1; continue; } /* "## Title" -> bold title */
        if (md.heading && md.line_start && c == ' ') { md_style(); continue; }
        if (c == '\n') {
            if (md.heading) { md.heading = 0; md_style(); }
            md.line_start = 1;
            out("\n");
            continue;
        }
        md.line_start = 0;
        outn(&c, 1);
    }
}

static void md_end(void) {
    md_flush_marks();
    if (C->color) out(RESET);
    md_reset();
}

/* ------------------------------------------------------------------ one model call */

typedef struct {
    Buf raw, body, content, reasoning, calls;
    int head_done, status, ncalls;
    int think_n, content_started, think_started, progress_shown;
    double t0;
    char finish[24], error[400];
    int prompt_n, cache_n, predicted_n;
    double prompt_ms, predicted_ms;
} Stream;

static void on_event(Stream *s, const char *data, int n) {
    if (n == 6 && !memcmp(data, "[DONE]", 6)) return;
    Json *j = json_parse(data, n, NULL, 0);
    if (!j) return;
    const Json *e = json_get(j, "error");
    if (e) snprintf(s->error, sizeof(s->error), "%s", json_str(json_get(e, "message"), "error"));
    const Json *pp = json_get(j, "prompt_progress");
    if (pp && C->color) {
        int total = (int)json_num(json_get(pp, "total"), 0), cache = (int)json_num(json_get(pp, "cache"), 0);
        int done = (int)json_num(json_get(pp, "processed"), 0);
        if (total - cache > 64 && done < total) {
            char m[160];
            snprintf(m, sizeof(m), "\r\x1b[2K" DIM "  reading %d new tokens of context... %d%%" RESET, total - cache,
                     (int)(100.0 * (done - cache) / (total - cache)));
            out(m);
            s->progress_shown = 1;
        }
    }
    const Json *tm = json_get(j, "timings");
    if (tm) {
        s->prompt_n = (int)json_num(json_get(tm, "prompt_n"), 0);
        s->cache_n = (int)json_num(json_get(tm, "cache_n"), 0);
        s->predicted_n = (int)json_num(json_get(tm, "predicted_n"), 0);
        s->prompt_ms = json_num(json_get(tm, "prompt_ms"), 0);
        s->predicted_ms = json_num(json_get(tm, "predicted_ms"), 0);
    }
    const Json *ch = json_get(j, "choices");
    ch = ch && ch->t == J_ARR ? ch->child : NULL;
    if (ch) {
        const char *fr = json_str(json_get(ch, "finish_reason"), NULL);
        if (fr) snprintf(s->finish, sizeof(s->finish), "%s", fr);
        const Json *d = json_get(ch, "delta");
        const Json *r = json_get(d, "reasoning_content");
        if (r && r->t == J_STR && r->len) {
            buf_add(&s->reasoning, r->s, r->len);
            s->think_n++;
            if (C->show_think) {
                if (!s->think_started) {
                    status_clear();
                    col(DIM);
                    s->think_started = 1;
                }
                outn(r->s, r->len);
            } else if (C->color && (s->think_n % 4) == 1) {
                char m[120];
                double dt = time_sec() - s->t0;
                int hint = dt > 15 && strcmp(g_effort, "low") && strcmp(g_effort, "off");
                snprintf(m, sizeof(m), "\r\x1b[2K" DIM "  thinking... %d tokens, %.0f s%s" RESET, s->think_n, dt,
                         hint ? "  (/reasoning low: shorter)" : "");
                out(m);
            }
        }
        if (json_get(d, "content_to_reasoning")) {
            /* the model reasoned inside the answer: the text so far was reasoning (already on screen) */
            buf_add(&s->reasoning, s->content.s ? s->content.s : "", s->content.n);
            s->content.n = 0;
            if (s->content_started) out("\n\n");
        }
        const Json *c = json_get(d, "content");
        if (c && c->t == J_STR && c->len) {
            if (!s->content_started) {
                if (s->think_started) { col(RESET); out("\n\n"); }
                else status_clear();
                s->content_started = 1;
            }
            buf_add(&s->content, c->s, c->len);
            md_out(c->s, c->len);
        }
        const Json *tc = json_get(d, "tool_calls");
        for (const Json *t = tc && tc->t == J_ARR ? tc->child : NULL; t; t = t->next) {
            if (s->ncalls++) buf_add(&s->calls, ",", 1);
            json_write(&s->calls, t);
        }
    }
    json_free(j);
}

static void sink(void *u, const char *p, int n) {
    Stream *s = (Stream *)u;
    buf_add(&s->raw, p, n);
    if (!s->head_done) {
        char *e = strstr(s->raw.s, "\r\n\r\n");
        if (!e) return;
        s->status = s->raw.n > 12 ? atoi(s->raw.s + 9) : 0;
        int used = (int)(e + 4 - s->raw.s);
        memmove(s->raw.s, s->raw.s + used, (size_t)(s->raw.n - used + 1));
        s->raw.n -= used;
        s->head_done = 1;
    }
    if (s->status != 200) {
        buf_add(&s->body, s->raw.s, s->raw.n);
        s->raw.n = 0;
        return;
    }
    for (;;) {
        char *e = strstr(s->raw.s, "\n\n");
        if (!e) break;
        *e = 0;
        for (char *line = s->raw.s; line && *line;) {
            char *nl = strchr(line, '\n');
            if (nl) *nl = 0;
            if (!strncmp(line, "data: ", 6)) on_event(s, line + 6, (int)strlen(line + 6));
            line = nl ? nl + 1 : NULL;
        }
        int used = (int)(e + 2 - s->raw.s);
        memmove(s->raw.s, s->raw.s + used, (size_t)(s->raw.n - used + 1));
        s->raw.n -= used;
    }
}

static void stream_free(Stream *s) {
    buf_free(&s->raw);
    buf_free(&s->body);
    buf_free(&s->content);
    buf_free(&s->reasoning);
    buf_free(&s->calls);
}

/* Returns 1 on an answer, 0 on an error (message in s->error), -1 if interrupted. */
static int model_call(Stream *s) {
    memset(s, 0, sizeof(*s));
    s->t0 = time_sec();
    Buf req = { 0 };
    build_request(&req);
    if (C->color) out(g_warming ? DIM "  reading the tools first..." RESET : DIM "  ..." RESET);
    server_local_chat(req.s, req.n, sink, s, &g_stop);
    buf_free(&req);
    if (C->show_think && s->think_started && !s->content_started) col(RESET);
    if (!s->content_started) status_clear();
    else {
        md_end();
        out("\n");
    }
    if (s->status != 200 && !s->error[0]) {
        Json *j = s->body.s ? json_parse(s->body.s, s->body.n, NULL, 0) : NULL;
        snprintf(s->error, sizeof(s->error), "%s",
                 json_str(json_get(json_get(j, "error"), "message"), s->status ? "request failed" : "no answer"));
        json_free(j);
    }
    if (g_stop) return -1;
    if (s->error[0]) return 0;
    char m[200];
    snprintf(m, sizeof(m), DIM "  [%.1f s | context: %d tokens read, %d reused | answer: %d tokens, %.1f tok/s]\n" RESET,
             (s->prompt_ms + s->predicted_ms) / 1e3, s->prompt_n, s->cache_n, s->predicted_n,
             s->predicted_ms > 0 ? s->predicted_n * 1e3 / s->predicted_ms : 0.0);
    if (C->color) out(m);
    else {
        /* the same without escapes */
        snprintf(m, sizeof(m), "  [%.1f s | context: %d tokens read, %d reused | answer: %d tokens]\n",
                 (s->prompt_ms + s->predicted_ms) / 1e3, s->prompt_n, s->cache_n, s->predicted_n);
        out(m);
    }
    return 1;
}

/* ------------------------------------------------------------------ tool calls */

static void show_call(const char *name, const Json *args) {
    col(CYAN);
    out("  * ");
    out(name);
    col(RESET);
    const char *cmd = json_str(json_get(args, "command"), NULL);
    const char *path = json_str(json_get(args, "path"), NULL);
    if (cmd) {
        const char *shell = json_str(json_get(args, "shell"), NULL), *cwd = json_str(json_get(args, "cwd"), NULL);
        if (shell || cwd) {
            col(DIM);
            out("  (");
            if (shell) out(shell);
            if (shell && cwd) out(", ");
            if (cwd) { out("in "); out(cwd); }
            out(")");
            col(RESET);
        }
        out("\n");
        col(BOLD);
        const char *p = cmd;
        while (*p) {
            const char *e = strchr(p, '\n');
            out("    $ ");
            outn(p, e ? (int)(e - p) : (int)strlen(p));
            out("\n");
            if (!e) break;
            p = e + 1;
        }
        col(RESET);
    } else if (path && !strcmp(name, "write_file")) {
        const char *content = json_str(json_get(args, "content"), "");
        char m[1200];
        snprintf(m, sizeof(m), "  %s (%d bytes)\n", path, (int)strlen(content));
        out(m);
        preview(content, 8, 160);
    } else if (path && !strcmp(name, "edit_file")) {
        out("  ");
        out(path);
        out("\n");
        col(RED);
        out("    - replace:\n");
        col(RESET);
        preview(json_str(json_get(args, "old_text"), ""), 6, 160);
        col(GREEN);
        out("    + with:\n");
        col(RESET);
        preview(json_str(json_get(args, "new_text"), ""), 6, 160);
    } else {
        Buf b = { 0 };
        if (args) json_write(&b, args);
        if (b.n > 2) {
            out("  ");
            col(DIM);
            outn(b.s, b.n > 300 ? 300 : b.n);
            if (b.n > 300) out("...");
            col(RESET);
        }
        out("\n");
        buf_free(&b);
    }
}

static int is_always(const char *name) {
    for (int i = 0; i < n_always; i++)
        if (!strcmp(g_always[i], name)) return 1;
    return 0;
}

/* Asks the user. Returns 1 to run the call; 0 to skip it, with the user's words (if any) in why. */
static int approve(const char *name, const char *danger, Buf *why) {
    if (danger) {
        col(YELLOW);
        out("    ! careful: this command ");
        out(danger);
        out("\n");
        col(RESET);
    }
    char line[8192];
    for (;;) {
        col(YELLOW);
        out("    run it? [y]es / [n]o");
        if (!danger) { out(" / [a]lways "); out(name); }
        out(" / or type what to do instead: ");
        col(RESET);
        if (!console_read_line(line, sizeof(line))) {
            out("\n");
            if (g_stop) return 0;
            buf_add(why, "no answer from the user (end of input)", -1);
            return 0;
        }
        char *s = line;
        while (isspace((unsigned char)*s)) s++;
        size_t l = strlen(s);
        while (l > 0 && isspace((unsigned char)s[l - 1])) s[--l] = 0;
        if (!l) continue;
        char low[16];
        size_t k;
        for (k = 0; k + 1 < sizeof(low) && s[k]; k++) low[k] = (char)tolower((unsigned char)s[k]);
        low[k] = 0;
        if (!strcmp(low, "y") || !strcmp(low, "yes") || !strcmp(low, "s") || !strcmp(low, "si") || !strcmp(low, "s\xc3\xac") ||
            !strcmp(low, "ok"))
            return 1;
        if (!strcmp(low, "n") || !strcmp(low, "no")) return 0;
        if (!danger && (!strcmp(low, "a") || !strcmp(low, "always") || !strcmp(low, "sempre"))) {
            if (n_always < 32) snprintf(g_always[n_always++], sizeof(g_always[0]), "%s", name);
            return 1;
        }
        buf_add(why, s, (int)l);
        return 0;
    }
}

/* Runs (or skips) one call and appends its result. Returns 0 if the user interrupted. */
static int do_call(const Json *call) {
    const char *id = json_str(json_get(call, "id"), "");
    const Json *fn = json_get(call, "function");
    const char *name = json_str(json_get(fn, "name"), "?");
    const Json *a = json_get(fn, "arguments");
    Json *args = a && a->t == J_STR ? json_parse(a->s, a->len, NULL, 0) : NULL;
    show_call(name, args);

    const char *danger = tools_danger(name, args);
    int ask = g_auto ? (danger && !C->yolo) : (danger || !is_always(name));
    Buf why = { 0 }, res = { 0 };
    int run = 1, ok = 0;
    if (ask) run = approve(name, danger, &why);
    double t0 = time_sec();
    if (g_stop) {
        buf_add(&res, "not run: the user interrupted the task", -1);
    } else if (!run) {
        if (why.n) {
            buf_add(&res, "The user did not allow this call and said: ", -1);
            buf_add(&res, why.s, why.n);
        } else {
            buf_add(&res, "The user did not allow this call. Do not try to get around it: ask what to do instead.", -1);
        }
        col(DIM);
        out("    skipped\n");
        col(RESET);
    } else {
        tools_set_interrupt(C->tools, 0);
        ok = tools_call(C->tools, name, args, &res);
        double dt = time_sec() - t0;
        char m[96];
        snprintf(m, sizeof(m), "    %s | %.2f s\n", ok ? "ok" : (g_stop ? "interrupted" : "error"), dt);
        col(ok ? GREEN : RED);
        out(m);
        col(RESET);
        preview(res.s ? res.s : "", ok ? 4 : 10, 200);
    }
    /* the same call failing again and again */
    Buf sig = { 0 };
    buf_add(&sig, name, -1);
    if (args) json_write(&sig, args);
    if (run && !ok && !g_stop) {
        if (sig.n < (int)sizeof(g_fail_sig) && !strcmp(sig.s, g_fail_sig)) g_fail_count++;
        else {
            snprintf(g_fail_sig, sizeof(g_fail_sig), "%s", sig.n < (int)sizeof(g_fail_sig) ? sig.s : "");
            g_fail_count = 1;
        }
        if (g_fail_count >= FAIL_REPEAT)
            buf_printf(&res, "\n[note: this exact call has failed %d times. Do not repeat it: find the cause, change "
                             "approach, or ask the user]", g_fail_count);
    } else if (ok) {
        g_fail_sig[0] = 0;
        g_fail_count = 0;
    }
    buf_free(&sig);
    Msg *m = msg_new("tool");
    m->content = clip_result(res.s ? res.s : "");
    snprintf(m->id, sizeof(m->id), "%s", id);
    buf_free(&why);
    buf_free(&res);
    json_free(args);
    return !g_stop;
}

/* ------------------------------------------------------------------ tasks */

static const char *mode_note(void) {
    return g_auto ? "[Autonomous mode: work on your own until the task is done and verified; do not ask for "
                    "confirmation of each step. Ask only if the goal is unclear or you are stuck.]\n"
                  : "[Safe mode: the user sees and approves each tool call.]\n";
}

static int g_noted_mode = -1; /* the mode the conversation was last told about (-1: none yet) */

static int name_char(unsigned char c) {
    return isalnum(c) || c >= 0x80 || strchr("_./\\:-", c);
}

/* The names in a task that look like files, paths or code (somma.ps1, docs/note.md, conta_parole,
 * saluta(nome)), repeated in a note: models that think in English otherwise translate them while
 * restating the task (somma.ps1 became sum.ps1). */
static void names_note(Buf *t, const char *task) {
    Buf n = { 0 };
    int count = 0;
    for (const char *p = task; *p && count < 12;) {
        if (!name_char((unsigned char)*p)) { p++; continue; }
        const char *s = p;
        while (name_char((unsigned char)*p)) p++;
        const char *e = p;
        while (e > s && (e[-1] == '.' || e[-1] == ':')) e--;
        int call = 0;
        if (*p == '(') { /* saluta(nome): a function with its parameters */
            const char *q = p + 1;
            while (*q && *q != ')' && *q != '(' && *q != '\n' && q - p < 40) q++;
            if (*q == ')') { call = 1; p = e = q + 1; }
        }
        int len = (int)(e - s), ext = 0, sep = 0, und = 0, letter = 0;
        for (const char *q = e - 1; q > s && *q != '.'; q--) { ext++; letter |= isalpha((unsigned char)*q); }
        if (ext >= 8 || ext == len - 1 || !memchr(s, '.', len)) ext = 0;
        for (const char *q = s; q < e; q++) {
            if ((*q == '/' || *q == '\\') && q + 1 < e && name_char((unsigned char)q[1])) sep = 1;
            if (*q == '_') und = 1;
        }
        if (len < 2 || !(call || und || sep || (ext && letter))) continue;
        Buf w = { 0 };
        buf_add(&w, s, len);
        if (!n.s || !strstr(n.s, w.s)) {
            buf_add(&n, count ? ", " : "", -1);
            buf_add(&n, w.s, -1);
            count++;
        }
        buf_free(&w);
    }
    if (count) buf_printf(t, "[Names in the request, to use exactly as written: %s]\n", n.s);
    buf_free(&n);
}

/* Returns 0 when the model finished, 1 on interruption or error, 2 at the step limit. */
static int run_task(const char *task) {
    Buf t = { 0 };
    /* the agent program's notes go before the user's words, which end the message */
    if (nm == 0) { /* the first task of a conversation carries the date and the folder (not the system prompt) */
        char date[64], wd[1100];
        time_t now = time(NULL);
        strftime(date, sizeof(date), "%A, %B %d, %Y", localtime(&now));
        tools_folder(C->tools, wd, sizeof(wd));
        buf_printf(&t, "[Date: %s | Working folder: %s]\n", date, wd);
        g_noted_mode = -1;
    }
    Msg *u = msg_new("user");
    if (g_auto != g_noted_mode) { /* the mode note: in the first task, then only when /auto or /safe changed it */
        buf_add(&t, mode_note(), -1);
        g_noted_mode = g_auto;
    }
    names_note(&t, task);
    if (t.n) buf_add(&t, "\n", 1);
    buf_add(&t, task, -1);
    u->content = t.s;
    g_fail_sig[0] = 0;
    g_fail_count = 0;
    for (int step = 0, retried = 0;; step++) {
        if (step >= C->max_steps) {
            char m[160];
            snprintf(m, sizeof(m), "\n[stopped after %d steps: write 'continue' to go on, or give new instructions]\n",
                     C->max_steps);
            col(YELLOW);
            out(m);
            col(RESET);
            return 2;
        }
        g_stop = 0;
        tools_set_interrupt(C->tools, 0);
        Stream s;
        int r = model_call(&s);
        if (r < 0) {
            stream_free(&s);
            col(YELLOW);
            out("\n[interrupted]\n");
            col(RESET);
            return 1;
        }
        if (r == 0) {
            int too_long = strstr(s.error, "context size") != NULL;
            if (too_long && !retried && compact()) {
                col(DIM);
                out("  [context full: old tool outputs shortened, retrying]\n");
                col(RESET);
                stream_free(&s);
                retried = 1;
                step--;
                continue;
            }
            col(RED);
            out("\n[error] ");
            out(s.error);
            if (too_long) out(" (start over with /reset, or a larger context with -c)");
            out("\n");
            col(RESET);
            stream_free(&s);
            return 1;
        }
        retried = 0;
        Msg *a = msg_new("assistant");
        a->content = dup_n(s.content.s ? s.content.s : "", s.content.n);
        if (s.ncalls) {
            Buf arr = { 0 };
            buf_add(&arr, "[", 1);
            buf_add(&arr, s.calls.s, s.calls.n);
            buf_add(&arr, "]", 1);
            a->calls = arr.s;
        }
        int ncalls = s.ncalls;
        if (!strcmp(s.finish, "length") && !ncalls) {
            col(YELLOW);
            out("[the answer reached the token limit]\n");
            col(RESET);
        }
        stream_free(&s);
        if (!ncalls) return 0;
        Json *calls = json_parse(a->calls, (int)strlen(a->calls), NULL, 0);
        int go = 1;
        for (const Json *c = calls ? calls->child : NULL; c; c = c->next) {
            if (!go) { /* every call needs a result: the rest are skipped */
                Msg *m = msg_new("tool");
                m->content = dup_n("not run: the user interrupted the task", -1);
                snprintf(m->id, sizeof(m->id), "%s", json_str(json_get(c, "id"), ""));
                continue;
            }
            go = do_call(c);
        }
        json_free(calls);
        if (!go) {
            col(YELLOW);
            out("\n[interrupted: tell me how to continue]\n");
            col(RESET);
            return 1;
        }
    }
}

/* Nothing in the system prompt changes from day to day (the date goes with the first task of a
 * conversation): with the tool schemas it is a prefix the server processes once and then reuses
 * from its cache on disk, also in later sessions. */
static void build_system(void) {
    Buf b = { 0 };
    buf_add(&b,
            "You are the Pithos agent: you work in a terminal on the user's computer and act through tools. You run "
            "commands, read and change files, follow background processes and search the web.\n\n",
            -1);
    buf_add(&b, tools_env_info(C->tools), -1);
    buf_add(&b,
            "\nHow to work:\n"
            "- Check the facts first (files, versions, what is installed), then act step by step.\n"
            "- After every command read the exit code, the output and the time it took: never assume that a command worked.\n"
            "- When something fails, read the error, find the cause, fix it and try again with a corrected command. "
            "Do not repeat a failing command unchanged; after three failed attempts at the same problem, change "
            "approach or ask the user.\n"
            "- Use edit_file for changes to existing files (read them first) and write_file for new files.\n"
            "- Before saying that the task is done, verify the result: run the program or the tests, read the file back.\n"
            "- Several independent tool calls can go in the same answer.\n"
            "- Be brief. At the end, summarize what you did and how you verified it.\n"
            "- Answer in the language the user writes in, also after tool results in English. Keep the names the "
            "user gives (files, folders, functions) exactly as written.\n"
            "Notes in square brackets at the start of the user's messages come from the agent program, not from the "
            "user (the date and working folder, the mode when it is set or changed, the names in the request): they "
            "are in English, the user's words follow them.",
            -1);
    if (C->system && *C->system) {
        buf_add(&b, "\n\n", 2);
        buf_add(&b, C->system, -1);
    }
    g_system = b.s;
}

static void build_tools(void) {
    /* MCP servers start in the background: give them time to list their tools */
    for (int i = 0; i < 200; i++) {
        Buf b = { 0 };
        tools_list_json(C->tools, &b);
        int starting = strstr(b.s, "\"status\":\"starting\"") != NULL;
        buf_free(&b);
        if (!starting) break;
        PithosLock *pause = lock_create();
        lock_acquire(pause);
        lock_wait_ms(pause, 100);
        lock_release(pause);
        lock_destroy(pause);
    }
    Buf b = { 0 }, o = { 0 };
    tools_list_json(C->tools, &b);
    Json *j = json_parse(b.s, b.n, NULL, 0);
    buf_add(&o, "[", 1);
    int n = 0;
    for (const Json *t = json_get(j, "tools") ? json_get(j, "tools")->child : NULL; t; t = t->next) {
        if (n++) buf_add(&o, ",", 1);
        buf_add(&o, "{\"type\":\"function\",\"function\":", -1);
        json_write(&o, json_get(t, "function"));
        buf_add(&o, "}", 1);
    }
    buf_add(&o, "]", 1);
    json_free(j);
    buf_free(&b);
    g_tools = o.s;
}

/* ------------------------------------------------------------------ start-up banner */

/* The Pandora mark (web/brand/pandora-mark.svg) at 20 x 18 pixels, in white: two pixel rows per text
 * row with half blocks. */
static const char *const LOGO[] = {
    ".........#####......", ".......#########....",
    "......###########...", ".....#############..",
    ".....##############.", "....###############.",
    "....##############.#", "...###############.#",
    "...##########..###.#", "...#########....##.#",
    "..##########....####", "..##########....####",
    ".###########...####.", ".##################.",
    "##################..", "##################..",
    "......##########....", ".........######.....",
};
#define LOGO_W 20
#define LOGO_H 18
#define LOGO_FG "\x1b[38;2;236;236;236m"

/* One text column of the logo (two pixel rows). */
static void logo_cell(int row, int x) {
    int top = LOGO[2 * row][x] == '#', bot = LOGO[2 * row + 1][x] == '#';
    out(top && bot ? "\xe2\x96\x88" : top ? "\xe2\x96\x80" : bot ? "\xe2\x96\x84" : " "); /* █ ▀ ▄ */
}

/* Text cut to fit max columns (counting UTF-8 characters); keep_end: drop the start instead
 * (the informative part of a path is its end). */
static void out_fit(const char *s, int max, int keep_end) {
    int cols = 0;
    const char *p = s;
    while (*p && cols < max) {
        p++;
        while ((*p & 0xC0) == 0x80) p++;
        cols++;
    }
    if (*p && max > 3 && !keep_end) {
        const char *q = s;
        for (int k = 0; k < max - 3; k++) {
            q++;
            while ((*q & 0xC0) == 0x80) q++;
        }
        outn(s, (int)(q - s));
        out("...");
        return;
    }
    if (*p && max > 3) {
        int n = 0;
        for (const char *q = s; *q; q++) n += (*q & 0xC0) != 0x80;
        const char *q = s;
        for (int skip = n - (max - 3); skip > 0 && *q; skip--) {
            q++;
            while ((*q & 0xC0) == 0x80) q++;
        }
        out("...");
        out(q);
        return;
    }
    outn(s, (int)(p - s));
}

static void banner(const char *os, const char *folder) {
    const char *mode = g_auto ? (C->yolo ? "autonomous mode, no safety checks" : "autonomous mode: risky commands ask first")
                              : "safe mode: every action needs your approval";
    char title[64];
    snprintf(title, sizeof(title), "  local AI agent  v%s", C->version ? C->version : "");
    if (!C->color) {
        printf("\nPithos agent v%s\n%s\n%s\n%s\n", C->version ? C->version : "", os, folder, mode);
        fflush(stdout);
        return;
    }
    const char *info[3] = { os, folder, mode };
    int cols = console_columns(), with_logo = cols >= LOGO_W + 3 + 40;
    out("\n");
    /* the text lines (name, system, folder, mode) beside the middle rows of the mark */
    int rows = with_logo ? LOGO_H / 2 : 4, top = with_logo ? 2 : 0, room = cols - (with_logo ? LOGO_W + 3 : 0) - 1;
    for (int r = 0; r < rows; r++) {
        if (with_logo) {
            out(LOGO_FG);
            for (int x = 0; x < LOGO_W; x++) logo_cell(r, x);
            out(RESET "   ");
        }
        int k = r - top;
        if (k == 0) {
            out(BOLD "Pithos" RESET DIM);
            out_fit(title, room - 6, 0);
        } else if (k >= 1 && k <= 3) {
            out(k == 3 ? (g_auto ? YELLOW : GREEN) : DIM);
            out_fit(info[k - 1], room, k == 2);
        }
        out(RESET "\n");
    }
}

void agent_banner(const AgentConfig *cfg) {
    const AgentConfig *keep = C;
    int keep_auto = g_auto;
    C = cfg;
    g_auto = cfg->autonomous;
    char os[256], folder[1100];
    os_describe(os, sizeof(os));
    char *v = strstr(os, "(version "); /* shorter for the banner: "(version 10.0, build N)" -> "(build N)" */
    char *b = v ? strstr(v, "build ") : NULL;
    if (b) memmove(v + 1, b, strlen(b) + 1);
    if (!dir_current(folder, sizeof(folder))) snprintf(folder, sizeof(folder), ".");
    banner(os, folder);
    C = keep;
    g_auto = keep_auto;
}

static void show_mode(void) {
    col(BOLD);
    out(g_auto ? "mode: autonomous" : "mode: safe");
    col(RESET);
    out(g_auto ? (C->yolo ? " - works on its own, without asking even for destructive commands\n"
                          : " - works on its own; destructive commands still need your approval\n")
               : " - every action needs your approval\n");
}

static void show_help(void) {
    out("  /auto   autonomous mode       /safe   safe mode\n"
        "  /reset  new conversation      /tools  list the tools\n"
        "  /reasoning high|medium|low|off   how much the model reasons before it acts\n"
        "  /exit   quit                  Ctrl+C  stop the current step\n");
}

/* /reasoning [level]: shows or sets the level sent with the next requests. */
static void set_reasoning(const char *arg) {
    while (isspace((unsigned char)*arg)) arg++;
    int budget;
    if (*arg && !think_parse(arg, &budget)) {
        out("use /reasoning high, medium, low, off or a number of tokens\n");
        return;
    }
    if (*arg) snprintf(g_effort, sizeof(g_effort), "%s", arg);
    char m[120];
    snprintf(m, sizeof(m), "reasoning: %s\n", g_effort[0] ? g_effort : "high (the server's default)");
    out(m);
}

static void show_tools(void) {
    Json *j = json_parse(g_tools, (int)strlen(g_tools), NULL, 0);
    for (const Json *t = j ? j->child : NULL; t; t = t->next) {
        const char *name = json_str(json_get(json_get(t, "function"), "name"), "?");
        char m[200];
        snprintf(m, sizeof(m), "  %-24s%s\n", name, tools_confirm(C->tools, name) ? " (changes things)" : "");
        out(m);
    }
    json_free(j);
}

/* ------------------------------------------------------------------ warm-up */

/* While the user writes the first task, the system prompt and the tool schemas (1,400-2,500
 * tokens) are processed with an empty message and a one-token answer, so the first task only
 * processes itself. A task sent before it ends waits for the engine lock and reuses it. */
static struct {
    Buf req;
    volatile int stop;
    PithosThread *th;
} W;

static void warm_sink(void *u, const char *s, int n) { (void)u; (void)s; (void)n; }

static void warm_run(void *arg) {
    (void)arg;
    server_local_chat(W.req.s, W.req.n, warm_sink, NULL, &W.stop);
    g_warming = 0;
}

static void warm_start(void) {
    buf_add(&W.req, "{\"messages\":[{\"role\":\"system\",\"content\":", -1);
    buf_json_str(&W.req, g_system, -1);
    buf_add(&W.req, "},{\"role\":\"user\",\"content\":\"\"}],\"tools\":", -1);
    buf_add(&W.req, g_tools, -1);
    if (g_effort[0]) { /* Inkling writes the level as a system message: part of the prefix */
        buf_add(&W.req, ",\"reasoning_effort\":", -1);
        buf_json_str(&W.req, g_effort, -1);
    }
    buf_add(&W.req, ",\"max_tokens\":1}", -1);
    W.stop = 0;
    g_warming = 1;
    W.th = thread_create(warm_run, NULL);
}

static void warm_end(void) {
    if (W.th) {
        W.stop = 1; /* still running only if the user quits at once */
        thread_join(W.th);
        W.th = NULL;
    }
    buf_free(&W.req);
}

int agent_run(const AgentConfig *cfg) {
    C = cfg;
    g_auto = cfg->autonomous;
    snprintf(g_effort, sizeof(g_effort), "%s", cfg->reasoning ? cfg->reasoning : "");
    console_on_interrupt(on_ctrl_c);
    build_tools();
    build_system();

    if (!cfg->banner_shown) agent_banner(cfg);
    C = cfg;

    int rc = 0;
    if (cfg->task) {
        out("\n> ");
        out(cfg->task);
        out("\n");
        rc = run_task(cfg->task);
    } else {
        warm_start();
        out("Type a task, or /help.\n");
        static char line[65536];
        for (;;) {
            col(BOLD GREEN);
            out("\n> ");
            col(RESET);
            g_stop = 0;
            if (!console_read_line(line, sizeof(line))) {
                if (g_stop) { /* Ctrl+C at the prompt */
                    out("\n(type /exit to quit)\n");
                    continue;
                }
                break;
            }
            char *s = line;
            while (isspace((unsigned char)*s)) s++;
            if (!*s) continue;
            if (!strcmp(s, "/exit") || !strcmp(s, "/quit")) break;
            if (!strcmp(s, "/auto")) { g_auto = 1; show_mode(); continue; }
            if (!strcmp(s, "/safe")) { g_auto = 0; show_mode(); continue; }
            if (!strcmp(s, "/reset")) { msgs_clear(); n_always = 0; out("new conversation\n"); continue; }
            if (!strcmp(s, "/tools")) { show_tools(); continue; }
            if (!strncmp(s, "/reasoning", 10) && (!s[10] || isspace((unsigned char)s[10]))) { set_reasoning(s + 10); continue; }
            if (!strcmp(s, "/help") || !strcmp(s, "/?")) { show_help(); continue; }
            rc = run_task(s);
        }
    }
    warm_end();
    console_on_interrupt(NULL);
    msgs_clear();
    free(M);
    free(g_system);
    free(g_tools);
    return rc;
}
