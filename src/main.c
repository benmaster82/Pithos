/* main.c - pithos command line: chat, single prompt, raw completion, benchmark, tokenizer test. */
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "agent.h"
#include "decide.h"
#include "audio.h"
#include "speech.h"
#include "gpu.h"
#include "gpu_dx.h"
#include "gpu_vk.h"
#include "model.h"
#include "pcache.h"
#include "platform.h"
#include "quant.h"
#include "sampler.h"
#include "server.h"
#include "tools.h"
#include "json.h"
#include "tokenizer.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_DOTPROD)
#include <sys/auxv.h>
#endif

#define VERSION "0.9.7.1"

typedef struct {
    const char *model, *prompt, *system, *kernels, *tokenize, *ppl, *decide, *embed;
    int set_size;                   /* --set-size: questions read together after a state (d1) */
    const char *audio, *mmproj;     /* --audio WAV and its LFM3-Audio / LFM3-Omni projector */
    const char *image[8];           /* --image: pictures (LFM3-Omni) */
    int n_image;
    const char *tts, *tts_voice, *tts_lang, *out;   /* --tts TEXT spoken into -o WAV */
    float tts_temp;
    int tts_temp_set;
    const char *host, *alias, *api_key, *cache_dir, *ui_path, *workspace, *mcp, *tool_name, *tool_args;
    int tools_list;
    int port, server, cache_mb, open_browser, tools, web, read_only, ctx_set, shell, workspace_set;
    int agent, agent_auto, yolo, max_steps, agent_think;
    int threads, n_ctx, n_batch, n_predict;
    int batch_set;                  /* -b given */
    int interactive, raw, bench, show_think, keep_think, prefetch, mlock, stats, verbose, ids;
    int stream_mb;              /* --stream-experts: MB of routed experts in memory, the others read when needed */
    int gpu_auto, gpu_use;      /* --gpu auto (decided once the model is known) / the USE_* backends */
    int gpu_device, gpu_mem, gpu_dense, vk_device;
    int bench_pp, bench_tg;
    int think_budget;           /* THINK_FULL / THINK_OFF / reasoning tokens (--reasoning) */
    const char *reasoning;      /* --reasoning as given (the terminal agent shows and sends it) */
    SamplerParams sp;
    int sp_set;                 /* SP_* bits: the sampling options given on the command line */
} Args;

enum { SP_TEMP = 1, SP_TOP_K = 2, SP_TOP_P = 4, SP_MIN_P = 8, SP_REPEAT = 16, SP_PRESENCE = 32 };

static int g_color = 1;

/* ------------------------------------------------------------------ console */

static void console_init(void) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode;
    if (GetConsoleMode(h, &mode)) {
        if (!SetConsoleMode(h, mode | 0x0004 /* ENABLE_VIRTUAL_TERMINAL_PROCESSING */)) g_color = 0;
    } else {
        g_color = 0; /* redirected */
    }
#else
    g_color = isatty(1);
#endif
    const char *force = getenv("PITHOS_COLOR"); /* 1: colors even through a pipe, 0: never */
    if (force && *force) g_color = *force != '0';
}

/* Streams token bytes to stdout, holding back incomplete UTF-8 sequences. */
typedef struct { char pend[8]; int np; } Utf8Out;

static void out_bytes(Utf8Out *u, const char *s, int n) {
    char buf[1024];
    int bl = 0;
    for (int i = 0; i < n; i++) {
        u->pend[u->np++] = s[i];
        unsigned char c0 = (unsigned char)u->pend[0];
        int need = c0 < 0x80 ? 1 : (c0 >> 5) == 6 ? 2 : (c0 >> 4) == 14 ? 3 : (c0 >> 3) == 30 ? 4 : 1;
        if (u->np >= need || u->np >= 4) {
            if (bl + u->np > (int)sizeof(buf)) { fwrite(buf, 1, (size_t)bl, stdout); bl = 0; }
            memcpy(buf + bl, u->pend, (size_t)u->np);
            bl += u->np;
            u->np = 0;
        }
    }
    if (bl) fwrite(buf, 1, (size_t)bl, stdout);
    fflush(stdout);
}

static void out_str(const char *s) { fputs(s, stdout); fflush(stdout); }
static void color(const char *code) { if (g_color) out_str(code); }

/* ------------------------------------------------------------------ helpers */

typedef struct { char *s; int n, cap; } Str;

static void str_add(Str *b, const char *s, int n) {
    if (n < 0) n = (int)strlen(s);
    if (b->n + n + 1 > b->cap) {
        b->cap = (b->n + n + 1) * 2;
        b->s = (char *)realloc(b->s, (size_t)b->cap);
    }
    memcpy(b->s + b->n, s, (size_t)n);
    b->n += n;
    b->s[b->n] = 0;
}

static int *encode(const Tokenizer *tk, const char *text, int *n_out) {
    int len = (int)strlen(text);
    int cap = len + 16;
    int *ids = (int *)malloc(sizeof(int) * cap);
    int n = tok_encode(tk, text, len, 1, ids, cap);
    if (n > cap) {
        ids = (int *)realloc(ids, sizeof(int) * n);
        n = tok_encode(tk, text, len, 1, ids, n);
    }
    *n_out = n;
    return ids;
}

typedef struct { char path[16][512]; int n; const char *dir; int embed; } FoundModels;

static void collect_gguf(const char *name, void *u) {
    FoundModels *f = (FoundModels *)u;
    const size_t l = strlen(name);
    if (l <= 5 || strcmp(name + l - 5, ".gguf")) return; /* also skips unfinished *.gguf.part */
    if (!strncmp(name, "mmproj", 6)) return;            /* a projector, not a model */
    if (!strstr(name, "-Embedding-") != !f->embed) return;   /* embedding models only for --embed */
    if (f->n < 16) snprintf(f->path[f->n], sizeof(f->path[0]), "%s/%s", f->dir, name);
    f->n++;
}

typedef struct { const char *stem, *quant; char best[512]; int score; const char *dir; } FoundProj;

static void collect_mmproj(const char *name, void *u) {
    FoundProj *f = (FoundProj *)u;
    const size_t l = strlen(name);
    if (l <= 12 || strncmp(name, "mmproj-", 7) || strcmp(name + l - 5, ".gguf")) return;
    /* only the model's own projector (mmproj-STEM-...), in the model's quantization if there */
    if (strncmp(name + 7, f->stem, strlen(f->stem))) return;
    const int sc = 1 + (f->quant[0] && strstr(name, f->quant) != NULL);
    if (sc > f->score || (sc == f->score && strcmp(name, f->best + strlen(f->dir) + 1) < 0)) {
        f->score = sc;
        snprintf(f->best, sizeof(f->best), "%s/%s", f->dir, name);
    }
}

/* --mmproj, else the projector next to the model: mmproj-<model name without its quantization>* */
static int find_mmproj(const char *model, const char *given, char *out, int cap) {
    if (given) { snprintf(out, (size_t)cap, "%s", given); return 1; }
    char dir[512], stem[256], quant[64] = "";
    const char *b = model + strlen(model);
    while (b > model && b[-1] != '/' && b[-1] != '\\') b--;
    snprintf(dir, sizeof(dir), "%.*s", b > model ? (int)(b - model - 1) : 1, b > model ? model : ".");
    snprintf(stem, sizeof(stem), "%s", b);
    char *dot = strstr(stem, ".gguf");
    if (dot) *dot = 0;
    static const char *qs[] = { "-Q", "-IQ", "-F16", "-BF16", "-F32" };
    char *cut = NULL;
    for (size_t i = 0; i < sizeof(qs) / sizeof(qs[0]); i++) {
        char *q = strstr(stem, qs[i]);
        if (q && (!cut || q < cut)) cut = q;
    }
    if (cut) { snprintf(quant, sizeof(quant), "%s", cut + 1); *cut = 0; }
    FoundProj f = { stem, quant, "", 0, dir };
    dir_list(dir, collect_mmproj, &f);
    if (!f.score) return 0;
    snprintf(out, (size_t)cap, "%s", f.best);
    return 1;
}

/* Without -m: the reference model if it is there, otherwise the only GGUF in the model folders
 * (with --embed the only embedding model, *-Embedding-*, which the others leave out).
 * With several, or none, it says what it found and returns NULL. */
static const char *default_model_path(int embed) {
    static const char *dirs[] = { "models", "../models", "../../models" };
    static const char *ref = "LFM2.5-24B-A2B-Q4_K_M.gguf";
    static char path[512];
    const int nd = (int)(sizeof(dirs) / sizeof(dirs[0]));
    for (int i = 0; !embed && i < nd; i++) {
        snprintf(path, sizeof(path), "%s/%s", dirs[i], ref);
        FILE *f = fopen(path, "rb");
        if (f) { fclose(f); return path; }
    }
    static FoundModels found;
    found.n = 0;
    found.embed = embed;
    for (int i = 0; i < nd; i++) {
        found.dir = dirs[i];
        dir_list(dirs[i], collect_gguf, &found);
    }
    if (found.n == 1) {
        snprintf(path, sizeof(path), "%s", found.path[0]);
        fprintf(stderr, "no -m given: using the only model found, %s\n", path);
        return path;
    }
    if (found.n > 1) {
        qsort(found.path, (size_t)(found.n < 16 ? found.n : 16), sizeof(found.path[0]),
              (int (*)(const void *, const void *))strcmp); /* the same order on every OS */
        fprintf(stderr, "no -m given and %d models found; choose one:\n", found.n);
        for (int i = 0; i < found.n && i < 16; i++) fprintf(stderr, "  -m %s\n", found.path[i]);
        if (found.n > 16) fprintf(stderr, "  ...\n");
    } else if (embed) {
        fprintf(stderr, "no embedding model (*-Embedding-*.gguf) found in models/ (also looked in ../models and ../../models).\n"
                        "Download LFM2.5-Embedding-350M (README; on Linux: bash build.sh --download-model=lfm2.5-embedding)\n"
                        "or pass its path with -m PATH.\n");
    } else {
        fprintf(stderr, "no model found in models/ (also looked in ../models and ../../models).\n"
                        "Download one (README: \"Downloading the model\"; on Linux: bash build.sh --list-models)\n"
                        "or pass its path with -m PATH.\n");
    }
    return NULL;
}

static void usage(void) {
    printf(
        "Pithos " VERSION " - dependency-free C inference engine for LFM2 / LFM2-MoE / LFM3 GGUF models\n\n"
        "usage: pithos [options]\n"
        "  -m, --model PATH        GGUF model (default: models/LFM2.5-24B-A2B-Q4_K_M.gguf, else the only\n"
        "                          .gguf in models/; also looked up in ../models and ../../models)\n"
        "  -p, --prompt TEXT       single prompt (chat template applied), then exit\n"
        "  -f, --file PATH         read the prompt from a file\n"
        "  -s, --system TEXT       system prompt\n"
        "      --audio FILE        a WAV file the model hears before the prompt (LFM3-Audio, LFM3-Omni),\n"
        "                          e.g. with -s \"Perform ASR in English.\" for a transcription\n"
        "      --image FILE        a PNG or JPEG picture the model sees before the prompt (LFM3-Omni);\n"
        "                          up to 8, in order, before the --audio clip\n"
        "      --mmproj FILE       the audio or vision projector (default: the mmproj-*.gguf next to the model)\n"
        "      --tts TEXT          speak TEXT into a WAV file (LFM3-Audio, LFM3-Omni), see -o, --tts-voice, --tts-lang\n"
        "      --tts-voice V       female (default) or male\n"
        "      --tts-lang L        language of the speech: en (default), it, fr, de, es, pt, ... (ISO code)\n"
        "      --tts-temp F        temperature of the speech codes (default: the projector's, 1.0 LFM3-Audio, 0.4 LFM3-Omni)\n"
        "  -o, --output FILE       the WAV file of --tts (default speech.wav)\n"
        "  -i, --interactive       interactive chat (default when no prompt is given)\n"
        "      --raw               no chat template: plain text completion of the prompt\n"
        "  -n, --n-predict N       max new tokens per answer (default 4096; server: until the context is full)\n"
        "  -c, --ctx N             context size in tokens (default 8192, max 131072)\n"
        "  -t, --threads N         worker threads (default: physical cores)\n"
        "  -b, --batch N           prompt-processing batch (default 64)\n"
        "      --temp F            temperature (default 0.1, model card; Qwen3.6: 1.0)\n"
        "      --top-k N           top-k (default 50; Qwen3.6: 20)\n"
        "      --top-p F           top-p (default 1.0 = off; Qwen3.6: 0.95)\n"
        "      --min-p F           min-p (default 0 = off)\n"
        "      --repeat-penalty F  repetition penalty (default 1.05; Qwen3.6: 1.0 = off)\n"
        "      --repeat-last-n N   penalty window (default 64)\n"
        "      --presence-penalty F  subtracted from tokens already in the answer (default 0; Qwen3.6: 1.5)\n"
        "                          Qwen3.6's are its model card's for reasoning; with the reasoning off\n"
        "                          the server uses temperature 0.7 and top-p 0.8 (its non-thinking ones)\n"
        "      --seed N            RNG seed (default 42)\n"
        "      --reasoning R       how much the model reasons before answering: high (default, no limit),\n"
        "                          medium, low, off, or a number of tokens; server requests can override it\n"
        "      --hide-think        do not print the reasoning section\n"
        "      --keep-think        keep past reasoning in context (template preserve_thinking)\n"
        "      --prefetch, --no-prefetch\n"
        "                          background read-ahead of experts (default: on if the model exceeds free RAM)\n"
        "      --mlock             try to lock the whole model in RAM\n"
        "      --stream-experts MB keep at most MB of routed experts in memory, reading the others from the\n"
        "                          file when a token needs them: a model larger than the memory (the Xbox);\n"
        "                          with --gpu d3d12 the most used ones in GPU memory\n"
        "      --gpu B             which GPU backend does the work (default auto):\n"
        "                            auto    dense models (LFM3): Vulkan on a discrete NVIDIA GPU;\n"
        "                                    models with experts, or no such GPU: a dedicated OpenCL GPU,\n"
        "                                    else (over 64 experts: Qwen3.6) Vulkan matmuls on that NVIDIA GPU\n"
        "                            off     CPU only (same as --cpu)\n"
        "                            vulkan  the whole forward pass on a Vulkan GPU (Windows, Linux);\n"
        "                                    with experts: the dense matmuls\n"
        "                            d3d12   the same on a Direct3D 12 GPU (Windows; Xbox in Game mode)\n"
        "                            opencl  hot experts and dense layers on an OpenCL GPU\n"
        "                            opencl+vulkan, opencl+d3d12: OpenCL, with the prompt matmuls on the other\n"
        "      --cpu               CPU only\n"
        "      --gpu-device N      device N of the --gpu backend (see --list-gpus; integrated GPUs too)\n"
        "      --list-gpus         list the OpenCL, Direct3D 12 and Vulkan devices and exit\n"
        "      --gpu-mem MB        OpenCL: VRAM budget (default: VRAM - 900 MB)\n"
        "      --no-gpu-dense      OpenCL: keep attention/convolution/output on the CPU (GPU only for experts)\n"
        "      --no-gpu, --d3d12, --vulkan, --vulkan-device N\n"
        "                          the options before --gpu, with the same meaning (see README)\n"
        "      --kernels K         force kernels: auto | scalar | avx (no AVX2)\n"
        "      --bench [PP,TG]     benchmark prompt processing and generation (default 128,64)\n"
        "      --tokenize TEXT     print token ids for TEXT and exit\n"
        "      --ids               print generated token ids (for testing)\n"
        "      --ppl FILE          perplexity of FILE in chunks of -c tokens (llama-perplexity method)\n"
        "      --decide FILE       a decision model (d1): answer the request in FILE (JSON: state, questions)\n"
        "      --set-size N        d1: questions read together after their state (default 16; 1: one a pass)\n"
        "      --embed TEXT        an embedding model: print the vector of TEXT (JSON array, length 1);\n"
        "                          start it with \"query: \" or \"document: \" as its model card says\n"
        "      --stats             print timing breakdown after each answer\n"
        "\nserver (OpenAI-compatible API + web chat):\n"
        "      --server            start the HTTP server instead of the terminal chat\n"
        "      --host ADDR         listen address (default 127.0.0.1; 0.0.0.0 = whole network)\n"
        "      --port N            port (default 8080)\n"
        "      --alias NAME        model id reported by the API (default: file name)\n"
        "      --api-key KEY       require Authorization: Bearer KEY on /v1\n"
        "      --cache-dir DIR     where conversations are kept for prompt reuse (default MODEL.pithos-cache)\n"
        "      --cache-mb N        disk budget for stored conversations (default 4096)\n"
        "      --no-cache          keep reused prompts in memory only\n"
        "      --ui FILE           serve this HTML file instead of the embedded interface\n"
        "      --open              open the web interface in the browser when ready\n"
        "\nterminal agent (works on tasks with shell commands, files, web and MCP tools):\n"
        "      --agent             interactive agent session in safe mode: every action needs your approval\n"
        "      --auto              autonomous mode: works on its own until the task is done (also /auto, /safe)\n"
        "      --yolo              with --auto, do not ask even for destructive commands (rm -rf, git push...)\n"
        "      --max-steps N       model calls per task before stopping to ask (default 40)\n"
        "      --show-think        stream the reasoning instead of a counter\n"
        "      -p / -f TASK        run one task and exit\n"
        "\nagent tools (web UI agent mode, /v1/tools):\n"
        "      --workspace DIR     folder the file tools can read and write (default ./workspace; agent: .)\n"
        "      --shell             also offer run_command and the process tools in the web UI\n"
        "      --mcp FILE          MCP servers to start, mcp.json format (default ./mcp.json if present)\n"
        "      --read-only         no write_file tool\n"
        "      --no-web            no web_search / fetch_url tools\n"
        "      --no-tools          disable all agent tools\n"
        "      --tools-list        print the available tools (built-in + MCP) and exit, without the model\n"
        "      --tool NAME [JSON]  run one tool with JSON arguments and print the result, without the model\n"
        "  -v, --verbose           more information while loading\n"
        "  -h, --help              this help\n");
}

enum { USE_CL = 1, USE_DX = 2, USE_VK = 4 };

static int gpu_parse(const char *v, int *use) {
    static const struct { const char *name; int use; } t[] = {
        {"auto", USE_CL}, {"off", 0}, {"vulkan", USE_VK}, {"d3d12", USE_DX},
        {"opencl", USE_CL}, {"opencl+vulkan", USE_CL | USE_VK}, {"opencl+d3d12", USE_CL | USE_DX}};
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++)
        if (!strcmp(v, t[i].name)) { *use = t[i].use; return 1; }
    return 0;
}

static void gpu_legacy(Args *a) {
    if (a->gpu_auto) { a->gpu_auto = 0; a->gpu_use = USE_CL; }
}

static Gpu *start_cl(const Model *m, Context *ctx, const Args *a, int device, char *info, int len) {
    if (m->xc) {   /* OpenCL keeps experts in VRAM, read from the whole mapping */
        snprintf(info, (size_t)len, "not with --stream-experts");
        return NULL;
    }
    char prof[1100];
    snprintf(prof, sizeof(prof), "%s.pithos-experts", a->model);
    Gpu *g = gpu_create(m, device, a->gpu_mem, a->n_batch, a->gpu_dense ? a->n_ctx : 0, prof, info, len);
    if (g) ctx_set_gpu(ctx, g);
    return g;
}

/* info: the device, then (after a newline) what runs on it */
static void add_role(char *info, int len, int whole, const char *more) {
    const size_t n = strlen(info);
    if (more[0]) snprintf(info + n, (size_t)len - n, "\n%s%s", whole ? "" : "matmuls only: ", more);
}

static Dx *start_dx(const Model *m, Context *ctx, int device, char *info, int len) {
    Dx *d = dx_create(m, device, info, len);
    if (d) {
        char more[512] = "";
        const int whole = ctx_set_dx(ctx, d, more, sizeof(more));
        add_role(info, len, whole, more);
        const size_t freed = ctx_drop_gpu_copies(ctx);
        if (freed) {
            const size_t n = strlen(info);
            snprintf(info + n, (size_t)len - n, "\n%.0f MB of them freed from the memory (--stream-experts)", freed / 1048576.0);
        }
        const int slots = ctx_experts_on_gpu(ctx);
        if (slots) {
            const size_t n = strlen(info);
            snprintf(info + n, (size_t)len - n, "\nthe routed experts on the GPU too: %d of them at a time, read from the file when needed", slots);
        }
    }
    return d;
}

static Vulkan *start_vk(const Model *m, Context *ctx, int device, char *info, int len) {
    Vulkan *v = vk_create(m, device, info, len);
    if (v) {
        char more[512] = "";
        const int whole = ctx_set_vk(ctx, v, more, sizeof(more));
        add_role(info, len, whole, more);
    }
    return v;
}

/* "GPU: <backend> | <device>", what runs on it on the next line */
static void print_gpu(const char *backend, const char *info) {
    const char *nl = strchr(info, '\n');
    fprintf(stderr, "GPU: %s | %.*s\n", backend, nl ? (int)(nl - info) : (int)strlen(info), info);
    if (nl) fprintf(stderr, "     %s\n", nl + 1);
}

/* context tokens --bench uses: the prompt pass, or up to 16 prompt tokens plus the generation pass */
static int bench_need(const Args *a) {
    const int pp = a->bench_pp > 0 ? a->bench_pp : 0, tg = a->bench_tg > 0 ? a->bench_tg : 0;
    const int gen = (pp < 16 ? pp : 16) + tg;
    return pp > gen ? pp : gen;
}

static int parse_args(int argc, char **argv, Args *a) {
    memset(a, 0, sizeof(*a));
    a->n_ctx = 8192;
    a->n_batch = 64;
    a->n_predict = -1;
    a->host = "127.0.0.1";
    a->port = 8080;
    a->cache_mb = 4096;
    a->tools = 1;
    a->web = 1;
    a->workspace = "workspace";
    a->show_think = 1;
    a->prefetch = -1;
    a->gpu_auto = 1;
    a->gpu_dense = 1;
    a->gpu_device = -1;
    a->vk_device = -1;
    a->show_think = 1;
    a->bench_pp = 128;
    a->bench_tg = 64;
    a->think_budget = THINK_FULL;
    a->sp.temp = 0.1f;
    a->sp.top_k = 50;
    a->sp.top_p = 1.0f;
    a->sp.min_p = 0.0f;
    a->sp.repeat_penalty = 1.05f;
    a->sp.repeat_last_n = 64;
    a->sp.seed = 42;
    for (int i = 1; i < argc; i++) {
        const char *s = argv[i];
#define NEXT() (i + 1 < argc ? argv[++i] : (fprintf(stderr, "missing value for %s\n", s), exit(1), ""))
        if (!strcmp(s, "-m") || !strcmp(s, "--model")) a->model = NEXT();
        else if (!strcmp(s, "-p") || !strcmp(s, "--prompt")) a->prompt = NEXT();
        else if (!strcmp(s, "--audio")) a->audio = NEXT();
        else if (!strcmp(s, "--image")) {
            const char *f = NEXT();
            if (a->n_image < 8) a->image[a->n_image++] = f;
            else { fprintf(stderr, "error: at most 8 --image\n"); exit(1); }
        }
        else if (!strcmp(s, "--mmproj")) a->mmproj = NEXT();
        else if (!strcmp(s, "--tts")) a->tts = NEXT();
        else if (!strcmp(s, "--tts-voice")) a->tts_voice = NEXT();
        else if (!strcmp(s, "--tts-lang")) a->tts_lang = NEXT();
        else if (!strcmp(s, "--tts-temp")) { a->tts_temp = (float)atof(NEXT()); a->tts_temp_set = 1; }
        else if (!strcmp(s, "-o") || !strcmp(s, "--output")) a->out = NEXT();
        else if (!strcmp(s, "-f") || !strcmp(s, "--file")) {
            const char *path = NEXT();
            FILE *f = fopen(path, "rb");
            if (!f) { fprintf(stderr, "cannot read %s\n", path); return 0; }
            fseek(f, 0, SEEK_END);
            long n = ftell(f);
            fseek(f, 0, SEEK_SET);
            char *b = (char *)malloc((size_t)n + 1);
            n = (long)fread(b, 1, (size_t)n, f);
            b[n] = 0;
            fclose(f);
            a->prompt = b;
        }
        else if (!strcmp(s, "-s") || !strcmp(s, "--system")) a->system = NEXT();
        else if (!strcmp(s, "-i") || !strcmp(s, "--interactive")) a->interactive = 1;
        else if (!strcmp(s, "--raw")) a->raw = 1;
        else if (!strcmp(s, "-n") || !strcmp(s, "--n-predict")) a->n_predict = atoi(NEXT());
        else if (!strcmp(s, "-c") || !strcmp(s, "--ctx")) { a->n_ctx = atoi(NEXT()); a->ctx_set = 1; }
        else if (!strcmp(s, "-t") || !strcmp(s, "--threads")) a->threads = atoi(NEXT());
        else if (!strcmp(s, "-b") || !strcmp(s, "--batch")) { a->n_batch = atoi(NEXT()); a->batch_set = 1; }
        else if (!strcmp(s, "--temp")) { a->sp.temp = (float)atof(NEXT()); a->sp_set |= SP_TEMP; }
        else if (!strcmp(s, "--top-k")) { a->sp.top_k = atoi(NEXT()); a->sp_set |= SP_TOP_K; }
        else if (!strcmp(s, "--top-p")) { a->sp.top_p = (float)atof(NEXT()); a->sp_set |= SP_TOP_P; }
        else if (!strcmp(s, "--min-p")) { a->sp.min_p = (float)atof(NEXT()); a->sp_set |= SP_MIN_P; }
        else if (!strcmp(s, "--repeat-penalty")) { a->sp.repeat_penalty = (float)atof(NEXT()); a->sp_set |= SP_REPEAT; }
        else if (!strcmp(s, "--presence-penalty")) { a->sp.presence_penalty = (float)atof(NEXT()); a->sp_set |= SP_PRESENCE; }
        else if (!strcmp(s, "--repeat-last-n")) a->sp.repeat_last_n = atoi(NEXT());
        else if (!strcmp(s, "--seed")) a->sp.seed = (uint64_t)strtoull(NEXT(), NULL, 10);
        else if (!strcmp(s, "--reasoning")) {
            const char *v = NEXT();
            a->reasoning = v;
            if (!think_parse(v, &a->think_budget)) {
                fprintf(stderr, "--reasoning: use high, medium, low, off or a number of tokens (got %s)\n", v);
                return 0;
            }
        }
        else if (!strcmp(s, "--hide-think")) a->show_think = 0;
        else if (!strcmp(s, "--keep-think")) a->keep_think = 1;
        else if (!strcmp(s, "--prefetch")) a->prefetch = 1;
        else if (!strcmp(s, "--no-prefetch")) a->prefetch = 0;
        else if (!strcmp(s, "--gpu")) {
            const char *v = NEXT();
            if (!gpu_parse(v, &a->gpu_use)) {
                fprintf(stderr, "--gpu: use auto, off, vulkan, d3d12, opencl, opencl+vulkan or opencl+d3d12 (got %s)\n", v);
                return 0;
            }
            a->gpu_auto = !strcmp(v, "auto");
        }
        else if (!strcmp(s, "--cpu")) { a->gpu_auto = 0; a->gpu_use = 0; }
        else if (!strcmp(s, "--no-gpu-dense")) a->gpu_dense = 0;
        else if (!strcmp(s, "--gpu-device")) a->gpu_device = atoi(NEXT());
        else if (!strcmp(s, "--gpu-mem")) a->gpu_mem = atoi(NEXT());
        else if (!strcmp(s, "--list-gpus")) {
            printf("OpenCL (--gpu opencl --gpu-device N):\n");
            gpu_list_devices();
            printf("Direct3D 12 (--gpu d3d12 --gpu-device N):\n");
            dx_list_devices();
            printf("Vulkan (--gpu vulkan --gpu-device N):\n");
            vk_list_devices();
            exit(0);
        }
        /* the options before --gpu, with their meaning then: OpenCL by default, --no-gpu turned it
         * off, --d3d12 / --vulkan added a backend */
        else if (!strcmp(s, "--no-gpu")) { gpu_legacy(a); a->gpu_use &= ~USE_CL; }
        else if (!strcmp(s, "--d3d12")) { gpu_legacy(a); a->gpu_use |= USE_DX; }
        else if (!strcmp(s, "--vulkan")) { gpu_legacy(a); a->gpu_use |= USE_VK; }
        else if (!strcmp(s, "--vulkan-device")) { gpu_legacy(a); a->gpu_use |= USE_VK; a->vk_device = atoi(NEXT()); }
        else if (!strcmp(s, "--mlock")) a->mlock = 1;
        else if (!strcmp(s, "--stream-experts")) a->stream_mb = atoi(NEXT());
        else if (!strcmp(s, "--kernels")) a->kernels = NEXT();
        else if (!strcmp(s, "--tokenize")) a->tokenize = NEXT();
        else if (!strcmp(s, "--ids")) a->ids = 1;
        else if (!strcmp(s, "--ppl")) a->ppl = NEXT();
        else if (!strcmp(s, "--decide")) a->decide = NEXT();
        else if (!strcmp(s, "--embed")) a->embed = NEXT();
        else if (!strcmp(s, "--set-size")) a->set_size = atoi(NEXT());
        else if (!strcmp(s, "--stats")) a->stats = 1;
        else if (!strcmp(s, "-v") || !strcmp(s, "--verbose")) a->verbose = 1;
        else if (!strcmp(s, "--server")) a->server = 1;
        else if (!strcmp(s, "--open")) a->open_browser = 1;
        else if (!strcmp(s, "--workspace")) { a->workspace = NEXT(); a->workspace_set = 1; }
        else if (!strcmp(s, "--agent")) a->agent = 1;
        else if (!strcmp(s, "--auto")) { a->agent = 1; a->agent_auto = 1; }
        else if (!strcmp(s, "--yolo")) a->yolo = 1;
        else if (!strcmp(s, "--max-steps")) a->max_steps = atoi(NEXT());
        else if (!strcmp(s, "--show-think")) a->agent_think = 1;
        else if (!strcmp(s, "--shell")) a->shell = 1;
        else if (!strcmp(s, "--mcp")) a->mcp = NEXT();
        else if (!strcmp(s, "--read-only")) a->read_only = 1;
        else if (!strcmp(s, "--no-web")) a->web = 0;
        else if (!strcmp(s, "--no-tools")) a->tools = 0;
        else if (!strcmp(s, "--tools-list")) a->tools_list = 1;
        else if (!strcmp(s, "--tool")) {
            a->tool_name = NEXT();
            if (i + 1 < argc && argv[i + 1][0] != '-') a->tool_args = argv[++i];
        }
        else if (!strcmp(s, "--host")) a->host = NEXT();
        else if (!strcmp(s, "--port")) a->port = atoi(NEXT());
        else if (!strcmp(s, "--alias")) a->alias = NEXT();
        else if (!strcmp(s, "--api-key")) a->api_key = NEXT();
        else if (!strcmp(s, "--cache-dir")) a->cache_dir = NEXT();
        else if (!strcmp(s, "--cache-mb")) a->cache_mb = atoi(NEXT());
        else if (!strcmp(s, "--no-cache")) a->cache_mb = 0;
        else if (!strcmp(s, "--ui")) a->ui_path = NEXT();
        else if (!strcmp(s, "--bench")) {
            a->bench = 1;
            if (i + 1 < argc && isdigit((unsigned char)argv[i + 1][0])) {
                const char *v = argv[++i];
                a->bench_pp = atoi(v);
                const char *cm = strchr(v, ',');
                if (cm) a->bench_tg = atoi(cm + 1);
            }
        }
        else if (!strcmp(s, "-h") || !strcmp(s, "--help")) { usage(); exit(0); }
        else { fprintf(stderr, "unknown option %s (see --help)\n", s); return 0; }
#undef NEXT
    }
    if (a->n_ctx < 64) a->n_ctx = 64;
    if (a->n_batch < 1) a->n_batch = 1;
    if (a->n_batch > 512) a->n_batch = 512;
    if (a->n_predict < 0) a->n_predict = a->server ? 0 : 4096;
    if ((a->server || a->agent) && !a->ctx_set) a->n_ctx = 16384; /* room for tool results in agent mode */
    if (a->bench && !a->ctx_set && bench_need(a) > a->n_ctx) a->n_ctx = bench_need(a); /* room for a long --bench prompt */
    if (a->agent) {
        a->server = 0;
        a->shell = 1;
        if (!a->workspace_set) a->workspace = "."; /* the agent works in the folder it is started from */
        if (a->max_steps <= 0) a->max_steps = 40;
    }
    if (a->audio && !a->prompt && !a->interactive) a->prompt = ""; /* the audio alone is the message */
    if (!a->prompt && !a->bench && !a->tokenize && !a->ppl && !a->server && !a->tools_list && !a->tool_name && !a->tts &&
        !a->decide)
        a->interactive = 1;
    return 1;
}

/* ------------------------------------------------------------------ generation */

typedef struct {
    Model *m;
    Context *ctx;
    Tokenizer *tk;
    Sampler smp;
    Args *a;
    int tok_im_end, tok_eot, tok_think_end, tok_think_start;
    int ik, tok_ik_think, tok_ik_text;  /* Inkling 2: its reasoning and text blocks */
    float *audio_emb;           /* [n_audio][dim] embeddings of --image and --audio, fed for their placeholders */
    int n_audio, tok_audio, audio_pending;
    int n_ph, ph_used, ph_off, ph_tok[9], ph_n[9];   /* the placeholders in prompt order: token, embeddings */
    Str markup;                 /* their markup, at the head of the first message */
    double t_prompt, t_gen;
    int n_prompt, n_gen;
} Engine;

static int feed(Engine *e, const int *ids, int n) {
    double t0 = time_sec();
    if (!ctx_forward(e->ctx, ids, n)) return 0;
    e->t_prompt += time_sec() - t0;
    e->n_prompt += n;
    for (int i = 0; i < n; i++)
        if (ids[i] >= 0) sampler_accept(&e->smp, ids[i]);
    return 1;
}

static int feed_text_ex(Engine *e, const char *text, int add_bos) {
    int n;
    int *ids = encode(e->tk, text, &n);
    if (add_bos && (n == 0 || ids[0] != tok_bos(e->tk))) {
        int *x = (int *)malloc(sizeof(int) * (size_t)(n + 1));
        if (!x) { free(ids); fprintf(stderr, "error: out of memory\n"); return 0; }
        x[0] = tok_bos(e->tk);
        memcpy(x + 1, ids, sizeof(int) * (size_t)n);
        free(ids);
        ids = x;
        n++;
    }
    /* each placeholder stands for its embeddings: token ids -1, -2... (ctx_set_embeds), in order */
    for (int i = 0; i < n && e->ph_used < e->n_ph; i++) {
        if (ids[i] != e->ph_tok[e->ph_used]) continue;
        const int cnt = e->ph_n[e->ph_used];
        int *x = (int *)malloc(sizeof(int) * (size_t)(n - 1 + cnt));
        if (!x) { free(ids); fprintf(stderr, "error: out of memory\n"); return 0; }
        memcpy(x, ids, sizeof(int) * (size_t)i);
        for (int k = 0; k < cnt; k++) x[i + k] = -1 - (e->ph_off + k);
        memcpy(x + i + cnt, ids + i + 1, sizeof(int) * (size_t)(n - i - 1));
        free(ids);
        ids = x;
        n += cnt - 1;
        i += cnt - 1;
        e->ph_off += cnt;
        e->ph_used++;
    }
    int ok = feed(e, ids, n);
    free(ids);
    return ok;
}

static int feed_text(Engine *e, const char *text) { return feed_text_ex(e, text, 0); }

/* Generate until end-of-turn. `in_think`: generation starts inside a <think> block.
 * Returns the generated text (caller frees); *last receives the stop token (or -1). */
static char *generate(Engine *e, int in_think, int *last) {
    Str out = { 0 };
    Utf8Out uo = { { 0 }, 0 };
    float *logits = ctx_forward(e->ctx, NULL, 0);
    int thinking = in_think;
    if (thinking && e->a->show_think) color("\x1b[90m");
    if (thinking && !e->a->show_think) { color("\x1b[90m"); out_str("[thinking..."); color("\x1b[0m"); }
    *last = -1;
    double t0 = time_sec();
    int n = 0, skip_ws = !in_think, n_think = 0; /* reasoning off: drop the newline after <think></think> */
    int *forced = NULL, nforced = 0, fi = 0; /* the reasoning close, once the budget is spent */
    sampler_output(&e->smp);
    for (; n < e->a->n_predict; n++) {
        int tok = fi < nforced ? forced[fi++] : sampler_sample(&e->smp, logits);
        if (tok == e->tok_im_end || tok == e->tok_eot || tok == tok_eos(e->tk)) { *last = tok; break; }
        int pl;
        const char *piece = tok_piece(e->tk, tok, &pl);
        str_add(&out, piece, pl);
        if (e->a->ids) printf("[%d]", tok);
        if (e->ik && tok_is_control(e->tk, tok)) {
            /* Inkling: a reasoning block, then the text block of the answer */
            if (tok == e->tok_ik_think && !thinking) {
                thinking = 1;
                color("\x1b[90m");
                if (!e->a->show_think) { out_str("[thinking..."); color("\x1b[0m"); }
            } else if (tok == e->tok_ik_text && thinking) {
                thinking = 0;
                skip_ws = 1;
                if (e->a->show_think) { color("\x1b[0m"); out_str("\n\n"); }
                else { color("\x1b[90m"); out_str(" done]\n\n"); color("\x1b[0m"); }
            }
        } else if (tok == e->tok_think_start && n == 0 && !thinking) {
            /* the model opens its reasoning itself (after audio or a plain prompt): as if prefilled */
            thinking = 1;
            color("[90m");
            if (!e->a->show_think) { out_str("[thinking..."); color("[0m"); }
        } else if (tok == e->tok_think_end && thinking) {
            thinking = 0;
            skip_ws = 1;
            if (e->a->show_think) { out_bytes(&uo, piece, pl); color("\x1b[0m"); out_str("\n\n"); }
            else { color("\x1b[90m"); out_str(" done]\n\n"); color("\x1b[0m"); }
        } else if (tok == e->tok_think_end) {
            /* the model reasoned inside the answer and closed it: the answer starts again below
             * (chat_turn keeps only what follows </think>, like the template) */
            out_str("\n\n");
            skip_ws = 1;
        } else if (!thinking || e->a->show_think) {
            if (skip_ws) {
                /* the answer usually starts with blank lines after </think>: drop them */
                while (pl > 0 && (*piece == '\n' || *piece == ' ' || *piece == '\r')) { piece++; pl--; }
                if (pl > 0) skip_ws = 0;
            }
            out_bytes(&uo, piece, pl);
        }
        sampler_accept(&e->smp, tok);
        if (ctx_pos(e->ctx) + 1 >= ctx_n_ctx(e->ctx)) {
            fprintf(stderr, "\n[context full: %d tokens]\n", ctx_n_ctx(e->ctx));
            break;
        }
        logits = ctx_forward(e->ctx, &tok, 1);
        if (!logits) break;
        if (!e->ik && thinking && !forced && e->a->think_budget > 0 && ++n_think >= e->a->think_budget)
            forced = encode(e->tk, think_close(), &nforced);
    }
    free(forced);
    if (thinking) color("\x1b[0m");
    e->t_gen += time_sec() - t0;
    e->n_gen += n;
    if (!out.s) str_add(&out, "", 0);
    return out.s;
}

static void print_expert_coverage(const Model *m, const Stats *st);

static void print_stats(Engine *e, double t_prompt, int n_prompt, double t_gen, int n_gen) {
    color("\x1b[90m");
    printf("\n[prompt: %d tok in %.2f s = %.1f tok/s | generation: %d tok in %.2f s = %.2f tok/s | context %d/%d]\n",
           n_prompt, t_prompt, n_prompt / (t_prompt > 0 ? t_prompt : 1e-9), n_gen, t_gen,
           n_gen / (t_gen > 0 ? t_gen : 1e-9), ctx_pos(e->ctx), ctx_n_ctx(e->ctx));
    const Stats *xs = ctx_stats(e->ctx);
    if (e->m->xc && xs->xc_hits + xs->xc_misses)
        printf("[experts: %.1f%% already in memory | %.0f MB read from the file in %.2f s = %.0f MB/s]\n",
               100.0 * xs->xc_hits / (xs->xc_hits + xs->xc_misses), xs->xc_bytes / 1048576.0, xs->t_xc_read,
               xs->xc_bytes / 1048576.0 / (xs->t_xc_read > 0 ? xs->t_xc_read : 1e-9));
    if (e->a->stats) {
        Stats *st = ctx_stats(e->ctx);
        print_expert_coverage(e->m, st);
        printf("[matmul %.2f s | attention %.2f s | routing %.2f s | experts on GPU %llu, GPU wait %.2f s]\n", st->t_matmul,
               st->t_attn, st->t_moe_route, (unsigned long long)st->gpu_experts, st->t_gpu_wait);
    }
    color("\x1b[0m");
    fflush(stdout);
}

static void print_profile(const Stats *st, int ntok, const char *title) {
    static const char *cn[N_CAT] = { "attn proj", "conv proj", "dense ffn", "router", "experts g/u", "experts down", "logits" };
    if (ntok < 1) ntok = 1;
    printf("profile %s (per token):\n", title);
    for (int k = 0; k < N_CAT; k++)
        printf("  %-13s %7.2f ms  %6.1f MB  %5.1f GB/s  %5.1f calls\n", cn[k], 1e3 * st->t_cat[k] / ntok,
               st->bytes_cat[k] / ntok / 1048576.0, st->bytes_cat[k] / (st->t_cat[k] + 1e-12) / 1e9,
               (double)st->calls_cat[k] / ntok);
    printf("  %-13s %7.2f ms\n  %-13s %7.2f ms\n  %-13s %7.2f ms\n", "attention", 1e3 * st->t_attn / ntok, "routing",
           1e3 * st->t_moe_route / ntok, "resto", 1e3 * (st->t_forward - st->t_matmul - st->t_attn - st->t_moe_route) / ntok);
    if (st->pred_total)
        printf("  next-layer expert prediction: %.1f%% correct\n", 100.0 * st->pred_hits / st->pred_total);
    if (st->gpu_experts)
        printf("  experts computed on GPU: %.1f per token | GPU wait %.2f ms/token\n", (double)st->gpu_experts / ntok,
               1e3 * st->t_gpu_wait / ntok);
}

static void print_expert_coverage(const Model *m, const Stats *st) {
    /* expert usage skew: share of activations covered by the hottest experts of each layer */
    int fr[] = { 8, 16, 24, 32 };
    if (m->n_expert > 64) return;   /* the hits are counted for the first 64 experts only */
    for (int fi = 0; fi < 4; fi++) {
        double cov = 0, tot = 0;
        for (int l = 0; l < m->n_layer && l < 64; l++) {
            if (!m->layers[l].is_moe) continue;
            uint64_t h[64];
            memcpy(h, st->expert_hits + l * 64, sizeof(h));
            for (int i = 0; i < m->n_expert; i++)
                for (int j = i + 1; j < m->n_expert; j++)
                    if (h[j] > h[i]) { uint64_t t = h[i]; h[i] = h[j]; h[j] = t; }
            for (int i = 0; i < m->n_expert; i++) { tot += h[i]; if (i < fr[fi]) cov += h[i]; }
        }
        printf("  top %2d/%d experts per layer cover %.1f%% of the activations\n", fr[fi], m->n_expert, 100 * cov / (tot + 1e-9));
    }
}

static char *trim_dup(const char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    size_t n = strlen(s);
    while (n > 0 && isspace((unsigned char)s[n - 1])) n--;
    char *r = (char *)malloc(n + 1);
    memcpy(r, s, n);
    r[n] = 0;
    return r;
}

/* One chat turn of Inkling 2: its blocks, no generation prompt (the model opens its blocks), the
 * reasoning setting as the thinking effort level. The answer stays in the context as written
 * (the template keeps the reasoning it is given back), closed by <|content_model_end_sampling|>. */
static int chat_turn_inkling(Engine *e, const char *user, int first) {
    const int lost0 = ctx_lost(e->ctx);
    Str p = { 0 };
    if (first && e->a->system && *e->a->system) {
        str_add(&p, "<|message_system|><|content_text|>", -1);
        str_add(&p, e->a->system, -1);
        str_add(&p, "<|end_message|>", -1);
    }
    if (first) {
        str_add(&p, "<|message_system|><|content_text|>Thinking effort level: ", -1);
        str_add(&p, ik_effort(e->a->think_budget), -1);
        str_add(&p, "<|end_message|>", -1);
    }
    str_add(&p, "<|message_user|><|content_text|>", -1);
    str_add(&p, user, -1);
    str_add(&p, "<|end_message|>", -1);
    double tp0 = e->t_prompt, tg0 = e->t_gen;
    int np0 = e->n_prompt, ng0 = e->n_gen;
    const int ok0 = feed_text(e, p.s);
    free(p.s);
    if (!ok0) return 0;
    int last;
    char *gen = generate(e, 0, &last);
    free(gen);
    if (ctx_lost(e->ctx) != lost0) return 0;
    print_stats(e, e->t_prompt - tp0, e->n_prompt - np0, e->t_gen - tg0, e->n_gen - ng0);
    const int eos = tok_eos(e->tk);
    return feed(e, &eos, 1);
}

/* One chat turn. Returns 0 if the context overflowed or was lost with a failing GPU (ctx_lost). */
static int chat_turn(Engine *e, const char *user, int first) {
    if (e->ik) return chat_turn_inkling(e, user, first);
    const int lost0 = ctx_lost(e->ctx);
    Str p = { 0 };
    const int fam = chat_family(e->m);
    if (first) {
        if (fam == CHAT_MINICPM) {   /* its template opens with the BOS token */
            const int bos = tok_bos(e->tk);
            if (!feed(e, &bos, 1)) return 0;
        } else if (!CHAT_IS_QWEN(fam)) str_add(&p, "<|startoftext|>", -1);   /* Qwen's template has no BOS */
        if (fam == CHAT_QWEN4) {   /* Qwen4's template opens with the reasoning effort */
            str_add(&p, "<|im_start|>system\nReasoning effort is set to ", -1);
            str_add(&p, e->a->think_budget == THINK_OFF ? "off" : "high", -1);
            str_add(&p, ".<|im_end|>\n", -1);
        }
        if (e->a->system && *e->a->system) {
            str_add(&p, "<|im_start|>system\n", -1);
            str_add(&p, e->a->system, -1);
            str_add(&p, "<|im_end|>\n", -1);
        }
    }
    str_add(&p, "<|im_start|>user\n", -1);
    const int heard = e->audio_pending;   /* --image and --audio go into the first message */
    if (heard) str_add(&p, e->markup.s, -1);
    e->audio_pending = 0;
    str_add(&p, user, -1);
    str_add(&p, "<|im_end|>\n", -1);
    double tp0 = e->t_prompt, tg0 = e->t_gen;
    int np0 = e->n_prompt, ng0 = e->n_gen;
    if (!feed_text(e, p.s)) { free(p.s); return 0; }
    free(p.s);
    CtxSnapshot snap;
    ctx_snapshot(e->ctx, &snap);
    /* after audio, or with the reasoning off for a template without reasoning blocks, the
     * generation prompt of LFM3-Audio's template: no reasoning block */
    const int omni = template_omni(e->m);
    const int selfthink = template_selfthink(e->m);
    const int think = e->a->think_budget != THINK_OFF && !heard && !omni && !selfthink;
    const int plain = heard || omni || selfthink || (!think && !template_reasons(e->m));
    if (!feed_text(e, plain ? plain_prompt(omni)
                            : think ? think_on_prompt(fam) : think_off_prompt(fam))) {
        ctx_snapshot_free(&snap);
        return 0;
    }
    int last;
    char *gen = generate(e, think, &last);
    if (ctx_lost(e->ctx) != lost0) {   /* the answer stopped where the GPU failed */
        ctx_snapshot_free(&snap);
        free(gen);
        return 0;
    }
    double tp = e->t_prompt - tp0;
    int npr = e->n_prompt - np0;
    print_stats(e, tp, npr, e->t_gen - tg0, e->n_gen - ng0);
    int ok = 1;
    if (e->a->keep_think || fam == CHAT_MINICPM) {   /* MiniCPM5's template keeps the reasoning of past turns */
        /* KV already holds the turn verbatim: just close it */
        int close[2] = { e->tok_im_end, -1 };
        int nl;
        int *ids = encode(e->tk, "\n", &nl);
        close[1] = ids[0];
        free(ids);
        ok = feed(e, close, 2);
    } else {
        /* template default: past turns keep only the final answer, content.split("</think>")[-1] */
        const char *c = NULL;
        for (const char *p = gen; (p = strstr(p, "</think>")) != NULL; p += 8) c = p;
        char *content = trim_dup(c ? c + 8 : gen);
        ctx_restore(e->ctx, &snap);
        Str a = { 0 };
        str_add(&a, "<|im_start|>assistant\n", -1);
        if (!strcmp(e->m->arch, "lfm3") && template_reasons(e->m)) str_add(&a, "<think></think>", -1); /* its template marks the dropped thinking */
        str_add(&a, content, -1);
        str_add(&a, "<|im_end|>\n", -1);
        double t0 = e->t_prompt;
        int n0 = e->n_prompt;
        ok = feed_text(e, a.s);
        e->t_prompt = t0; /* bookkeeping only, not user-visible prompt time */
        e->n_prompt = n0;
        free(a.s);
        free(content);
    }
    ctx_snapshot_free(&snap);
    free(gen);
    return ok;
}

/* ------------------------------------------------------------------ speech output */

/* With Direct3D 12 the depth decoder goes to the GPU (PITHOS_SPEECH_DX=1), and the codec then gets
 * threads of its own (PITHOS_SPEECH_CODEC_THREADS, default 2; 0: none), to decode one frame while
 * the next is made. */
static void speech_gpu(Speech *sp, Dx *dx, int device) {
    char info[400];
    if (!dx || !speech_use_dx(sp, device, info, sizeof(info))) return;
    const char *env = getenv("PITHOS_SPEECH_CODEC_THREADS");
    const int n = env ? atoi(env) : 2;
    if (n > 0 && speech_codec_threads(sp, n)) {
        const size_t l = strlen(info);
        snprintf(info + l, sizeof(info) - l, ", the codec on %d threads of its own beside it", n);
    }
    fprintf(stderr, "speech output: %s\n", info);
}

/* one step of the model on the frame's row, h its hidden state (NULL: context full); a thread
 * function, so that it can run beside the codec */
typedef struct { Context *ctx; const float *h; const int *id; } TokenStep;

static void token_step(void *u) {
    TokenStep *st = (TokenStep *)u;
    st->h = ctx_forward(st->ctx, st->id, 1) ? ctx_hidden(st->ctx) : NULL;
}

/* --tts: the model's TTS prompt, then one frame of codes per step from the hidden state (the
 * frame's embedding is the next input) until the end-of-audio code; the codec turns each frame
 * into 80 ms of audio. */
static int tts_run(Engine *e, Speech *sp, const Args *a) {
    const char *voice = a->tts_voice ? a->tts_voice : "female";
    if (strcmp(voice, "female") && strcmp(voice, "male")) { fprintf(stderr, "error: --tts-voice is female or male\n"); return 1; }
    char *prompt = speech_prompt(a->tts, a->tts_lang, voice, template_omni(e->m));
    const double t0 = time_sec();
    ctx_need_hidden(e->ctx, 1);
    const int ok = feed_text(e, prompt);
    free(prompt);
    if (!ok) { fprintf(stderr, "error: the text is too long for the context\n"); return 1; }
    const double tp = time_sec() - t0;
    SpeechParams sp_par = speech_params(sp);
    if (a->tts_temp_set) sp_par.temp = a->tts_temp;
    uint64_t rng = a->sp.seed ? a->sp.seed * 0x9E3779B97F4A7C15ull | 1 : 0x2545F4914F6CDD1Dull;
    const int max_frames = ctx_n_ctx(e->ctx) - ctx_pos(e->ctx) - 1;
    float *pcm = (float *)malloc(sizeof(float) * ((size_t)(max_frames > 0 ? max_frames : 1) * SPEECH_FRAME + SPEECH_FRAME));
    float *row = (float *)malloc(sizeof(float) * (size_t)e->m->dim);
    ctx_set_embeds(e->ctx, row, 1);
    const float *h = ctx_hidden(e->ctx);
    int n = 0, frames = 0, ended = 0;
    const int id = -1;   /* the frame's row */
    const double tg = time_sec();
    double t_lm = 0, t_depth = 0, t_codec = 0;   /* PITHOS_SPEECH_PROFILE */
    /* as in the server (handle_speech): the codec on its own threads, or beside the model's step */
    const char *ov = getenv("PITHOS_SPEECH_OVERLAP");
    const int pipe = speech_decode_overlaps(sp);
    const int overlap = !pipe && ctx_token_on_gpu(e->ctx) && !(ov && ov[0] == '0');
    int pending = 0;
    while (h && frames < max_frames) {
        int codes[SPEECH_CODEBOOKS];
        double t1 = time_sec();
        if (speech_frame(sp, h, &sp_par, &rng, codes)) { ended = 1; break; }
        double t2 = time_sec();
        speech_embed(sp, codes, row);
        TokenStep st = { e->ctx, NULL, &id };
        PithosThread *th = overlap ? thread_create(token_step, &st) : NULL;
        if (pipe) {
            if (pending) n += speech_decode_wait(sp);
            speech_decode_async(sp, codes, pcm + n);
            pending = 1;
        } else n += speech_decode(sp, codes, pcm + n);
        double t3 = time_sec();
        frames++;
        if (frames % 25 == 0) fprintf(stderr, "\r[speech: %.1f s]", n / (double)SPEECH_RATE);
        if (th) thread_join(th);
        else token_step(&st);
        h = st.h;
        t_depth += t2 - t1;
        t_codec += t3 - t2;
        t_lm += time_sec() - t3;
    }
    if (pending) n += speech_decode_wait(sp);
    if (getenv("PITHOS_SPEECH_PROFILE") && frames)
        fprintf(stderr, "\nper frame: language model %.1f ms%s, depth decoder %.1f ms, codec %.1f ms%s\n", 1e3 * t_lm / frames,
                overlap ? " (beyond the codec)" : "", 1e3 * t_depth / frames, 1e3 * t_codec / frames,
                pipe ? " (waited for, on its own threads)" : "");
    n += speech_flush(sp, pcm + n);
    ctx_set_embeds(e->ctx, NULL, 0);
    const double dt = time_sec() - tg;
    const char *out = a->out ? a->out : "speech.wav";
    const int wrote = speech_write_wav(out, pcm, n, SPEECH_RATE);
    free(pcm);
    free(row);
    if (frames >= 25) fprintf(stderr, "\r");
    if (!wrote) { fprintf(stderr, "error: cannot write %s\n", out); return 1; }
    fprintf(stderr, "speech: %.2f s of audio (%d frames%s) in %.2f s = %.2fx real time | prompt %.2f s | %s\n",
            n / (double)SPEECH_RATE, frames, ended ? "" : ", no end of audio", dt, n / (double)SPEECH_RATE / (dt > 0 ? dt : 1e-9),
            tp, out);
    return 0;
}

/* ------------------------------------------------------------------ tools without the model */

static ToolsConfig tools_config(const Args *a) {
    ToolsConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.workspace = a->workspace;
    tc.web = a->web;
    tc.allow_write = !a->read_only;
    tc.shell = a->shell;
    tc.mcp_config = a->mcp;
    if (!tc.mcp_config) {
        FILE *f = file_open("mcp.json", "rb");
        if (f) { fclose(f); tc.mcp_config = "mcp.json"; }
    }
    return tc;
}

/* --tools-list / --tool: check the tools and an mcp.json without loading the model. */
static int tools_cli(const Args *a) {
    ToolsConfig tc = tools_config(a);
    Tools *t = tools_create(&tc);
    /* wait for the MCP servers to finish starting */
    for (int i = 0; i < 1200; i++) {
        Buf b = { 0 };
        tools_list_json(t, &b);
        int starting = strstr(b.s, "\"status\":\"starting\"") != NULL;
        buf_free(&b);
        if (!starting) break;
        PithosLock *pause = lock_create();
        lock_acquire(pause);
        lock_wait_ms(pause, 100);
        lock_release(pause);
        lock_destroy(pause);
    }
    int rc = 0;
    if (a->tools_list) {
        Buf b = { 0 };
        tools_list_json(t, &b);
        Json *j = json_parse(b.s, b.n, NULL, 0);
        for (const Json *x = json_get(j, "tools") ? json_get(j, "tools")->child : NULL; x; x = x->next) {
            const Json *fn = json_get(x, "function");
            printf("%-34s %-14s %s\n", json_str(json_get(fn, "name"), "?"), json_str(json_get(x, "source"), ""),
                   json_bool(json_get(x, "confirm"), 0) ? "(asks first)" : "");
        }
        for (const Json *x = json_get(j, "servers") ? json_get(j, "servers")->child : NULL; x; x = x->next)
            printf("MCP %-20s %s %s\n", json_str(json_get(x, "name"), "?"), json_str(json_get(x, "status"), ""),
                   json_str(json_get(x, "error"), ""));
        json_free(j);
        buf_free(&b);
    } else {
        char err[160];
        const char *src = a->tool_args ? a->tool_args : "{}";
        Json *args = json_parse(src, (int)strlen(src), err, sizeof(err));
        if (!args) { fprintf(stderr, "invalid JSON arguments: %s\n", err); rc = 2; }
        else {
            Buf out = { 0 };
            int ok = tools_call(t, a->tool_name, args, &out);
            printf("%s\n", out.s ? out.s : "");
            rc = ok ? 0 : 1;
            buf_free(&out);
            json_free(args);
        }
    }
    tools_free(t);
    return rc;
}

/* ------------------------------------------------------------------ main */

static int real_main(int argc, char **argv) {
    int status = 0;   /* 1: the run failed (the GPU, or a context too small) */
    Args a;
    if (!parse_args(argc, argv, &a)) return 1;
    console_init();
    if (a.agent) { /* the banner first: something to look at while the model loads */
        AgentConfig bc;
        memset(&bc, 0, sizeof(bc));
        bc.color = g_color;
        bc.version = VERSION;
        bc.autonomous = a.agent_auto;
        bc.yolo = a.yolo;
        agent_banner(&bc);
    }

    SysInfo si;
    sys_info(&si);
    const char *kn = quant_init(a.kernels);
    if (!a.threads) a.threads = si.n_physical;
    if (a.tools_list || a.tool_name) return tools_cli(&a);
    if (!a.model) a.model = default_model_path(a.embed != NULL);
    if (!a.model) return 1; /* default_model_path said why */

    fprintf(stderr, "Pithos %s | CPU: %s | %d core / %d thread | RAM %.1f GB (%.1f GB free)\n", VERSION,
            si.brand[0] ? si.brand : "?", si.n_physical, si.n_logical, si.total_ram / 1073741824.0,
            si.avail_ram / 1073741824.0);
    fprintf(stderr, "kernel: %s%s%s | thread: %d\n", kn, si.has_avx512f ? " (AVX-512 present)" : "",
            si.has_avxvnni ? " (AVX-VNNI present)" : "", a.threads);

    double t0 = time_sec();
    char err[256];
    Model m;
    map_set_sparse(a.stream_mb > 0);   /* the fixed weights are read now, the experts when a token needs them */
    const int loaded = model_load(&m, a.model, err, sizeof(err));
    map_set_sparse(0);
    if (!loaded) { fprintf(stderr, "error: %s\n", err); return 1; }
    if (a.stream_mb > 0 && !model_stream_experts(&m, (size_t)a.stream_mb << 20)) {
        /* no routed experts (the Xbox app falls back to the uploaded model with the drive model's
         * options): the option does not apply, and the file is mapped again as usual */
        fprintf(stderr, "note: --stream-experts ignored: this model has no routed experts\n");
        model_free(&m);
        a.stream_mb = 0;
        if (!model_load(&m, a.model, err, sizeof(err))) { fprintf(stderr, "error: %s\n", err); return 1; }
    }
    if (CHAT_IS_QWEN(chat_family(&m))) {
        /* Qwen3.6's and Qwen4's model cards, thinking mode: near-greedy sampling makes it repeat itself while it
         * reasons. The options given on the command line win. */
        if (!(a.sp_set & SP_TEMP)) a.sp.temp = 1.0f;
        if (!(a.sp_set & SP_TOP_K)) a.sp.top_k = 20;
        if (!(a.sp_set & SP_TOP_P)) a.sp.top_p = 0.95f;
        if (!(a.sp_set & SP_MIN_P)) a.sp.min_p = 0.0f;
        if (!(a.sp_set & SP_REPEAT)) a.sp.repeat_penalty = 1.0f;
        if (!(a.sp_set & SP_PRESENCE)) a.sp.presence_penalty = 1.5f;
    }
    if (chat_family(&m) == CHAT_MINICPM) {
        /* MiniCPM5's model card, thinking mode */
        if (!(a.sp_set & SP_TEMP)) a.sp.temp = 1.0f;
        if (!(a.sp_set & SP_TOP_K)) a.sp.top_k = 0;
        if (!(a.sp_set & SP_TOP_P)) a.sp.top_p = 0.95f;
        if (!(a.sp_set & SP_MIN_P)) a.sp.min_p = 0.0f;
        if (!(a.sp_set & SP_REPEAT)) a.sp.repeat_penalty = 1.0f;
    }
    if (chat_family(&m) == CHAT_INKLING) {
        /* Inkling 2's model card: temperature 1.0 and no truncation */
        if (!(a.sp_set & SP_TEMP)) a.sp.temp = 1.0f;
        if (!(a.sp_set & SP_TOP_K)) a.sp.top_k = 0;
        if (!(a.sp_set & SP_TOP_P)) a.sp.top_p = 1.0f;
        if (!(a.sp_set & SP_MIN_P)) a.sp.min_p = 0.0f;
        if (!(a.sp_set & SP_REPEAT)) a.sp.repeat_penalty = 1.0f;
    }
    Tokenizer *tk = tok_load(&m.gguf, err, sizeof(err));
    if (!tk) { fprintf(stderr, "error: %s\n", err); return 1; }
    char moe[64] = "", swa[48] = "", rec[32];
    int n_swa = 0;
    for (int l = 0; l < m.n_layer; l++) n_swa += m.layers[l].is_swa;
    if (m.n_expert) snprintf(moe, sizeof(moe), " | %d experts top-%d%s", m.n_expert, m.n_expert_used, m.ff_shexp ? " + shared" : "");
    if (n_swa) snprintf(swa, sizeof(swa), ", %d of them sliding-window %d", n_swa, m.swa_window);
    if (m.n_delta) snprintf(rec, sizeof(rec), "%d DeltaNet", m.n_delta);
    else snprintf(rec, sizeof(rec), "%d conv", m.n_conv);
    if (m.ik)   /* every layer attends; the loop core runs again */
        fprintf(stderr, "model: %s | %d layers (%d sliding-window %d), %d-%d run %d times: %d per token | dim %d%s | vocab %d | %.2f GB | ~%.0f MB/token | %.2f s\n",
                m.arch, m.n_layer, n_swa, m.swa_window, m.loop_start, m.loop_end - 1, m.n_pass, m.n_slot, m.dim, moe, m.n_vocab,
                m.gguf.mf.size / 1073741824.0, m.bytes_per_token / 1048576.0, time_sec() - t0);
    else
        fprintf(stderr, "model: %s | %d layers (%d attn%s, %s) | dim %d%s | vocab %d | %.2f GB | ~%.0f MB/token | %.2f s\n",
                m.arch, m.n_layer, m.n_attn, swa, rec, m.dim, moe, m.n_vocab,
                m.gguf.mf.size / 1073741824.0, m.bytes_per_token / 1048576.0, time_sec() - t0);

    if (a.tokenize) {
        int n;
        int *ids = encode(tk, a.tokenize, &n);
        for (int i = 0; i < n; i++) printf("%d%s", ids[i], i + 1 < n ? " " : "\n");
        free(ids);
        return 0;
    }

    if (a.decide && !m.decision) { fprintf(stderr, "error: --decide needs a decision model (d1)\n"); return 1; }
    if (m.decision) {
        if (!a.decide && !a.server) {
            fprintf(stderr, "error: %s is a decision model: it answers --decide request.json or the server's /v1/systemone\n",
                    a.model);
            return 1;
        }
        /* a state and its questions are read in one chunk */
        if (!a.ctx_set) a.n_ctx = a.server ? 8192 : 4096;
        a.n_batch = a.n_ctx;
    }
    if (a.embed && !m.embedding) { fprintf(stderr, "error: --embed needs an embedding model (LFM2.5-Embedding)\n"); return 1; }
    if (m.embedding) {
        if (!a.embed && !a.server) {
            fprintf(stderr, "error: %s is an embedding model: it answers --embed TEXT or the server's /v1/embeddings\n", a.model);
            return 1;
        }
        /* a text is read in one chunk, up to the model card's 512 tokens; on the CPU */
        if (!a.ctx_set) a.n_ctx = 512;
        a.n_batch = a.n_ctx;
        if (a.gpu_use) fprintf(stderr, "GPU: not used by an embedding model (it runs on the CPU)\n");
        a.gpu_auto = 0;
        a.gpu_use = 0;
        a.gpu_device = -1;
    }
    if (a.n_ctx > m.n_ctx_train) a.n_ctx = m.n_ctx_train;
    if (m.xc) {
        double exp = 0, kept = 0;
        for (uint64_t i = 0; i < m.gguf.n_tensors; i++) {
            if (gguf_is_expert(&m.gguf.tensors[i])) exp += (double)m.gguf.tensors[i].nbytes;
            if (!gguf_on_demand(&m.gguf.tensors[i])) kept += (double)m.gguf.tensors[i].nbytes;
        }
        fprintf(stderr, "experts: read from the file when needed, up to %d MB of their %.2f GB in memory (the other weights in memory: %.2f GB)\n",
                a.stream_mb, exp / 1073741824.0, kept / 1073741824.0);
    } else if (si.avail_ram && m.gguf.mf.size > si.avail_ram) {
        fprintf(stderr, "note: the model (%.1f GB) exceeds the free RAM (%.1f GB): weights will be read from disk on demand.\n",
                m.gguf.mf.size / 1073741824.0, si.avail_ram / 1073741824.0);
    }
    if (a.mlock && !m.xc) {
        int ok = lock_memory(m.gguf.mf.data, (size_t)m.gguf.mf.size);
        fprintf(stderr, "mlock: %s\n", ok ? "ok" : "failed (continuing without it)");
    }

    /* Inkling 2 and the decision models (their attention mask) run on Vulkan only: --gpu auto takes
     * a discrete NVIDIA GPU, as for dense models */
    int ik_auto = 0;
    if (m.hc && (a.gpu_auto || a.gpu_use)) {   /* Qwen4: Vulkan only, as Inkling */
        if (!a.gpu_auto && (a.gpu_use & (USE_CL | USE_DX))) fprintf(stderr, "GPU: Qwen4 runs on Vulkan only (not OpenCL / Direct3D 12)\n");
        ik_auto = a.gpu_auto && a.gpu_device < 0;
        a.gpu_auto = 0;
        a.gpu_use = USE_VK;
    }
    if ((m.ik || m.decision) && (a.gpu_auto || a.gpu_use)) {
        if (!a.gpu_auto && (a.gpu_use & (USE_CL | USE_DX)))
            fprintf(stderr, "GPU: %s runs on Vulkan only (not OpenCL / Direct3D 12)\n", m.ik ? "Inkling 2" : "a decision model");
        ik_auto = a.gpu_auto && a.gpu_device < 0;
        a.gpu_auto = 0;
        a.gpu_use = USE_VK;
    }
    /* OpenCL alone on a GPU that takes the prompt in tiles: larger batches fill them (gpu_prompt_batch) */
    {
        const int cl_only = a.gpu_auto ? m.n_expert > 0 : a.gpu_use == USE_CL;
        const int dev = a.gpu_auto ? (a.gpu_device >= 0 ? a.gpu_device : -1) : a.gpu_device;
        const int pb = !a.batch_set && cl_only ? gpu_prompt_batch(dev) : 0;
        if (pb > a.n_batch) a.n_batch = pb;
    }
    /* qwen35moe and MiniCPM5 on Vulkan: a prompt chunk's routed experts go up to the GPU layer by
     * layer, the largest chunks share that upload among the most tokens */
    if (!a.batch_set && m.n_expert > 0 && m.q_gate && !m.hc && !m.ik && (a.gpu_auto || (a.gpu_use & USE_VK))) a.n_batch = 512;
    ThreadPool *pool = pool_create(a.threads);
    Context *ctx = ctx_create(&m, pool, a.n_ctx, a.n_batch);
    if (!ctx) { fprintf(stderr, "error: not enough memory for the context\n"); return 1; }
    if (a.prefetch < 0) a.prefetch = m.n_expert && si.avail_ram && m.gguf.mf.size > si.avail_ram * 9 / 10;
    if (m.xc) a.prefetch = 0;   /* it reads ahead in the file's mapping, which --stream-experts does not have */
    ctx_set_prefetch(ctx, a.prefetch);
    if (a.prefetch) fprintf(stderr, "background expert read-ahead: on\n");
    Gpu *gpu = NULL;
    Dx *dx = NULL;
    Vulkan *vk = NULL;
    char info_cl[1024] = "", info_dx[1024] = "", info_vk[1024] = "";
    if (a.gpu_auto && a.gpu_device >= 0) { a.gpu_auto = 0; a.gpu_use = USE_CL; }   /* --gpu-device alone: OpenCL, as before */
    if (a.gpu_auto) {
        /* a dense model runs whole on a discrete NVIDIA GPU through Vulkan, the fastest path
         * measured (README); models with experts, or without such a GPU: OpenCL as before */
        if (!m.n_expert && (vk = start_vk(&m, ctx, VK_AUTO_DEVICE, info_vk, sizeof(info_vk))) != NULL) print_gpu("Vulkan", info_vk);
        else if ((gpu = start_cl(&m, ctx, &a, -1, info_cl, sizeof(info_cl))) != NULL) print_gpu("OpenCL", info_cl);
        else if (m.n_expert && (vk = start_vk(&m, ctx, VK_AUTO_DEVICE, info_vk, sizeof(info_vk))) != NULL) print_gpu("Vulkan", info_vk);
        else fprintf(stderr, "GPU: none, CPU only (Vulkan: %s; OpenCL: %s)\n", info_vk, info_cl);
    } else {
        /* --gpu-device: the device of the one backend named, or of OpenCL in a combination */
        const int use = a.gpu_use, one = use == USE_CL || use == USE_DX || use == USE_VK;
        if (use & USE_CL) {
            gpu = start_cl(&m, ctx, &a, a.gpu_device, info_cl, sizeof(info_cl));
            if (gpu) print_gpu("OpenCL", info_cl);
            else fprintf(stderr, "GPU: OpenCL not used (%s)\n", info_cl);
        }
        if (use & USE_DX) {
            dx = start_dx(&m, ctx, one ? a.gpu_device : -1, info_dx, sizeof(info_dx));
            if (dx) print_gpu("Direct3D 12", info_dx);
            else fprintf(stderr, "GPU: Direct3D 12 not used (%s)\n", info_dx);
        }
        if ((use & USE_VK) && dx) {
            fprintf(stderr, "GPU: Vulkan not used (Direct3D 12 already runs the matmuls: choose one)\n");
        } else if (use & USE_VK) {
            const int dev = a.vk_device >= 0 ? a.vk_device : ik_auto ? VK_AUTO_DEVICE : one ? a.gpu_device : -1;
            vk = start_vk(&m, ctx, dev, info_vk, sizeof(info_vk));
            if (vk) print_gpu("Vulkan", info_vk);
            else fprintf(stderr, "GPU: Vulkan not used (%s)\n", info_vk);
        }
        if (!gpu && !dx && !vk) fprintf(stderr, "%s", use ? "     running on the CPU\n" : "GPU: off, CPU only\n");
    }
    char gpu_names[64];
    snprintf(gpu_names, sizeof(gpu_names), "%s%s%s%s%s", gpu ? "OpenCL" : "", gpu && (dx || vk) ? " + " : "",
             dx ? "Direct3D 12" : "", vk ? "Vulkan" : "", gpu || dx || vk ? "" : "no");

    if (a.embed) {
        int n, cut;
        int *ids = embed_tokens(tk, &m, a.embed, ctx_n_ctx(ctx), &n, &cut);
        float *v = (float *)malloc(sizeof(float) * (size_t)m.dim);
        const double te = time_sec();
        if (!ctx_embed(ctx, ids, n, v)) { fprintf(stderr, "error: the text does not fit the context\n"); return 1; }
        const double dt = time_sec() - te;
        for (int i = 0; i < m.dim; i++) printf("%s%.7g", i ? ", " : "[", v[i]);
        printf("]\n");
        fprintf(stderr, "[embedding: %d tokens%s in %.3f s | %d dimensions]\n", n, cut ? " (the text was cut there)" : "", dt, m.dim);
        free(v);
        free(ids);
        ctx_free(ctx);
        pool_destroy(pool);
        tok_free(tk);
        model_free(&m);
        return 0;
    }

    Engine e;
    memset(&e, 0, sizeof(e));
    e.m = &m;
    e.ctx = ctx;
    e.tk = tk;
    e.a = &a;
    e.tok_im_end = tok_find(tk, "<|im_end|>");
    e.tok_eot = tok_find(tk, "<|endoftext|>");
    e.tok_think_end = tok_find(tk, "</think>");
    e.tok_think_start = tok_find(tk, "<think>");
    e.ik = chat_family(&m) == CHAT_INKLING;
    e.tok_ik_think = tok_find(tk, "<|content_thinking|>");
    e.tok_ik_text = tok_find(tk, "<|content_text|>");
    if (template_omni(&m)) a.think_budget = THINK_OFF;
    sampler_init(&e.smp, &a.sp, m.n_vocab);
    {
        int sp[4];
        sampler_ban(&e.smp, sp, tok_speech_ids(tk, sp));
        const int th[2] = { e.tok_think_start, e.tok_think_end };
        if (a.think_budget == THINK_OFF && !template_reasons(&m) && !template_selfthink(&m))
            sampler_ban(&e.smp, th, 2);   /* no reasoning of its own */
    }
    Audio *au = NULL;
    char mp[1024];
    e.tok_audio = tok_find(tk, "<|audio|>");
    /* the server hears audio when the model's projector is next to it, or given with --mmproj */
    const int srv_audio = a.server && !m.decision && e.tok_audio >= 0 && find_mmproj(a.model, a.mmproj, mp, sizeof(mp));
    Speech *srv_speech = NULL;
    if (a.audio || srv_audio) {
        if (e.tok_audio < 0) { fprintf(stderr, "error: --audio needs an audio model (LFM3-Audio): this one has no <|audio|> token\n"); return 1; }
        if (!find_mmproj(a.model, a.mmproj, mp, sizeof(mp))) {
            fprintf(stderr, "error: --audio needs the model's audio projector: no mmproj-*.gguf next to %s (see --mmproj)\n", a.model);
            return 1;
        }
        uint64_t bl = 0;
        const char *bn = gguf_get_str(&m.gguf, "general.basename", &bl);
        char base[128] = "";
        if (bn && bl < sizeof(base)) { memcpy(base, bn, bl); base[bl] = 0; }
        au = audio_load(mp, pool, m.dim, base, err, sizeof(err));
        if (!au) { fprintf(stderr, "error: %s\n", err); return 1; }
        if (srv_audio) {   /* and speaks */
            srv_speech = speech_load(mp, pool, m.dim, base, 1500, err, sizeof(err));
            if (!srv_speech) fprintf(stderr, "note: no speech output: %s\n", err);
            else speech_gpu(srv_speech, dx, a.gpu_device);
        }
    }
    if (au && !a.audio) fprintf(stderr, "audio input: on%s (%s)\n", srv_speech ? ", speech output: on" : "", mp);
    /* a decision model reads pictures with the vision projector next to it, or given with --mmproj;
     * LFM3-Omni's projector holds it with the audio encoder */
    Vision *vis = NULL;
    const int omni = template_omni(&m);
    if (a.n_image && !omni) { fprintf(stderr, "error: --image needs LFM3-Omni (d1 models read pictures through --decide)\n"); return 1; }
    if ((m.decision || (omni && (a.server || a.n_image))) && find_mmproj(a.model, a.mmproj, mp, sizeof(mp))) {
        vis = vision_load(mp, pool, m.dim, err, sizeof(err));
        if (!vis) { fprintf(stderr, "error: %s\n", err); return 1; }
        const int on_gpu = vk ? vision_set_vk(vis, vk) : 0;
        fprintf(stderr, "%s: on (%s)%s\n", omni ? "pictures and videos" : "pictures", mp, on_gpu ? ", the encoder's matrices on the GPU" : "");
        if (m.decision == 2 && !au) {   /* d1-Omni: the same projector file holds the audio encoder */
            uint64_t bl = 0;
            const char *bn = gguf_get_str(&m.gguf, "general.basename", &bl);
            char base[128] = "";
            if (bn && bl < sizeof(base)) { memcpy(base, bn, bl); base[bl] = 0; }
            au = audio_load(mp, pool, m.dim, base, err, sizeof(err));
            if (!au) { fprintf(stderr, "error: %s\n", err); return 1; }
            fprintf(stderr, "clips: on (%s)\n", mp);
        }
    }
    if (a.tts) {
        if (e.tok_audio < 0 || !find_mmproj(a.model, a.mmproj, mp, sizeof(mp))) {
            fprintf(stderr, "error: --tts needs LFM3-Audio or LFM3-Omni and its mmproj-*.gguf next to the model (see --mmproj)\n");
            return 1;
        }
        uint64_t bl = 0;
        const char *bn = gguf_get_str(&m.gguf, "general.basename", &bl);
        char base[128] = "";
        if (bn && bl < sizeof(base)) { memcpy(base, bn, bl); base[bl] = 0; }
        Speech *sp = speech_load(mp, pool, m.dim, base, a.n_ctx, err, sizeof(err));
        if (!sp) { fprintf(stderr, "error: %s\n", err); return 1; }
        speech_gpu(sp, dx, a.gpu_device);
        status = tts_run(&e, sp, &a);
        speech_free(sp);
        audio_free(au);
        sampler_free(&e.smp);
        ctx_free(ctx);
        pool_destroy(pool);
        tok_free(tk);
        model_free(&m);
        return status;
    }
    if (a.n_image && !vis) { fprintf(stderr, "error: --image needs the model's projector: no mmproj-*.gguf next to %s (see --mmproj)\n", a.model); return 1; }
    for (int i = 0; i < a.n_image; i++) {   /* the pictures, then the clip, at the head of the first message */
        const double ti = time_sec();
        Image im;
        int nt = 0;
        if (!image_read(a.image[i], &im, err, sizeof(err))) { fprintf(stderr, "error: %s: %s\n", a.image[i], err); return 1; }
        float *x = vision_embed(vis, &im, 0, &nt, err, sizeof(err));
        const int w = im.w, h = im.h;
        image_free(&im);
        if (!x) { fprintf(stderr, "error: %s: %s\n", a.image[i], err); return 1; }
        e.audio_emb = (float *)realloc(e.audio_emb, sizeof(float) * (size_t)(e.n_audio + nt) * m.dim);
        memcpy(e.audio_emb + (size_t)e.n_audio * m.dim, x, sizeof(float) * (size_t)nt * m.dim);
        free(x);
        e.n_audio += nt;
        e.ph_tok[e.n_ph] = tok_find(tk, "<|image|>");
        e.ph_n[e.n_ph++] = nt;
        str_add(&e.markup, "<|vision_start|><|image|><|vision_end|>", -1);
        fprintf(stderr, "picture: %s | %d x %d | %d tokens | encoded in %.2f s\n", a.image[i], w, h, nt, time_sec() - ti);
    }
    if (a.audio) {
        const double ta = time_sec();
        int ns = 0, nt = 0;
        float *pcm = audio_read_wav(a.audio, &ns, err, sizeof(err));
        if (!pcm) { fprintf(stderr, "error: %s\n", err); return 1; }
        float *x = audio_embed(au, pcm, ns, &nt);
        free(pcm);
        if (!nt) { fprintf(stderr, "error: %s: no audio\n", a.audio); return 1; }
        e.audio_emb = (float *)realloc(e.audio_emb, sizeof(float) * (size_t)(e.n_audio + nt) * m.dim);
        memcpy(e.audio_emb + (size_t)e.n_audio * m.dim, x, sizeof(float) * (size_t)nt * m.dim);
        free(x);
        e.n_audio += nt;
        e.ph_tok[e.n_ph] = e.tok_audio;
        e.ph_n[e.n_ph++] = nt;
        str_add(&e.markup, audio_markup(omni), -1);
        fprintf(stderr, "audio: %s | %.1f s | %d tokens | encoded in %.2f s (%s)\n", a.audio, ns / (double)AUDIO_RATE,
                nt, time_sec() - ta, mp);
    }
    if (e.n_ph) {
        ctx_set_embeds(ctx, e.audio_emb, e.n_audio);
        e.audio_pending = 1;
    }

    if (a.server || a.agent) {
        char alias[256], cache_dir[1100], info[512];
        if (a.alias) snprintf(alias, sizeof(alias), "%s", a.alias);
        else {
            const char *b = a.model + strlen(a.model);
            while (b > a.model && b[-1] != '/' && b[-1] != '\\') b--;
            snprintf(alias, sizeof(alias), "%s", b);
            char *dot = strstr(alias, ".gguf");
            if (dot) *dot = 0;
        }
        snprintf(cache_dir, sizeof(cache_dir), "%s", a.cache_dir ? a.cache_dir : "");
        if (!a.cache_dir) snprintf(cache_dir, sizeof(cache_dir), "%s.pithos-cache", a.model);
        /* stored sessions are tied to this exact model file: size + start of the metadata */
        uint64_t mid = 1469598103934665603ull ^ m.gguf.mf.size;
        for (size_t i = 0; i < 65536 && i < m.gguf.mf.size; i++) mid = (mid ^ m.gguf.mf.data[i]) * 1099511628211ull;
        mid ^= (uint64_t)a.n_ctx << 1;
        PCache *pc = pcache_create(ctx, a.cache_mb > 0 ? cache_dir : NULL, mid, 64, (uint64_t)a.cache_mb << 20);
        if (a.cache_mb > 0)
            fprintf(stderr, "prompt reuse: %d stored conversations in %s\n", pcache_n_files(pc), cache_dir);
        snprintf(info, sizeof(info), "%s | %d thread | kernel %s | GPU: %s", si.brand[0] ? si.brand : "CPU", a.threads, kn,
                 gpu_names);
        ServerConfig sc;
        memset(&sc, 0, sizeof(sc));
        sc.host = a.host;
        sc.port = a.port;
        sc.alias = alias;
        sc.ui_path = a.ui_path;
        sc.api_key = a.api_key;
        sc.n_predict = a.n_predict;
        sc.sp = a.sp;
        sc.sp_auto = (CHAT_IS_QWEN(chat_family(&m)) || chat_family(&m) == CHAT_MINICPM) && !(a.sp_set & (SP_TEMP | SP_TOP_P));
        sc.info = info;
        sc.verbose = a.verbose || a.stats;
        sc.open_browser = a.open_browser;
        sc.think_budget = a.think_budget;
        sc.audio = au;
        sc.speech = srv_speech;
        sc.vision = vis;
        Tools *tools = NULL;
        if (a.tools || a.agent) {
            ToolsConfig tc = tools_config(&a);
            tools = tools_create(&tc);
            fprintf(stderr, "agent tools: %d built-in%s%s | workspace: %s\n", tools_count(tools),
                    tc.mcp_config ? " + MCP servers from " : "", tc.mcp_config ? tc.mcp_config : "",
                    a.workspace);
        }
        sc.tools = tools;
        int rc;
        if (a.agent) {
            server_attach(&sc, &m, ctx, tk, pc);
            AgentConfig ac;
            memset(&ac, 0, sizeof(ac));
            ac.tools = tools;
            ac.autonomous = a.agent_auto;
            ac.yolo = a.yolo;
            ac.task = a.prompt;
            ac.system = a.system;
            ac.max_steps = a.max_steps;
            ac.max_tokens = a.n_predict;
            ac.show_think = a.agent_think;
            ac.reasoning = a.reasoning;
            ac.color = g_color;
            ac.version = VERSION;
            ac.banner_shown = 1;
            rc = agent_run(&ac);
        } else {
            rc = server_run(&sc, &m, ctx, tk, pc);
        }
        tools_free(tools);
        pcache_free(pc);
        return rc;
    }

    if (a.decide) {
        FILE *f = fopen(a.decide, "rb");
        if (!f) { fprintf(stderr, "cannot read %s\n", a.decide); return 1; }
        fseek(f, 0, SEEK_END);
        long fl = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *txt = (char *)malloc((size_t)fl + 1);
        fl = (long)fread(txt, 1, (size_t)fl, f);
        txt[fl] = 0;
        fclose(f);
        Json *req = json_parse(txt, (int)fl, err, sizeof(err));
        free(txt);
        if (!req) { fprintf(stderr, "error: %s: %s\n", a.decide, err); return 1; }
        Buf out = { 0 };
        int bad;
        const double td = time_sec();
        memset(ctx_stats(ctx), 0, sizeof(Stats));
        if (decide_json(ctx, &m, tk, vis, au, req, a.set_size, 1, &out, &bad, err, sizeof(err))) {
            printf("%.*s\n", out.n, out.s);
            if (a.stats) {
                fprintf(stderr, "[decision: %.3f s]\n", time_sec() - td);
                print_profile(ctx_stats(ctx), 1, "of the decision (totals)");
            }
        } else {
            fprintf(stderr, "error: %s\n", err);
            status = 1;
        }
        buf_free(&out);
        json_free(req);
    } else if (a.ppl) {
        FILE *f = fopen(a.ppl, "rb");
        if (!f) { fprintf(stderr, "cannot read %s\n", a.ppl); return 1; }
        fseek(f, 0, SEEK_END);
        long fl = ftell(f);
        fseek(f, 0, SEEK_SET);
        char *txt = (char *)malloc((size_t)fl + 1);
        fl = (long)fread(txt, 1, (size_t)fl, f);
        txt[fl] = 0;
        fclose(f);
        /* CRLF as LF, as llama-perplexity reads the file in text mode on Windows */
        long w = 0;
        for (long r = 0; r < fl; r++)
            if (!(txt[r] == '\r' && txt[r + 1] == '\n')) txt[w++] = txt[r];
        txt[fl = w] = 0;
        int *ids = (int *)malloc(sizeof(int) * ((size_t)fl + 2));
        /* like llama-perplexity: a BOS only where the model asks for one (LFM3 does not) */
        const int bos = m.add_bos;
        ids[0] = tok_bos(tk);
        int nt = bos + tok_encode(tk, txt, (int)fl, 0, ids + bos, (int)fl + 1);
        const int nc = a.n_ctx, nchunks = nt / nc, first = nc / 2, nb = a.n_batch < nc ? a.n_batch : nc;
        /* the logits of one batch at a time: a whole chunk's would not fit with a large vocabulary */
        float *lg = (float *)malloc(sizeof(float) * (size_t)nb * m.n_vocab);
        double nll = 0;
        int count = 0;
        double tp = time_sec();
        fprintf(stderr, "%d tokens, %d chunks of %d\n", nt, nchunks, nc);
        for (int ch = 0; ch < nchunks; ch++) {
            int *tk0 = ids + (size_t)ch * nc;
            int save = tk0[0];
            if (bos) tk0[0] = tok_bos(tk);
            ctx_reset(ctx);
            int ok = 1;
            for (int b0 = 0; b0 < nc && ok; b0 += nb) {
                const int n = nc - b0 < nb ? nc - b0 : nb;
                ok = ctx_forward_all(ctx, tk0 + b0, n, lg);
                for (int j = b0 > first ? b0 : first; ok && j < b0 + n && j < nc - 1; j++) {
                    const float *l = lg + (size_t)(j - b0) * m.n_vocab;
                    float mx = l[0];
                    for (int v = 1; v < m.n_vocab; v++) if (l[v] > mx) mx = l[v];
                    double se = 0;
                    for (int v = 0; v < m.n_vocab; v++) se += exp((double)l[v] - mx);
                    nll += -(l[ids[(size_t)ch * nc + j + 1]] - mx - log(se));
                    count++;
                }
            }
            tk0[0] = save;
            if (!ok) {
                fprintf(stderr, "\nperplexity aborted: the GPU failed\n");
                status = 1;
                break;
            }
            printf("[%d]%.4f ", ch + 1, exp(nll / count));
            fflush(stdout);
        }
        if (!status) printf("\nPPL = %.4f (%d tokens evaluated, %.1f s)\n", exp(nll / (count ? count : 1)), count, time_sec() - tp);
        free(lg); free(ids); free(txt);
    } else if (a.bench) {
        int npp = a.bench_pp, ntg = a.bench_tg;
        if (bench_need(&a) > a.n_ctx) {
            fprintf(stderr, "error: --bench %d,%d needs a %d-token context, the context is %d (see --ctx)\n", npp, ntg,
                    bench_need(&a), a.n_ctx);
            return 1;
        }
        int *ids = (int *)malloc(sizeof(int) * (npp > 0 ? npp : 1));
        for (int i = 0; i < npp; i++) ids[i] = 1000 + (i * 7919) % 50000;
        if (gpu) {
            /* measure with the VRAM expert cache filled (as after the first minutes of use) */
            double tw = time_sec();
            while (gpu_pending(gpu) > 0) {
#if defined(_WIN32)
                Sleep(50);
#endif
            }
            printf("VRAM cache fill: %.1f s\n", time_sec() - tw);
        }
        /* warm-up: touch weights once. A GPU failure stops the benchmark: its numbers would mix two devices */
        const int lost0 = ctx_lost(ctx);
        ctx_forward(ctx, ids, 1);
        ctx_reset(ctx);
        double tb = 0;
        for (int pass = 0; pass < 2 && npp > 0 && ctx_lost(ctx) == lost0; pass++) {
            ctx_reset(ctx);
            memset(ctx_stats(ctx), 0, sizeof(Stats));
            uint64_t pf0, rss0, pf1, rss1;
            proc_mem_stats(&pf0, &rss0);
            tb = time_sec();
            ctx_forward(ctx, ids, npp);
            double tpp = time_sec() - tb;
            if (ctx_lost(ctx) != lost0) break;
            proc_mem_stats(&pf1, &rss1);
            printf("pp%d %s: %.2f tok/s (%.2f s) | page fault %.0f (%.2f GB) | working set %.2f GB\n", npp,
                   pass ? "(warm)" : "(first)", npp / tpp, tpp, (double)(pf1 - pf0), (pf1 - pf0) * 4096.0 / 1073741824.0,
                   rss1 / 1073741824.0);
            if (pass) print_profile(ctx_stats(ctx), npp, "warm prompt");
        }
        /* two identical generation passes: the second one runs with the touched experts resident */
        for (int pass = 0; pass < 2 && ctx_lost(ctx) == lost0; pass++) {
            ctx_reset(ctx);
            if (npp > 0) ctx_forward(ctx, ids, npp < 16 ? npp : 16);
            int tok = 1000;
            if (pass) memset(ctx_stats(ctx), 0, sizeof(Stats));
            uint64_t pf0, rss0, pf1, rss1;
            proc_mem_stats(&pf0, &rss0);
            tb = time_sec();
            for (int i = 0; i < ntg; i++) {
                float *lg = ctx_forward(ctx, &tok, 1);
                if (!lg) break;
                int best = 0;
                for (int v = 1; v < m.n_vocab; v++) if (lg[v] > lg[best]) best = v;
                tok = best;
            }
            double ttg = time_sec() - tb;
            if (ctx_lost(ctx) != lost0) break;
            printf("tg%d %s: %.2f tok/s (%.2f s) | effective weight bandwidth ~%.1f GB/s\n", ntg, pass ? "(warm)" : "(first)",
                   ntg / ttg, ttg, m.bytes_per_token * (ntg / ttg) / 1e9);
            proc_mem_stats(&pf1, &rss1);
            printf("   page fault/token: %.0f | working set %.2f GB\n", (double)(pf1 - pf0) / (ntg ? ntg : 1),
                   rss1 / 1073741824.0);
        }
        Stats gen_stats = *ctx_stats(ctx);
        if (npp > 0 && ntg > 0 && ctx_lost(ctx) == lost0) {
            /* the prompt again, as a chat's next turn: the generation filled the VRAM expert cache */
            ctx_reset(ctx);
            memset(ctx_stats(ctx), 0, sizeof(Stats));
            tb = time_sec();
            ctx_forward(ctx, ids, npp);
            const double tpp = time_sec() - tb;
            if (ctx_lost(ctx) == lost0)
                printf("pp%d (after the generation): %.2f tok/s (%.2f s) | experts on the GPU: %.1f per token\n", npp, npp / tpp,
                       tpp, (double)ctx_stats(ctx)->gpu_experts / npp);
        }
        *ctx_stats(ctx) = gen_stats;
        if (ctx_lost(ctx) != lost0) {
            fprintf(stderr, "benchmark aborted: the GPU failed\n");
            status = 1;
        } else {
            print_profile(ctx_stats(ctx), ntg, "warm generation");
            if (a.verbose) print_expert_coverage(&m, ctx_stats(ctx));
        }
        free(ids);
    } else if (a.raw) {
        if (!feed_text_ex(&e, a.prompt, m.add_bos)) {
            fprintf(stderr, ctx_lost(ctx) ? "the prompt was lost with the GPU\n" : "prompt too long for the context\n");
            return 1;
        }
        out_str(a.prompt);
        int last;
        char *g = generate(&e, 0, &last);
        if (ctx_lost(ctx)) {
            fprintf(stderr, "\n[generation stopped: the GPU failed]\n");
            status = 1;
        } else print_stats(&e, e.t_prompt, e.n_prompt, e.t_gen, e.n_gen);
        free(g);
    } else if (!a.interactive) {
        if (!chat_turn(&e, a.prompt, 1)) {
            fprintf(stderr, ctx_lost(ctx) ? "\n[answer stopped: the GPU failed]\n" : "context full\n");
            status = 1;
        }
    } else {
        fprintf(stderr, "chat ready. Commands: /reset new conversation, /exit quit.\n");
        int first = 1;
        static char line[65536];
        for (;;) {
            color("\x1b[1;32m");
            out_str("\n> ");
            color("\x1b[0m");
            if (!console_read_line(line, sizeof(line))) break;
            if (!line[0]) continue;
            if (!strcmp(line, "/exit") || !strcmp(line, "/quit")) break;
            if (!strcmp(line, "/reset")) {
                ctx_reset(ctx);
                sampler_reset_history(&e.smp);
                first = 1;
                out_str("[conversation reset]\n");
                continue;
            }
            const int lost0 = ctx_lost(ctx);
            if (!chat_turn(&e, line, first)) {
                out_str(ctx_lost(ctx) != lost0 ? "\n[the GPU failed: conversation reset, send the message again]\n"
                                               : "\n[context full: conversation reset]\n");
                ctx_reset(ctx);
                sampler_reset_history(&e.smp);
                first = 1;
                continue;
            }
            first = 0;
        }
    }

    sampler_free(&e.smp);
    ctx_free(ctx);
    free(e.audio_emb);
    free(e.markup.s);
    audio_free(au);
    gpu_destroy(gpu);
    dx_destroy(dx);
    vk_destroy(vk);
    pool_destroy(pool);
    tok_free(tk);
    model_free(&m);
    return status;
}

#if defined(PITHOS_UWP)
/* app container (Xbox): the app shell (xbox/app.cpp) builds UTF-8 arguments and calls this */
int pithos_main(int argc, char **argv) { return real_main(argc, argv); }
#elif defined(_WIN32)
/* Windows passes argv in the ANSI code page: take the UTF-16 command line and convert to UTF-8. */
int wmain(int argc, wchar_t **wargv) {
    char **argv = (char **)malloc(sizeof(char *) * (size_t)(argc + 1));
    for (int i = 0; i < argc; i++) {
        int n = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, NULL, 0, NULL, NULL);
        argv[i] = (char *)malloc((size_t)n);
        WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, argv[i], n, NULL, NULL);
    }
    argv[argc] = NULL;
    return real_main(argc, argv);
}
#else
int main(int argc, char **argv) {
#if defined(__aarch64__) && defined(__linux__) && defined(__ARM_FEATURE_DOTPROD)
    /* a binary built for ARMv8.2 dot product would stop with "Illegal instruction" on older
     * cores (Raspberry Pi 3 / 4): say what to use instead */
    const unsigned long hw = getauxval(AT_HWCAP);
    if (!(hw & (1ul << 20)) || !(hw & (1ul << 10))) {   /* HWCAP_ASIMDDP, HWCAP_ASIMDHP */
        fprintf(stderr, "this pithos is built for ARMv8.2 with dot product, which this CPU lacks:\n"
                        "use the armv8 build (pithos-armv8) or compile on this machine (make)\n");
        return 1;
    }
#endif
    return real_main(argc, argv);
}
#endif
