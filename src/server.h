/* server.h - HTTP server: OpenAI-compatible API (chat/completions, completions, models)
 * plus the embedded web chat interface. */
#ifndef PITHOS_SERVER_H
#define PITHOS_SERVER_H

#include "model.h"
#include "pcache.h"
#include "sampler.h"
#include "tokenizer.h"
#include "tools.h"

typedef struct {
    const char *host;
    int port;
    const char *alias;          /* model id reported by the API */
    const char *ui_path;        /* serve the web UI from this file instead of the embedded copy */
    const char *api_key;        /* require "Authorization: Bearer KEY" on /v1 (NULL = open) */
    int n_predict;              /* default max new tokens (<= 0: until the context is full) */
    SamplerParams sp;           /* default sampling */
    int sp_auto;                /* temperature and top-p are Qwen3.6's reasoning defaults (none given) */
    const char *info;           /* hardware summary for /props */
    int verbose;
    int open_browser;           /* open the web UI once the server is listening */
    Tools *tools;               /* agent tools served on /v1/tools (NULL = none) */
    int think_budget;           /* default reasoning: THINK_FULL, THINK_OFF or a token budget */
    struct Audio *audio;        /* speech input (LFM3-Audio): input_audio parts, /v1/audio/transcriptions */
    struct Speech *speech;      /* speech output (LFM3-Audio): /v1/audio/speech */
    struct Vision *vision;      /* pictures of a decision model (d1): "images" of /v1/systemone */
} ServerConfig;

/* Reasoning control. THINK_FULL: the model reasons as long as it wants (the template default);
 * THINK_OFF: the answer starts after an empty <think></think>; N > 0: after N reasoning tokens
 * the reasoning is closed and the model moves on to the answer. */
enum { THINK_FULL = -1, THINK_OFF = 0 };

/* "off" / "none", "low" / "minimal", "medium", "high", or a number of tokens. Returns 0 if the
 * text is none of these. */
int think_parse(const char *s, int *budget);
/* The text that closes the reasoning when the budget runs out. */
const char *think_close(void);
/* The chat template family of a model: LFM2 / LFM2.5, LFM3 (XML tool calls), Qwen3.5 / 3.6,
 * Inkling 2 (blocks closed by <|end_message|>, JSON tool calls, a thinking effort level),
 * MiniCPM5 (ChatML after a BOS, Qwen's reasoning blocks, kept in the past turns). */
enum { CHAT_LFM2, CHAT_LFM3, CHAT_QWEN, CHAT_INKLING, CHAT_QWEN4, CHAT_MINICPM };
/* Qwen3.5 / 3.6 and Qwen4 share the tool call format and the sampling of their model cards */
#define CHAT_IS_QWEN(f) ((f) == CHAT_QWEN || (f) == CHAT_QWEN4)
/* Inkling's "Thinking effort level" for a reasoning setting (THINK_OFF / THINK_FULL / tokens): "0", "0.2", "0.7", "0.9" */
const char *ik_effort(int budget);
int chat_family(const Model *m);
/* The assistant turn opening with the reasoning off / on, for a chat_family. */
const char *think_off_prompt(int family);
const char *think_on_prompt(int family);
/* Whether the model's chat template opens and closes reasoning blocks: 0 for dense LFM2 (plain
 * prompt, see template_selfthink) and LFM3-Audio. LFM3-Audio's has no enable_thinking switch and
 * writes no blocks: past turns have no empty <think></think>, and with
 * the reasoning off its turn starts plainly (an answer written after "<think>\n</think>\n" often
 * ends with a second </think> and the answer again). Asked to reason, it reasons after "<think>". */
int template_reasons(const Model *m);
/* Dense LFM2: plain generation prompt; the model may open <think> itself. */
int template_selfthink(const Model *m);
/* LFM3-Omni's template: every picture, video and clip between <|vision_start|> and <|vision_end|>,
 * each assistant turn opened with an empty <think></think> (the model does not reason). */
int template_omni(const Model *m);
/* The markup of a clip in the prompt: <|audio|> (one per encoder frame once expanded), wrapped
 * for LFM3-Omni; and the opening of the assistant turn after audio or with the reasoning off. */
const char *audio_markup(int omni);
const char *plain_prompt(int omni);
/* An embedding model's tokens of a text: BOS first (its vector is that token's state), then the
 * text, cut to max tokens as sentence-transformers cuts it (*cut 1 then). The caller frees. */
int *embed_tokens(const Tokenizer *tk, const Model *m, const char *text, int max, int *n, int *cut);

/* Serves until the process is terminated. Returns non-zero if the socket cannot be opened. */
int server_run(const ServerConfig *cfg, Model *m, Context *ctx, Tokenizer *tk, PCache *pc);

/* In-process use without HTTP (the terminal agent): server_attach() once, then each
 * server_local_chat() runs a /v1/chat/completions request (JSON body) and hands the raw response
 * to sink: the HTTP head, then the SSE events when "stream" is true. Generation stops early
 * when *stop becomes non-zero. */
void server_attach(const ServerConfig *cfg, Model *m, Context *ctx, Tokenizer *tk, PCache *pc);
void server_local_chat(const char *body, int len, void (*sink)(void *u, const char *s, int n), void *u,
                       volatile int *stop);
/* The same for a WAV file: its transcription in lang (a code such as "it", or "" when unknown),
 * as a /v1/audio/transcriptions response with response_format "text" (head, then the text). */
void server_local_transcribe(const unsigned char *wav, size_t len, const char *lang,
                             void (*sink)(void *u, const char *s, int n), void *u);
/* The same for /v1/audio/speech (JSON body): with "response_format": "pcm" the head, then the
 * 16-bit 24 kHz samples as they are made; it stops early when *stop becomes non-zero. */
void server_local_speech(const char *body, int len, void (*sink)(void *u, const char *s, int n), void *u,
                         volatile int *stop);
/* Log the in-process requests like the network ones (peer "local"); off by default, since the
 * terminal agent shows its own statistics. */
void server_log_local(int on);

#endif
