/* decide.h - System One decisions of a d1 model (LiquidAI d1-2B, d1-Omni-2B): named questions over a
 * state, answered in one forward pass with the probability of every option, nothing generated. */
#ifndef PITHOS_DECIDE_H
#define PITHOS_DECIDE_H

#include "audio.h"
#include "json.h"
#include "model.h"
#include "tokenizer.h"
#include "vision.h"

#define DECIDE_SET_SIZE 16          /* questions read together after their state (d1_set_size) */
#define DECIDE_MAX_PIXELS 1638400   /* a picture's pixel budget (d1_vision_max_pixels) */

/* A request {"state": text or any JSON value or null, "images": [pictures], "files": [clips and videos],
 * "questions": {name: question}}, the questions noul, choice (also multiple), score, the typed text,
 * number and date read from the state, a number with a "range" estimated, and box and boxes found in
 * the one picture (Liquid's schema). A picture is a data URL (base64 PNG or JPEG), a clip a data URL
 * of a WAV file ("data:audio/wav;base64,..."), or with allow_paths a file; a video its frames,
 * {"type": "video", "frames": [pictures], "fps": their rate}. The pictures, then the files in order,
 * head the state. A question's "instructions" may be a clip, spoken: {"type": "input_audio",
 * "input_audio": {"data": base64, "format": "wav"}} (or {"type": "audio", "path": file} with
 * allow_paths). vis reads the pictures and videos, au the clips (NULL: the request may hold none). out receives
 * {"answers": {name: answer}, "usage": {"input_tokens": n, "output_tokens": 0}}.
 * set_size: questions packed after one state (1: each question its own pass, as llama.cpp reads
 * them). Returns 1, or 0 with err: a request to change (bad), or a sequence longer than the batch. */
int decide_json(Context *c, const Model *m, const Tokenizer *tk, Vision *vis, Audio *au, const Json *req, int set_size,
                int allow_paths, Buf *out, int *bad, char *err, int errlen);

#endif
