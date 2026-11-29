/* decide.h - System One decisions of a d1 model (LiquidAI d1-2B): named questions over a state,
 * answered in one forward pass with the probability of every option, nothing generated. */
#ifndef PITHOS_DECIDE_H
#define PITHOS_DECIDE_H

#include "json.h"
#include "model.h"
#include "tokenizer.h"

#define DECIDE_SET_SIZE 16      /* questions read together after their state (d1_set_size) */

/* A request {"state": text or any JSON value or null, "questions": {name: question}}, the
 * questions noul, choice (also multiple), score, and the typed text, number and date read from the
 * state, a number with a "range" estimated (Liquid's schema; box and boxes, which read a picture,
 * are refused). out receives
 * {"answers": {name: answer}, "usage": {"input_tokens": n, "output_tokens": 0}}.
 * set_size: questions packed after one state (1: each question its own pass, as llama.cpp reads
 * them). Returns 1, or 0 with err: a request to change (bad), or a sequence longer than the batch. */
int decide_json(Context *c, const Model *m, const Tokenizer *tk, const Json *req, int set_size, Buf *out, int *bad,
                char *err, int errlen);

#endif
