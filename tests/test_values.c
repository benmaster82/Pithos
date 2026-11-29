/* test_values.c - the written-value readings (values.c) over a JSON list of cases, one answer a
 * line, to compare with Liquid's parsing.py (tests/values_ref.py prints the same lines):
 *   test_values cases.json
 * A case is {"kind": "number" | "date" | "unit", "text": ..., "context": ..., "unit": ...}. */
#include "../src/json.h"
#include "../src/values.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_values cases.json\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = (char *)malloc((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) { fclose(f); return 2; }
    fclose(f);
    char err[200];
    Json *cases = json_parse(s, (int)n, err, sizeof(err));
    if (!cases) { fprintf(stderr, "%s\n", err); return 2; }
    for (const Json *c = cases->child; c; c = c->next) {
        const char *kind = json_str(json_get(c, "kind"), "number");
        const Json *t = json_get(c, "text"), *ctx = json_get(c, "context"), *unit = json_get(c, "unit");
        const char *cs = ctx && ctx->t == J_STR ? ctx->s : "";
        const int cn = ctx && ctx->t == J_STR ? ctx->len : 0;
        char out[256];
        Buf b = { 0 };
        if (!strcmp(kind, "date")) {
            int amb;
            const int ok = value_date(t->s, t->len, cs, cn, out, sizeof(out), &amb);
            if (ok) buf_json_str(&b, out, -1);
            else buf_add(&b, "null", -1);
            buf_printf(&b, " %s", amb ? "true" : "false");
        } else if (!strcmp(kind, "unit")) {
            if (value_unit(t->s, t->len, out, sizeof(out))) buf_json_str(&b, out, -1);
            else buf_add(&b, "null", -1);
        } else {
            const char *u = unit && unit->t == J_STR ? unit->s : NULL;
            if (value_number(t->s, t->len, cs, cn, u, out, sizeof(out))) buf_add(&b, out, -1);
            else buf_add(&b, "null", -1);
        }
        printf("%.*s\n", b.n, b.s);
        buf_free(&b);
    }
    json_free(cases);
    free(s);
    return 0;
}
