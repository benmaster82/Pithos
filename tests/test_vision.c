/* test_vision.c - a picture through the vision encoder and projector of an mmproj file:
 *   test_vision mmproj.gguf picture [max_pixels]
 * prints the tokens and the time; PITHOS_VISION_DUMP=PREFIX writes the stages (vision.h). */
#include "../src/quant.h"
#include "../src/vision.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_vision mmproj.gguf picture [max_pixels]\n"); return 2; }
    char err[300];
    quant_init(NULL);
    ThreadPool *pool = pool_create(6);
    Vision *v = vision_load(argv[1], pool, 2048, err, sizeof(err));
    if (!v) { fprintf(stderr, "%s\n", err); return 1; }
    Image im;
    if (!image_read(argv[2], &im, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }
    const double t0 = time_sec();
    int n;
    float *e = vision_embed(v, &im, argc > 3 ? atoi(argv[3]) : 1638400, &n, err, sizeof(err));
    if (!e) { fprintf(stderr, "%s\n", err); return 1; }
    printf("%dx%d: %d tokens in %.2f s\n", im.w, im.h, n, time_sec() - t0);
    free(e);
    image_free(&im);
    vision_free(v);
    pool_destroy(pool);
    return 0;
}
