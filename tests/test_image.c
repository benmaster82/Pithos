/* test_image.c - a picture decoded (and resized with PIL's bicubic filter) to raw RGB, to compare
 * with Python's PIL (tests/image_ref.py):  test_image in.png|jpg out.rgb [width height [torch]] */
#include "../src/image.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_image in out.rgb [width height]\n"); return 2; }
    Image im;
    char err[200];
    if (!image_read(argv[1], &im, err, sizeof(err))) { fprintf(stderr, "%s\n", err); return 1; }
    if (argc >= 5) {
        Image r;
        if (argc >= 6) image_resize_bicubic_torch(&im, atoi(argv[3]), atoi(argv[4]), &r);
        else image_resize_bicubic(&im, atoi(argv[3]), atoi(argv[4]), &r);
        image_free(&im);
        im = r;
    }
    FILE *f = fopen(argv[2], "wb");
    if (!f) return 1;
    fwrite(im.rgb, 3, (size_t)im.w * im.h, f);
    fclose(f);
    printf("%d %d\n", im.w, im.h);
    image_free(&im);
    return 0;
}
