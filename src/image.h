/* image.h - pictures: PNG and JPEG files decoded to 8-bit RGB (as PIL's Image.open(...).convert("RGB")
 * gives them), and PIL's bicubic resize. No library: the decoders follow the formats' specs, the
 * JPEG one libjpeg-turbo's arithmetic (its default slow-integer IDCT, fancy chroma upsampling and
 * YCbCr tables), so that the pixels are the ones Python reads. */
#ifndef PITHOS_IMAGE_H
#define PITHOS_IMAGE_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int w, h;
    uint8_t *rgb;   /* [h][w][3] */
} Image;

/* A PNG or JPEG file's pixels (data[0..n)); 0 with err when the format or a feature of it is not
 * read (progressive JPEG, CMYK, ...). */
int image_decode(const uint8_t *data, size_t n, Image *out, char *err, int errlen);
int image_read(const char *path, Image *out, char *err, int errlen);
void image_free(Image *im);

/* in resized to w x h with PIL's BICUBIC filter (Image.resize: antialiased when it shrinks, in
 * 8-bit fixed point, horizontal pass first). */
void image_resize_bicubic(const Image *in, int w, int h, Image *out);
/* the same as torchvision's antialiased bicubic resize of uint8 pictures computes it (weights in
 * int16: one level off PIL's on a few values) */
void image_resize_bicubic_torch(const Image *in, int w, int h, Image *out);

#endif
