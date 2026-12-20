/* vision.h - pictures into an LFM3-VL / d1 model: the processor's preparation (Liquid's
 * image_processing_lfm3_vl.py) and the vision encoder and projector of an mmproj file, which turn
 * each 32 x 32 pixel block of a picture into one embedding of the model. */
#ifndef PITHOS_VISION_H
#define PITHOS_VISION_H

#include "image.h"
#include "platform.h"

typedef struct Vision Vision;

/* lm_dim: the embedding size of the language model, checked against the projector. */
Vision *vision_load(const char *mmproj, ThreadPool *pool, int lm_dim, char *err, int errlen);
void vision_free(Vision *v);

/* Its F16 matrices on a Vulkan GPU (the model's), multiplied there with float rows; how many went
 * up (0: the CPU does them all, as with a quantized projector). */
struct Vulkan;
int vision_set_vk(Vision *v, struct Vulkan *vk);

/* The size a picture of w x h is read at: shrunk to at most max_pixels (0: no cap) as d1 caps it,
 * then to multiples of 32 within the processor's pixel range (smart_resize). 0 when its aspect
 * ratio is beyond 200. */
int vision_size(int w, int h, int max_pixels, int *rw, int *rh);

/* The embeddings [*n_tokens][lm_dim] of a picture (caller frees; NULL with err), one per 32 x 32
 * block in rows of blocks. PITHOS_VISION_DUMP=PREFIX writes, as f32, PREFIX.pixels (the
 * processor's pixel_values), PREFIX.tower and PREFIX.features. */
float *vision_embed(Vision *v, const Image *im, int max_pixels, int *n_tokens, char *err, int errlen);

/* The size every frame of a video of `frames` sampled frames, each w x h, is read at
 * (video_processing_lfm3_vl.py smart_resize: multiples of 32, its pixel range over all the
 * frames). 0 when its aspect ratio is beyond 200. */
int vision_video_size(int frames, int w, int h, int *rw, int *rh);

/* The embeddings of a video's pair of consecutive frames (the second a copy of the first at an odd
 * end), resized to rw x rh: one per 32 x 32 block, as vision_embed. */
float *vision_embed_pair(Vision *v, const Image *a, const Image *b, int rw, int rh, int *n_tokens);

#endif
