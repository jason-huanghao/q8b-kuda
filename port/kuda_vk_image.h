/* kuda_vk_image.h - KVK1 module image: KUDA kernels as SPIR-V + launch records (written by convert_shaders.py). */
#ifndef KUDA_VK_IMAGE_H
#define KUDA_VK_IMAGE_H
#include <stdint.h>
#define KVK_MAGIC 0x314b564bu   /* 'KVK1' */
#define KVK_VERSION 1u
#define KVK_MAX_PARAMS 32u
#define KVK_MAX_PTR 8u
#define KVK_NAME_MAX 128u
#define KVK_PARAM_ROWS 1u
#define KVK_NO_NULLMASK 0xffffu
struct kvk_header { uint32_t magic, version, header_bytes, total_bytes, kernel_count; };
struct kvk_param { uint16_t ordinal, offset, size, flags; };      /* KUDA param window layout */
struct kvk_scalar { uint16_t ordinal, push_off; };                /* scalar param -> push-constant byte offset */
struct kvk_record {
    char name[KVK_NAME_MAX];
    uint32_t spv_offset, spv_bytes;
    uint32_t local_size[3];
    uint32_t shared_size, push_bytes, param_total;
    uint16_t nparams, pointer_count, scalar_count, null_mask_off, rows_per_group, pad0, pad1, pad2;
    struct kvk_param params[KVK_MAX_PARAMS];
    uint8_t pointer_ordinals[KVK_MAX_PTR];                        /* pointer i lives at push offset 8*i */
    struct kvk_scalar scalars[KVK_MAX_PARAMS];
};
#endif
